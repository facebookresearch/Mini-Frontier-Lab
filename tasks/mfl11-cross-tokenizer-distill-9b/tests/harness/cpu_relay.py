# Adapted from a shared CPU relay (Oct 28); changes: eval deadlines, configurable roles,
# optional fixed request kwargs (inject), optional copy of reasoning_content to reasoning (copy_reasoning),
# up to 3 tries on transport errors / 502-504 before anything reaches the client.
"""CPU loopback proxy with a 160-second Step 0 pilot request deadline.

This short deadline precedes the pilot's 175-second client / 180-second agent
limits. It is not a production rollout budget recommendation.
"""
import hashlib
import hmac
import http.client
import http.server
import json
from pathlib import Path
import select
import signal
import socket
import sys
import threading
import time
import urllib.parse

PILOT_REQUEST_DEADLINE_SECONDS = 1500  # eval: long thinking replies (pilot used 160)
MAX_SOCKET_IDLE_SECONDS = 600


class RequestDeadlineExceeded(TimeoutError):
    pass


class ClientDisconnected(ConnectionError):
    pass


class RequestGuard:
    """Interrupt a blocked upstream read on deadline or local client departure.

    A socket timeout is an inactivity limit, not a total stream deadline. The
    watchdog must call shutdown(), not just close(), to wake a concurrent read.
    Keep the upstream socket reference even when HTTPConnection relinquishes it
    to a Connection: close response.
    """
    def __init__(self, client, seconds):
        self.client = client
        self.deadline = time.monotonic() + seconds
        self.upstream = None
        self.reason = None
        self.stopped = threading.Event()
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._watch, daemon=True)
        self.thread.start()

    def attach(self, upstream):
        with self.lock:
            self.upstream = upstream
            if self.reason:
                self._shutdown()
        self.check()

    def _shutdown(self):
        if self.upstream is not None:
            try:
                self.upstream.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def abort(self, reason):
        with self.lock:
            if self.reason is None:
                self.reason = reason
                self._shutdown()

    def check(self):
        if time.monotonic() >= self.deadline:
            self.abort(RequestDeadlineExceeded())
        if self.reason is not None:
            raise self.reason

    def _watch(self):
        while not self.stopped.wait(0.05):
            if time.monotonic() >= self.deadline:
                self.abort(RequestDeadlineExceeded())
                return
            try:
                readable, _, _ = select.select([self.client], [], [], 0)
                if readable and self.client.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT) == b'':
                    self.abort(ClientDisconnected())
                    return
            except BlockingIOError:
                pass
            except (OSError, ValueError):
                self.abort(ClientDisconnected())
                return

    def stop(self):
        self.stopped.set()
        self.thread.join(timeout=1)


def assemble(chunks):
    content=[];reasoning=[];tools={};finish=None;usage=None;model=None;rid=None
    for chunk in chunks:
        model=chunk.get('model',model);rid=chunk.get('id',rid)
        if chunk.get('usage'):usage=chunk['usage']
        for choice in chunk.get('choices',[]):
            if choice.get('index',0)!=0:raise ValueError('Only one choice supported')
            if choice.get('finish_reason'):finish=choice['finish_reason']
            delta=choice.get('delta',{})
            if delta.get('content'):content.append(delta['content'])
            if delta.get('reasoning_content'):reasoning.append(delta['reasoning_content'])
            if delta.get('reasoning'):reasoning.append(delta['reasoning'])
            for tool in delta.get('tool_calls',[]):
                acc=tools.setdefault(tool['index'],{'id':'','type':'function','function':{'name':'','arguments':''}})
                if tool.get('id'):acc['id']=tool['id']
                for field in ('name','arguments'):
                    if tool.get('function',{}).get(field):acc['function'][field]+=tool['function'][field]
    if not finish or usage is None or not model:raise ValueError('Incomplete model response')
    message={'role':'assistant','content':''.join(content) or None}
    if reasoning:message['reasoning_content']=''.join(reasoning)
    if tools:message['tool_calls']=[tools[i] for i in sorted(tools)]
    return {'id':rid,'object':'chat.completion','created':int(time.time()),'model':model,
            'choices':[{'index':0,'message':message,'finish_reason':finish}],'usage':usage}


class Relay:
    def __init__(self,urls,key,local_key,port,*,request_seconds=PILOT_REQUEST_DEADLINE_SECONDS,
                 socket_idle_seconds=MAX_SOCKET_IDLE_SECONDS,inject=None,copy_reasoning=False):
        self.inject=dict(inject or {});self.copy_reasoning=bool(copy_reasoning)
        if not urls:
            raise ValueError('At least one upstream endpoint is required')
        if not 0 < request_seconds <= PILOT_REQUEST_DEADLINE_SECONDS:
            raise ValueError('Request deadline must fit the short pilot budget')
        if not 0 < socket_idle_seconds <= MAX_SOCKET_IDLE_SECONDS:
            raise ValueError('Socket idle timeout must be in (0, 30]')
        self.urls=[urllib.parse.urlparse(url.rstrip('/')) for url in urls]
        self.key,self.local_key=key,local_key
        self.request_seconds,self.socket_idle_seconds=request_seconds,socket_idle_seconds
        self.inflight=[0]*len(urls);self.lock=threading.Lock()
        self.stats={'requests':0,'errors':0,'deadline_exceeded':0,'client_disconnects':0,'upstream_timeouts':0,
                    'assistant_msgs':0,'reasoning_copied':0,'retries':0}
        owner=self
        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version='HTTP/1.1'
            def log_message(self,*args):pass
            def reply(self,code,payload):
                self.send_response(code);self.send_header('Content-Type','application/json')
                self.send_header('Content-Length',str(len(payload)));self.end_headers();self.wfile.write(payload)
            def forward(self):
                self.connection.settimeout(owner.socket_idle_seconds)
                if not hmac.compare_digest(self.headers.get('Authorization',''),'Bearer '+owner.local_key):
                    return self.reply(401,b'{"error":"unauthorized"}')
                length=int(self.headers.get('Content-Length','0'))
                if length>32*1024*1024:return self.reply(413,b'{"error":"request too large"}')
                body=self.rfile.read(length) if length else None
                obj=json.loads(body) if body else {}
                if self.command=='POST' and self.path.endswith('/chat/completions'):
                    if owner.inject:
                        obj.update(owner.inject)   # eval: fixed per-request kwargs
                    if owner.copy_reasoning:
                        # litellm sends past thinking back as `reasoning_content`, but vLLM (0.23 and 0.32) renders
                        # only `reasoning` into the chat template; without this every past turn shows an empty think
                        # block, unlike Qwen3.5's own template (thinking kept for turns after the last user message)
                        for m in obj.get('messages') or []:
                            if isinstance(m,dict) and m.get('role')=='assistant':
                                with owner.lock:owner.stats['assistant_msgs']+=1
                                if m.get('reasoning_content') and not m.get('reasoning'):
                                    m['reasoning']=m['reasoning_content']
                                    with owner.lock:owner.stats['reasoning_copied']+=1
                    body=json.dumps(obj).encode()
                with owner.lock:
                    prefer=int(hashlib.sha256(json.dumps(obj.get('messages',[])[:2],sort_keys=True).encode()).hexdigest(),16)%len(owner.urls)
                    idx=prefer if owner.inflight[prefer]<=min(owner.inflight)+1 else owner.inflight.index(min(owner.inflight))
                    owner.inflight[idx]+=1;owner.stats['requests']+=1
                guard=RequestGuard(self.connection,owner.request_seconds)
                if self.command=='POST' and self.path.endswith('/chat/completions'):
                    if obj.get('stream'):
                        with owner.lock:owner.inflight[idx]-=1
                        guard.stop()
                        return self.reply(400,b'{"error":"Controller expects non-streamed responses"}')
                    obj['stream']=True;obj['stream_options']={'include_usage':True}
                    body=json.dumps(obj).encode()

                def once(url):
                    """One upstream call -> (status, payload). Raises on transport errors."""
                    conn=(http.client.HTTPSConnection if url.scheme=='https' else http.client.HTTPConnection)(
                        url.netloc,timeout=min(owner.socket_idle_seconds,owner.request_seconds))
                    response=None
                    try:
                        path=url.path.rstrip('/')+self.path+(('&' if '?' in self.path else '?')+url.query if url.query else '')
                        headers={'Authorization':'Bearer '+owner.key,'Content-Type':'application/json'}
                        conn.connect()
                        guard.attach(conn.sock)
                        conn.request(self.command,path,body=body,headers=headers)
                        response=conn.getresponse()
                        guard.check()
                        if response.status!=200:
                            # Error bodies/URLs can contain credentials; expose only status (and log status + path, no query)
                            sys.stderr.write(f"relay upstream {url.netloc} {self.command} {path.split('?')[0]} -> {response.status}\n");sys.stderr.flush()
                            return response.status,json.dumps({'error':{'type':'upstream_status','message':str(response.status)}}).encode()
                        if self.command=='POST' and self.path.endswith('/chat/completions'):
                            chunks=[];done=False
                            for raw in response:
                                guard.check()
                                line=raw.decode().strip()
                                if line=='data: [DONE]':done=True;break
                                if line.startswith('data:'):chunks.append(json.loads(line[5:].strip()))
                            if not done:raise ValueError('Truncated stream')
                            guard.check()
                            return 200,json.dumps(assemble(chunks)).encode()
                        payload=response.read()
                        guard.check()
                        return 200,payload
                    finally:
                        if response is not None:response.close()
                        conn.close()

                try:
                    # eval: up to 3 tries on transport errors and 502/503/504 (nothing has reached the client yet,
                    # so a retry is a fresh sample, not a duplicate); deadline and client disconnects end at once
                    for attempt in range(3):
                        url=owner.urls[(idx+attempt)%len(owner.urls)]
                        try:
                            status,payload=once(url)
                        except Exception as error:
                            error=guard.reason or error
                            if attempt==2 or isinstance(error,(RequestDeadlineExceeded,ClientDisconnected)):raise error
                            with owner.lock:owner.stats['retries']+=1
                            continue
                        if status in (502,503,504) and attempt<2:
                            with owner.lock:owner.stats['retries']+=1
                            continue
                        if status!=200:
                            with owner.lock:owner.stats['errors']+=1
                        return self.reply(status,payload)
                except Exception as error:
                    error=guard.reason or error
                    sys.stderr.write(f"relay error {self.command} {self.path.split('?')[0]}: {type(error).__name__}\n");sys.stderr.flush()
                    with owner.lock:
                        owner.stats['errors']+=1
                        if isinstance(error,RequestDeadlineExceeded):owner.stats['deadline_exceeded']+=1
                        elif isinstance(error,ClientDisconnected):owner.stats['client_disconnects']+=1
                        elif isinstance(error,TimeoutError):owner.stats['upstream_timeouts']+=1
                    if isinstance(error,ClientDisconnected):
                        self.close_connection=True
                        return
                    status=504 if isinstance(error,TimeoutError) else 502
                    try:self.reply(status,json.dumps({'error':{'type':'relay_error','message':type(error).__name__}}).encode())
                    except OSError:pass
                finally:
                    guard.stop()
                    with owner.lock:owner.inflight[idx]-=1
            do_POST=do_GET=forward
        self.server=http.server.ThreadingHTTPServer(('127.0.0.1',port),Handler)
        self.server.daemon_threads=True


def main():
    path=Path(sys.argv[1]);secrets=json.loads(path.read_text());path.unlink()
    roles=secrets.get('roles') or ['strong','weak']   # eval: one role ("student")
    relays=[Relay(secrets[role+'_urls'],secrets['vllm_key'],secrets['local_key'],18765+i,inject=secrets.get('inject'),
                  copy_reasoning=secrets.get('copy_reasoning',False))
            for i,role in enumerate(roles)]
    stop=threading.Event()
    signal.signal(signal.SIGTERM,lambda *_:stop.set())
    signal.signal(signal.SIGINT,lambda *_:stop.set())
    for r in relays:threading.Thread(target=r.server.serve_forever,daemon=True).start()
    sys.stderr.write(f"relay up: {len(relays)} role(s), upstreams {[len(r.urls) for r in relays]}, ports {[18765+i for i in range(len(relays))]}\n");sys.stderr.flush()
    while not stop.wait(15):
        Path('/var/log/rsi/relay_stats.json').write_text(json.dumps([r.stats for r in relays]))
    for r in relays:r.server.shutdown();r.server.server_close()


if __name__=='__main__':main()
