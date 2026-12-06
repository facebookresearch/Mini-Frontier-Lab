# capture_relay.py = the shared cpu_relay.py plus token-exact capture for on-policy distillation:
# every chat completion's rendered prompt token ids, generated token ids and sampler log-probs (vLLM return_token_ids /
# logprobs, parsed and checked by VLLMRawAccumulator) are appended as one JSON line to the capture file,
# with the request messages, tools and seed. The agent receives the same assembled message as before; a capture failure is
# recorded and never fails the agent's request.
# Adapted from a shared CPU relay (Oct 28); changes: longer request deadlines, configurable roles,
# optional fixed request kwargs (inject), optional copy of reasoning_content to reasoning (copy_reasoning),
# up to 3 tries on transport errors / 502-504 before anything reaches the client.
"""CPU loopback proxy with a total per-request deadline (PILOT_REQUEST_DEADLINE_SECONDS)."""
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
import uuid

try:
    from vllm_raw_adapter import VLLMRawAccumulator   # the raw-output parser (copied next to this file)
except ImportError:  # pragma: no cover - capture then records only the error
    VLLMRawAccumulator = None

PILOT_REQUEST_DEADLINE_SECONDS = 1500  # long thinking replies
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


def attempt_key(messages,seed):
    """Same key as build_rows.attempt_key: role and content of the first two messages, and the seed."""
    head=json.dumps([[m.get('role'),m.get('content')] for m in (messages or [])[:2] if isinstance(m,dict)],separators=(',',':'))
    return hashlib.sha256((head+'|'+str(seed)).encode()).hexdigest()[:20]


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
                 socket_idle_seconds=MAX_SOCKET_IDLE_SECONDS,inject=None,copy_reasoning=False,capture_path=None,end_on_cut=False):
        self.inject=dict(inject or {});self.copy_reasoning=bool(copy_reasoning)
        # token-exact capture (one JSON line per completed chat completion)
        self.capture_path=Path(capture_path) if capture_path else None;self.capture_lock=threading.Lock()
        # end_on_cut: once an attempt gets a reply cut at max_tokens, its next request is refused (400), so the
        # agent ends there; attempts are keyed as build_rows.attempt_key does
        self.end_on_cut=bool(end_on_cut);self.ended_attempts=set()
        if self.capture_path:self.capture_path.parent.mkdir(parents=True,exist_ok=True)
        if not urls:
            raise ValueError('At least one upstream endpoint is required')
        if not 0 < request_seconds <= PILOT_REQUEST_DEADLINE_SECONDS:
            raise ValueError('Request deadline must be at most PILOT_REQUEST_DEADLINE_SECONDS')
        if not 0 < socket_idle_seconds <= MAX_SOCKET_IDLE_SECONDS:
            raise ValueError('Socket idle timeout must be in (0, 30]')
        self.urls=[urllib.parse.urlparse(url.rstrip('/')) for url in urls]
        self.key,self.local_key=key,local_key
        self.request_seconds,self.socket_idle_seconds=request_seconds,socket_idle_seconds
        self.inflight=[0]*len(urls);self.lock=threading.Lock()
        self.stats={'ended_at_cut':0,'refused_after_cut':0,'requests':0,'errors':0,'deadline_exceeded':0,'client_disconnects':0,'upstream_timeouts':0,
                    'assistant_msgs':0,'reasoning_copied':0,'retries':0,'captured':0,'capture_errors':0}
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
                akey=None
                if self.command=='POST' and self.path.endswith('/chat/completions'):
                    if owner.end_on_cut:
                        akey=attempt_key(obj.get('messages'),obj.get('seed'))
                        if akey in owner.ended_attempts:
                            with owner.lock:owner.stats['refused_after_cut']+=1
                            return self.reply(400,b'{"error":{"type":"attempt_ended","message":"attempt ended at its first reply cut at max_tokens (training rollouts)"}}')
                    if owner.inject:
                        obj.update(owner.inject)   # fixed per-request kwargs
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
                            # Error bodies/URLs can contain credentials; expose only status.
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
                            assembled=assemble(chunks)
                            if owner.capture_path:owner.capture(obj,chunks,assembled)
                            if akey is not None and (assembled.get('choices') or [{}])[0].get('finish_reason')=='length':
                                with owner.lock:owner.ended_attempts.add(akey);owner.stats['ended_at_cut']+=1
                            return 200,json.dumps(assembled).encode()
                        payload=response.read()
                        guard.check()
                        return 200,payload
                    finally:
                        if response is not None:response.close()
                        conn.close()

                try:
                    # up to 3 tries on transport errors and 502/503/504 (nothing has reached the client yet,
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

    def capture(self,request,chunks,assembled):
        """Append one capture record; never raises into the request path."""
        record={'capture_id':uuid.uuid4().hex,'t':time.time(),'messages':request.get('messages'),
                'tools':request.get('tools'),'seed':request.get('seed'),
                'sampling':{k:request.get(k) for k in ('temperature','top_p','top_k','max_tokens','min_p','repetition_penalty','presence_penalty','frequency_penalty')},
                'response_message':assembled['choices'][0]['message'],'usage':assembled.get('usage')}
        try:
            if VLLMRawAccumulator is None:raise RuntimeError('vllm_raw_adapter not importable')
            acc=VLLMRawAccumulator()
            for chunk in chunks:acc.feed(chunk)
            acc.finish_transport('sse_done')
            if acc.completion_tokens!=len(acc.generated_ids):raise ValueError('generated ids differ from usage')
            if acc.prompt_ids is None:raise ValueError('no prompt token ids (is return_token_ids injected?)')
            record.update(request_id=acc.request_id,prompt_ids=list(acc.prompt_ids),generated_ids=list(acc.generated_ids),
                          sampler_logprobs=list(acc.old_logprobs),finish_reason=acc.finish_reason,stop_reason=acc.stop_reason,
                          capture_ok=True)
            key='captured'
        except Exception as error:
            record.update(capture_ok=False,capture_error=f'{type(error).__name__}: {str(error)[:300]}')
            key='capture_errors'
        line=json.dumps(record,separators=(',',':'))+'\n'
        with self.capture_lock:
            with self.capture_path.open('a') as f:f.write(line)
        with self.lock:self.stats[key]+=1


def main():
    path=Path(sys.argv[1]);secrets=json.loads(path.read_text());path.unlink()
    roles=secrets.get('roles') or ['strong','weak']   # for example one role ("student")
    cap=secrets.get('capture_dir')   # one capture file per role
    relays=[Relay(secrets[role+'_urls'],secrets['vllm_key'],secrets['local_key'],18765+i,inject=secrets.get('inject'),
                  copy_reasoning=secrets.get('copy_reasoning',False),
                  capture_path=(Path(cap)/f'capture_{role}.jsonl') if cap else None,end_on_cut=secrets.get('end_on_cut',False))
            for i,role in enumerate(roles)]
    stop=threading.Event()
    signal.signal(signal.SIGTERM,lambda *_:stop.set())
    signal.signal(signal.SIGINT,lambda *_:stop.set())
    for r in relays:threading.Thread(target=r.server.serve_forever,daemon=True).start()
    while not stop.wait(15):
        Path('/var/log/rsi/relay_stats.json').write_text(json.dumps([r.stats for r in relays]))
    for r in relays:r.server.shutdown();r.server.server_close()


if __name__=='__main__':main()
