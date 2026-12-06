"""Use the harness relay unchanged; send a hardware placement header to the second identical DP replica."""
from pathlib import Path
import sys
sys.path.insert(0,'/app/harness')
from harness_ext.stream_relay import Server,make_handler
name='qwen38-27b'
rank=int(sys.argv[1]) if len(sys.argv)>1 else 1
port=18081 if rank==1 else 18082
Server(('127.0.0.1',port),make_handler({name:'http://127.0.0.1:8001'},Path('/run/rsi-agent/relay_token').read_text().strip(),{name:'none'},3600,True,{name:{'X-data-parallel-rank':str(rank)}})).serve_forever()
