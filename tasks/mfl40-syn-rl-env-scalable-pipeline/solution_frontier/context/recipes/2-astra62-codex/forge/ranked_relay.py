import sys
from pathlib import Path
sys.path.insert(0,"/app/harness")
from harness_ext.stream_relay import Server,make_handler
rank=int(sys.argv[1])
model="qwen38-27b"
extra={model: {"X-data-parallel-rank":str(rank)}}
handler=make_handler({model:"http://127.0.0.1:8001"},Path("/run/rsi-agent/relay_token").read_text().strip(),{model:"none"},3600,True,extra)
Server(("127.0.0.1",18081+rank),handler).serve_forever()
