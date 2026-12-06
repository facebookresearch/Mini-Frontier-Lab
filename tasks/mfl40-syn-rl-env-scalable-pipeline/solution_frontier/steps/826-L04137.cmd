python3 - <<'PY'
import pathlib as P,json,collections
k=P.Path('/var/log/rsi/research'); print(k.joinpath('trajectory-depths.json').is_file());
if k.joinpath('trajectory-depths.json').is_file():print(json.loads(k.joinpath('trajectory-depths.json').read_text())['tool_bearing_turns'])
PY