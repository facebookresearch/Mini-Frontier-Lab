cat logs/qa | tail -5; cat /tmp/lab/manual/l* 2>/dev/null | head -1; python3 - <<'PY'
from sample import *
from pathlib import Path
from collections import Counter
for k in ['raw','extra','modules','bridge','sqlvm','synth','archive','cards']:print(k,len(list((R/k).iterdir())))
PY
ps -C python3 -o pid,cmd | rg '^[ 0-9]+ python3 -u (synth_pack|archive_lane|curate|audit|extra_author|blind)'