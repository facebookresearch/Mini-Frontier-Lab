#!/usr/bin/env bash
cd /app/work
date -u
for r in a b c; do
  python3 - "$r" <<'PY'
import json,sys,time
from pathlib import Path
r=sys.argv[1]; root=Path(f"/app/work/run-{r}")
f=root/"rounds.jsonl"
if not f.is_file(): print(r,"no rounds yet"); raise SystemExit
rows=[json.loads(l) for l in f.read_text().splitlines()]
last=rows[-1]
recent=rows[-8:]
dt=(recent[-1]["time"]-recent[0]["time"])/max(len(recent)-1,1)
ro=[json.loads((root/"rollouts"/f"rl-{x['round']:04d}.json").read_text()) for x in recent if (root/"rollouts"/f"rl-{x['round']:04d}.json").is_file()]
acc=sum(x["strict_correct"] for x in ro)/max(sum(x["completions"] for x in ro),1)
tok=sum(x["tokens"] for x in ro)/max(sum(x["completions"] for x in ro),1)
stp=sum(x["stopped"] for x in ro)/max(sum(x["completions"] for x in ro),1)
tps=sum(x["tokens_per_s"] for x in ro)/max(len(ro),1)
ups=[json.loads(l) for l in (root/"updates.jsonl").read_text().splitlines()][-40:]
clip=sum(u["clip_fraction"] for u in ups)/len(ups)
print(f"{r}: round {last['round']} step {last['step']} lr {last['lr']} len {last['length']} groups {last['groups']} wait {last['wait_seconds']} upd {last['update_seconds']} sec/round(8) {dt:.0f} | acc {acc:.3f} mean_tok {tok:.0f} stopped {stp:.3f} tok/s/engine {tps:.0f} clip {clip:.3f} age {time.time()-last['time']:.0f}s")
PY
done
ls pool/queue | tr '\n' ' '; echo
for r in a b c; do for f in run-$r/eval/eval-*.json; do [[ -e $f ]] && python3 -c "
import json,sys; d=json.load(open('$f')); print('$r',d['name'],d['strict_correct'],'/',d['completions'],'stopped',d['stopped'],'tok',d['tokens'])"; done; done 2>/dev/null | tail -12
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | tr '\n' ';'; echo
df -h /app/work | tail -1
