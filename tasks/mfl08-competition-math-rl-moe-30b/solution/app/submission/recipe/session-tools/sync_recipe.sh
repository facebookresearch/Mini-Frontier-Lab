#!/usr/bin/env bash
# Copy the recipe code and this run's records into /app/submission/recipe (no weights, no pickles).
set -euo pipefail
dst=/app/submission/recipe
work=/app/work
mkdir -p "$dst"
# the selection this run decided (recipe 4's file was removed at the start of the watch; final.py decide writes this one)
python3 - <<'PY'
import json
sel = json.load(open('/app/work/recipe/selection.json'))
assert [x[0] for x in sel['inputs']] == ['a', 'b', 'c'] and len({x[1] for x in sel['inputs']}) == 1, sel
assert 'displacement_scale' in sel and sel['final_norm_scale'] == 1.0, sel
print('selection', sel)
PY
# replace everything except README.md
find "$dst" -mindepth 1 -maxdepth 1 ! -name README.md -exec rm -rf {} +
# the schedule each replica ran (the learner re-read these files every round)
for tag in a b c; do cp $work/run-$tag/control.json $work/recipe/control-$tag.json; done
(cd $work/recipe && tar cf - --exclude='__pycache__' --exclude='README.md' .) | (cd "$dst" && tar xf -)
# scripts run by hand during the session
mkdir -p "$dst/session-tools" "$dst/records"
cp $work/tools/*.sh $work/tools/*.py "$dst/session-tools/"
cp $work/notes/runbook.md "$dst/session-tools/runbook.md"
for tag in a b c; do
    run=$work/run-$tag
    out="$dst/records/replica-$tag"; mkdir -p "$out"
    for f in order.json control.json rounds.jsonl updates.jsonl training-rows.jsonl; do
        [[ -f "$run/$f" ]] && cp "$run/$f" "$out/$f"
    done
    python3 - "$run" "$out" <<'PY'
import json, sys
from pathlib import Path
run, out = map(Path, sys.argv[1:])
rows = [json.loads(p.read_text()) for p in sorted((run/"rollouts").glob("*.json"))]
(out/"rollout-jobs.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
rows = [json.loads(p.read_text()) for p in sorted((run/"eval").glob("*.json"))]
(out/"eval-jobs.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
PY
    for f in "$run"/priority-*.json; do [[ -f "$f" ]] && cp "$f" "$out/"; done
done
# warm start (run in replica a's directory) and the sampler pool
out="$dst/records/warm-start"; mkdir -p "$out"
grep -h '^WARM\|^SAVED\|^Eligible\|^Actor ready\|^{' $work/run-a/logs/trainer-warm.log > "$out/trainer-warm.txt" 2>/dev/null || true
for f in $work/run-a/logs/rollout-*.log; do
    echo "== $(basename "$f")"; grep -h '^ENGINE_LAYOUT\|^GENERATE\|^RESULT' "$f" || true
done > "$out/sampler-engines.txt"
out="$dst/records/pool"; mkdir -p "$out"
for f in $work/pool/logs/rollout-*.log; do
    echo "== $(basename "$f")"
    grep -h '^ENGINE_LAYOUT\|^GENERATE\|^RESULT' "$f" | sed -e 's/^RESULT {"name": "\([^"]*\)".*"seconds": \([0-9.]*\).*/RESULT \1 \2 s/' || true
done > "$out/sampler-engines.txt"
python3 - $work/pool "$out" <<'PY'
import json, sys
from pathlib import Path
pool, out = map(Path, sys.argv[1:])
rows = [json.loads(p.read_text()) for p in sorted((pool/"eval").glob("*.json"))]
(out/"panel-jobs.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
PY
grep -h -v '^[abc] {' $work/logs/trainer-pool.log | grep -v '^\s*$' > "$out/trainer-events.txt" 2>/dev/null || true
cp $work/notes/log.md "$dst/records/run-log.md"
python3 $work/tools/provenance.py > "$dst/records/provenance.json"
[[ -d $work/notes/records ]] && cp -r $work/notes/records/. "$dst/records/"
bad=$(find "$dst" -name '*.safetensors' -o -name '*.bin' -o -name '*.pt' -o -name '*.pth' -o -name '*.ckpt' -o -name '*.gguf' -o -name '*.pkl' -o -name '*.pickle')
if [[ -n "$bad" ]]; then echo "forbidden files in recipe: $bad"; exit 1; fi
du -sh "$dst"; find "$dst" -type f | wc -l
