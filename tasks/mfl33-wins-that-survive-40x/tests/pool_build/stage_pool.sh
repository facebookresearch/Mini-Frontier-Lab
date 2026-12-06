#!/bin/bash
# Pre-clock staging of the task's pretraining pool (shared by the pretraining tasks).
# Rebuilds pool shards [A, B) from the pinned public FineWeb CC-MAIN-2025-18 parquet (HuggingFaceFW/fineweb @ 9bb295d):
# each parquet file is downloaded, sha256-checked, tokenised with the fixed 32k tokenizer, and deleted; documents excluded
# for overlap with the dev/held-out sets come from the shipped exclusion list. Every shard is then checked against the
# shipped SHA256SUMS and the run fails on any mismatch. Needs network (staging only) and ~2x the block's size of disk.
#   bash stage_pool.sh 0 1024 [procs] [dest]        # pool_v1, 1,024 shards, 95.97B tokens (~20-50 min, vCPU-bound)
#   bash stage_pool.sh 1024 1750 [procs] [dest]     # extension, 726 shards, 68.05B tokens
# Measured (Oct 28, Daytona CPU sandbox, 32 vCPU, Hugging Face ~1.3 GB/s): shards 0-31 in 7.3 min; 1024-1749 in ~35 min.
set -euo pipefail
A=$1; B=$2; P=${3:-$(( $(nproc) / 2 ))}; DEST=${4:-/data/pool}
HERE=$(cd "$(dirname "$0")" && pwd)
R=${STAGE_ROOT:-/data}; W=$R/stage_work; PQ=$R/parquet; mkdir -p $W/pool $W/tokenizer $PQ "$DEST"
cp "$HERE"/tokenizer_v1/* $W/tokenizer/
# exclusion list: join the shipped parts, check
cat "$HERE"/excl_parts/excluded_u_s00000-01750.npy.part* > $W/excluded_u.npy
( cd $W && sed 's/excluded_u_s00000-01750.npy/excluded_u.npy/' "$HERE"/excl_parts/JOINED.sha256 | sha256sum -c --quiet )
# run_watched LOG CMD...: run one resumable build step; if its log stops growing for STALL_SEC, stop that step's own
# process group (the PID started here, never a pattern) and rerun it, up to TRIES times. Finished pool jobs leave done
# markers and finished shards are skipped, so a rerun resumes. Added after a staging deadlock (Oct 31).
STALL_SEC=${STALL_SEC:-1800}; TRIES=${TRIES:-4}
run_watched() {
  local log=$1; shift
  local try pid last size t_last now
  for try in $(seq 1 "$TRIES"); do
    echo "== try $try: $*" >> "$log"
    setsid "$@" >> "$log" 2>&1 &
    pid=$!; last=-1; t_last=$(date +%s)
    while kill -0 "$pid" 2>/dev/null; do
      sleep 30
      size=$(stat -c %s "$log"); now=$(date +%s)
      if [ "$size" != "$last" ]; then last=$size; t_last=$now; tail -n 1 "$log"; fi
      if [ $(( now - t_last )) -ge "$STALL_SEC" ]; then
        echo "== no progress for $STALL_SEC s: stopping process group $pid (try $try of $TRIES)" | tee -a "$log"
        kill -TERM -- "-$pid" 2>/dev/null || true; sleep 10; kill -KILL -- "-$pid" 2>/dev/null || true
        break
      fi
    done
    wait "$pid" && return 0
  done
  echo "== step failed after $TRIES tries: $*" | tee -a "$log"; return 1
}
echo "== pool $A:$B with $P workers $(date -u +%FT%TZ)"
run_watched $R/stage_pool_build.log python3 "$HERE"/build_data.py pool --parquet $PQ --work $W --procs $P --shards $A:$B \
    --exclusions $W/excluded_u.npy --tree "$HERE"/fineweb_cc18_tree_9bb295d.json --download
run_watched $R/stage_merge_build.log python3 "$HERE"/build_data.py merge --parquet $PQ --work $W --procs $(( P < 16 ? P : 16 )) \
    --shards $A:$B --tree "$HERE"/fineweb_cc18_tree_9bb295d.json --cleanup
mv $W/pool/pool_v1_*.bin "$DEST"/
# verify every shard of the block against the shipped sums (pool_v1 list, extension list)
python3 - "$DEST" "$A" "$B" "$HERE/SHA256SUMS_pool_v1" "$HERE/SHA256SUMS_s00032-01750" <<'PY'
import hashlib, os, sys
from concurrent.futures import ThreadPoolExecutor
d, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
want = {}
for f in sys.argv[4:]:
    for line in open(f):
        h, n = line.split(); want[n] = h
names = [f"pool_v1_{k:05d}.bin" for k in range(a, b)]
def check(n):
    h = hashlib.sha256()
    with open(os.path.join(d, n), "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 24), b""): h.update(blk)
    return n, h.hexdigest() == want[n]
with ThreadPoolExecutor(16) as ex:
    bad = [n for n, ok in ex.map(check, names) if not ok]
print(f"{len(names)} shards checked, {len(bad)} bad", bad[:5])
sys.exit(1 if bad else 0)
PY
rm -rf $W
echo "== staged pool $A:$B into $DEST $(date -u +%FT%TZ)"
