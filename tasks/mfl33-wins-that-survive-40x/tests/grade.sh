#!/bin/bash
# Inside the grader image (root): grade the submission. grade.py reads only the declared files and drops to user rsi
# for submission code. The training pool is the image's /opt/pool (shards 0-127).
set -uo pipefail
mkdir -p /logs/verifier /grade
# one CPU thread count on every provider: Daytona 8xH100 sandboxes export OMP_NUM_THREADS=128 to every process (Nov 5);
# the grader, the GPU check and the scorer inherit this; the graded runs get their own clean environment (also 8)
export OMP_NUM_THREADS=8
# Here at the top of grade.sh, which runs as root in both grading modes (test.sh's in-image branch and the nested
# container start it); grade.py and score.py pass LD_LIBRARY_PATH and TRITON_LIBCUDA_PATH on to the unprivileged runs.
  # libcuda lines, v2 (TEMPLATE step 2, Nov 1). Some GPU hosts (Daytona's H200 machines) provide libcuda.so.1 without
  # refreshing the linker cache: torch finds it, but triton (torch.compile, vLLM) looks it up with ldconfig and stops with
  # "libcuda.so cannot found". Refresh the cache (as root). If libcuda is still unlisted, append the one folder holding
  # libcuda.so.1 to LD_LIBRARY_PATH and point TRITON_LIBCUDA_PATH at it. No `grep -q` here: under pipefail its early
  # exit can kill ldconfig with SIGPIPE, and the check then reads "missing".
  ldconfig 2> /dev/null || true
  if ! ldconfig -p 2> /dev/null | grep 'libcuda\.so\.1' > /dev/null; then
    for d in /usr/lib/x86_64-linux-gnu /usr/lib64 /usr/local/nvidia/lib64 /usr/local/nvidia/lib; do
      if [ -e "$d/libcuda.so.1" ]; then
        export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$d" TRITON_LIBCUDA_PATH="$d"
        break
      fi
    done
  fi
python3 /tests/grader/grade.py --submission /app/submission --ledger /var/log/rsi/ledger/runs.jsonl \
  --pool /opt/pool --work /grade
