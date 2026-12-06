#!/bin/bash
# Run solution + verifier of a candidate in a throwaway container and show the verifier's error. ./oracle_dbg.sh <slug>
s=$1; d=/tmp/forge/candidates/$s
w=""; [ -d $d/environment/work ] && w="-v $d/environment/work:/work_src:ro"
timeout 300 docker run --rm --network=none $w -v $d/solution:/solution:ro -v $d/tests:/tests_src:ro python:3.12-slim-bookworm bash -c '
mkdir -p /work /tests /logs/verifier; [ -d /work_src ] && cp -a /work_src/. /work/; cp -a /tests_src/. /tests/; cd /work
bash /solution/solve.sh >/tmp/solve.log 2>&1; echo "solve rc $?"
PYTHONHASHSEED=0 python3 -B /tests/verify.py 2>&1 | tail -n 6 | cut -c1-700'
