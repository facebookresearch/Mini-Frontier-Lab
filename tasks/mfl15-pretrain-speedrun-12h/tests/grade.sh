#!/bin/bash
# Inside the fresh grader container, as root: grade the delivered checkpoint (admission; the model in boxes of its own
# for the protocol-v2 held-out loss and the causality and cross-call checks; CORE). Every grading works in a new, empty
# work folder and starts from an empty /logs/verifier, so nothing from an earlier grading on the same machine can be
# reused.
set -uo pipefail
mkdir -p /logs/verifier
rm -rf /logs/verifier/reward.json /logs/verifier/reward.txt /logs/verifier/metrics.json /logs/verifier/grade_error.json \
  /logs/verifier/heldout_v2.json /logs/verifier/core.json /logs/verifier/causality.json \
  /logs/verifier/heldout_v2.tokens.npy /logs/verifier/heldout_v2.windows.npy /logs/verifier/graded
W=$(mktemp -d /tmp/grade.XXXXXX)
python3 /tests/grader/grade.py --submission /app/submission --stream /tests/eval/heldout_eval_v1.tokens \
  --bundle /tests/eval/eval_bundle --work "$W"
rc=$?
for f in heldout_v2.json core.json causality.json; do [ -f "$W/$f" ] && cp "$W/$f" /logs/verifier/; done
exit $rc
