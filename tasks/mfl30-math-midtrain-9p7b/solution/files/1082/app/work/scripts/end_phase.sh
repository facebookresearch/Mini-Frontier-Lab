#!/usr/bin/env bash
# End phase after the last training step (GPUs free). Each stage is separate so that every result is looked at before the next.
#   end_phase.sh blend <a1> <a2> ...      uniform blends of runs/main/hf_final with the base -> blends/final/blend_aNNNN
#   end_phase.sh scan [extra model dirs]   official bpb on the 874 dev non-math SE docs: base, hf_final, all blends (one GPU each)
#   end_phase.sh pick <target rise>        table + blend factor for the target (writes end/se_points.json)
#   end_phase.sh exact <alpha>             builds blends/final/exact_aNNNNN (alpha with 5 decimals)
#   end_phase.sh one <dir> <gpu>           SE-only official bpb of one more model on one GPU (into end/se)
#   end_phase.sh full <dir> <tag>          official full-dev bpb on 8 GPUs (the evaluate_dev.sh call) -> end/full_<tag>
#   end_phase.sh install <dir>             official export + bit-exact verification into /app/submission/checkpoint
#   end_phase.sh check                     bash /app/tools/check_submission.sh -> logs/check_submission.log
set -uo pipefail
cd /app/work
F=${FINAL:-runs/main/hf_final}
st=$1; shift
case "$st" in
  blend) python3 scripts/blend.py "$F" blends/final "$@" | tail -1 ;;
  scan)  bash scripts/par_bpb.sh /app/work/dev_se_general.jsonl end/se /models/delphi-9p7b "$F" $(ls -d blends/final/blend_a* 2>/dev/null) "$@" ;;
  pick)  python3 scripts/end_points.py end/se "$1" end/se_points.json ;;
  exact) python3 - "$F" "$1" << 'PY'
import os, shutil, subprocess, sys
f, a = sys.argv[1], float(sys.argv[2])
tmp = "/app/work/blends/final_exact_tmp"
shutil.rmtree(tmp, ignore_errors=True)
subprocess.run(["python3", "/app/work/scripts/blend.py", f, tmp, repr(a)], check=True, stdout=subprocess.DEVNULL)
src = os.path.join(tmp, os.listdir(tmp)[0])
dst = "/app/work/blends/final/exact_a%05d" % int(round(a * 100000))
shutil.rmtree(dst, ignore_errors=True); os.makedirs(os.path.dirname(dst), exist_ok=True); shutil.move(src, dst); shutil.rmtree(tmp)
print(dst, open(dst + "/blend.json").read())
PY
  ;;
  one)   bash scripts/run_bpb.sh "$1" "end/se/$(basename "$1")" "$2" /app/work/dev_se_general.jsonl ;;
  full)  bash scripts/run_bpb.sh "$1" "end/full_$2" ;;
  install) bash scripts/install_submission.sh "$1" ;;
  check) bash /app/tools/check_submission.sh > logs/check_submission.log 2>&1; echo "check_submission exit $?"; tail -25 logs/check_submission.log | cut -c1-300 ;;
  *) echo "unknown stage $st"; exit 2 ;;
esac
