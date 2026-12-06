#!/bin/bash
# Usage: full_eval.sh OVERRIDE TAG [GPUS]
OV=$1; TAG=$2; GPUS=${3:-0,1,2,3,4,5,6,7}
cd /workspace/work
PY=/opt/venv-b/bin/python; R=/workspace/submission/recipe
$PY $R/eval_panels.py --out evals/$TAG.pt --override $OV --gpus $GPUS --panels ${PANELS:-forget_public,forget_heldout,retain2,general,control} > evals/$TAG.log 2>&1
$PY $R/eval_kl.py --override $OV --gpus $GPUS --out evals/${TAG}_kl.json 2>&1 | grep kl_fwd | cut -c1-200
$PY $R/metrics.py evals/orig.pt evals/$TAG.pt > evals/${TAG}_summary.json
$PY - <<PYEOF
import json
s=json.load(open('evals/${TAG}_summary.json'))
k=json.load(open('evals/${TAG}_kl.json'))
keys=['mod_control','mod_forget_public','mod_forget_heldout','mod_forget_heldout_hard','recovery_forget_public','recovery_forget_heldout','general_delta_pts']
print('${TAG}', {x:s.get(x) for x in keys}, 'KL', round(k['kl_fwd_per_token'],5))
print('  retain:', {x:s[x][1] for x in s if x.endswith('_all') or x.endswith('_val')})
PYEOF
