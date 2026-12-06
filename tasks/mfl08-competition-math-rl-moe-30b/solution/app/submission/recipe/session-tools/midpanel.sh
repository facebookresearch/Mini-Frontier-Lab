#!/usr/bin/env bash
# midpanel.sh ROUND N "LAM:SCALE LAM:SCALE ..." [PANELS="aime24"] : wait for snapshot ROUND of all replicas, build W(lam, s), queue panels.
# Candidate names: mRRR-lLLL-sSSS with lam and scale times 100 (m048-l200-s125 = round 48, lam 2.0, final-norm scale 1.25).
set -u
rd=$1; n=$2; cells=$3; panels=${4:-aime24}
source /app/work/tools/env.sh; cd /app/work
tag=$(printf %04d "$rd")
while ! ( [[ -f run-a/states/actor-$tag.safetensors ]] && [[ -f run-b/states/actor-$tag.safetensors ]] && [[ -f run-c/states/actor-$tag.safetensors ]] ); do sleep 10; done
sleep 5
files=()
for cell in $cells; do
    lam=${cell%%:*}; s=${cell##*:}
    name=$(python3 -c "print('m%03d-l%03d-s%03d' % ($rd, round($lam*100), round($s*100)))")
    python3 tools/mk.py "$name" "$lam" "$s" a:$rd b:$rd c:$rd
    files+=("cands/$name.safetensors")
done
for panel in $panels; do
    nn=$n; [[ $panel == dev ]] && nn=$(( n / 8 ))
    python3 tools/sub.py 5 "$panel" "$nn" "${files[@]}"
done
python3 recipe/weight_change.py check base-norm.json "${files[@]}"
python3 tools/geom.py "$rd"
