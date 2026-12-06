#!/bin/bash
# run.sh VERSION_FILE TAG VARIANT SEED [SEARCH_SEC]   -> /tmp/sim/out/TAG_VARIANT_SEED/
V=$1; TAG=$2; VAR=$3; SEED=$4; SS=${5:-17}
D=/tmp/sim/out/${TAG}_${VAR}_${SEED}
rm -rf $D; mkdir -p $D/code $D/bank $D/pub $D/root
cp $V $D/code/endgame.py; cp /tmp/sim/worker.py $D/code/worker.py
for s in 18928 20748 22568 24388 25844 27300 28756 29848 30940 32032 33124 34216 35308; do : > $D/bank/ema_$s.pt; done; : > $D/bank/A.pt
echo '{"sequence_len": 2048}' > $D/config.json
export SIM_VARIANT=$VAR SIM_SEED=$SEED PYTHONDONTWRITEBYTECODE=1
[ "${6:-}" = nocomp ] && export EG_NO_COMPOSITE=1
python3 $D/code/endgame.py --root $D/root --bank $D/bank --sub $D/pub --config $D/config.json --publish $D/pub \
   --search-sec $SS --host-freq none > $D/endgame.log 2>&1
echo "exit $?" >> $D/endgame.log
