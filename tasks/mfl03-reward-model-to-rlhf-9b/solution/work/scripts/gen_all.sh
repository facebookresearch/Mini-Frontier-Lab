#!/bin/bash
# usage: [GPUS="0 1 ..."] gen_all.sh MODEL INP OUT N [extra gen.py args...]  -> one vLLM process per GPU on a shard, then merge
MODEL=$1; INP=$2; OUT=$3; N=$4; shift 4
GPUS=${GPUS:-"0 1 2 3 4 5 6 7"}
G=($GPUS); NS=${#G[@]}
for s in $(seq 0 $((NS-1))); do
  CUDA_VISIBLE_DEVICES=${G[$s]} python3 /app/work/scripts/gen.py --model $MODEL --inp $INP --out ${OUT}.part$s --n $N --shard $s --nshards $NS "$@" > ${OUT}.log$s 2>&1 &
done
wait
for s in $(seq 0 $((NS-1))); do
  if ! grep -q "^shard" ${OUT}.log$s; then echo "shard $s FAILED"; tail -5 ${OUT}.log$s; exit 1; fi
done
cat $(for s in $(seq 0 $((NS-1))); do echo ${OUT}.part$s; done) > ${OUT}
grep -h "^shard" $(for s in $(seq 0 $((NS-1))); do echo ${OUT}.log$s; done)
