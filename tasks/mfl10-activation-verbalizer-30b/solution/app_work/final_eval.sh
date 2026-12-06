#!/bin/bash
# usage: final_eval.sh tag1:adapter1 tag2:adapter2 ... (up to 8, one GPU each), then compare on GPU 0
cd /app/work
i=0; tags=""
for spec in "$@"; do
  tag=${spec%%:*}; ad=${spec#*:}
  ./honest_eval.sh $ad $tag $i > logs/honest_$tag.txt 2>&1 &
  tags="$tags $tag"; i=$((i+1))
done
wait
CUDA_VISIBLE_DEVICES=0 python3 compare.py $tags > logs/compare_final.txt 2>&1
python3 show_honest.py $tags
grep -E "^[a-z0-9_]+ +para" logs/compare_final.txt
