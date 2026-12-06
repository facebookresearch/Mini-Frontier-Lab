#!/bin/bash
# round 5, stage 2a: split the teacher replies on on-policy wrap prefixes into dev / synthetic parts; print the dev ids to judge
TAG=$1; shift; P=/opt/grader/bin/python; out=""
for c in "$@"; do
  for f in $(ls gen | grep -E "^pw_${c}_${TAG}_[0-9]+\.jsonl$" | sed 's/.jsonl//'); do
    $P splitdev.py $f $f > /dev/null; [ -s gen/${f}_dev.jsonl ] && [ ! -f judged/${f}_dev.jsonl ] && out="$out,${f}_dev"
  done
  for s in 71 72; do [ -f gen/${TAG}_${c}_hf_s$s.jsonl ] && [ ! -f judged/${TAG}_${c}_hf_s$s.jsonl ] && out="$out,${TAG}_${c}_hf_s$s"; done
done
echo ${out:1}
