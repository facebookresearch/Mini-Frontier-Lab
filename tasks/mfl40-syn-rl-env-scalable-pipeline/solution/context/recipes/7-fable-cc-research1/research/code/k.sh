#!/bin/bash
# kill processes whose command line matches the regex in $1 (never this script or its caller); usage: bash k.sh '<regex>'
me=$$; parent=$PPID
for pid in $(pgrep -f -- "$1"); do
  [ "$pid" = "$me" ] && continue; [ "$pid" = "$parent" ] && continue
  kill "$pid" 2>/dev/null
done
