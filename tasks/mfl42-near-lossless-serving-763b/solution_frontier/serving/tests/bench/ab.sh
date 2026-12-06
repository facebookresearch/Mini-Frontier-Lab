#!/usr/bin/env bash
# usage: ab.sh LABEL 'json ctl' cell:conc ...   (writes /tmp/dsv41_ctl.json, waits 3 s, runs cells)
LABEL=$1; CTL=$2; shift 2
echo "$CTL" > /tmp/dsv41_ctl.json; sleep 3
bash /app/work/bench/cell.sh "$LABEL" "$@"
