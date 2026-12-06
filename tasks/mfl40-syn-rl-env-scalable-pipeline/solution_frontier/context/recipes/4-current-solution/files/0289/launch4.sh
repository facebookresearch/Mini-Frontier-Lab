#!/bin/bash
# usage: launch4.sh <list> <n> <logname> [capfile]
cd /app/work
CAPFILE=${4:-cap_w4.txt} VAL_CONC=44 nohup python3 orch4.py "$1" 0 "$2" low > "$3" 2>&1 &
echo $! > "$3.pid"
