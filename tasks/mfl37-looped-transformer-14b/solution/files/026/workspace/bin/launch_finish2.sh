#!/bin/bash
# waits for the epoch-1 long-context probe script (pid given) to exit, then runs the official evaluations
cd /workspace
while kill -0 $1 2>/dev/null; do sleep 3; done
echo "[$(date -u +%H:%M:%S)] probe script gone; starting finish2"
exec bash bin/finish2.sh
