#!/usr/bin/env bash
# stop_samplers.sh PATTERN : stop every sampler supervisor whose command line matches PATTERN, with its engine
set -u
pat=${1:?pattern}
sups=$(pgrep -f "recipe/sampler.sh $pat" || true)
for sup in $sups; do kill -STOP "$sup" 2>/dev/null; kill -TERM -- "-$sup" 2>/dev/null; done
sleep 5
for sup in $sups; do kill -KILL -- "-$sup" 2>/dev/null; kill -KILL "$sup" 2>/dev/null; done
sleep 1
echo "stopped supervisors: $sups"
