#!/bin/bash
# Grader side only: join the shipped hidden_v1 parts and check them. Usage: bash join_hidden.sh <parts dir> <out file>
set -euo pipefail
D=$1; OUT=$2
( cd "$D" && sha256sum -c --quiet PARTS.sha256 )
cat "$D"/hidden_v1.bin.part* > "$OUT"
echo "$(cut -d' ' -f1 "$D"/JOINED.sha256)  $OUT" | sha256sum -c --quiet
echo "hidden_v1 joined and verified: $OUT"
