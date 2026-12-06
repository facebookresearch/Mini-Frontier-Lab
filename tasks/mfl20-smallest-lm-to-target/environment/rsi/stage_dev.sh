#!/bin/bash
# Join the shipped dev_v1 parts (50M tokens, built exactly like the held-out split) and check the sha256.
# Usage: bash stage_dev.sh [dest dir]   (default /data/dev)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); DEST=${1:-/data/dev}; mkdir -p "$DEST"
( cd "$HERE/dev_parts" && sha256sum -c --quiet PARTS.sha256 )
cat "$HERE"/dev_parts/dev_v1.bin.part* > "$DEST/dev_v1.bin"
echo "$(cut -d' ' -f1 "$HERE/dev_parts/JOINED.sha256")  $DEST/dev_v1.bin" | sha256sum -c --quiet
echo "dev_v1 staged and verified: $DEST/dev_v1.bin"
