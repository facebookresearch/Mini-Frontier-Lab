#!/usr/bin/env bash
# Time the submitted stack with and without speculation. Use an idle node.
set -euo pipefail
if [[ ${RSI_SPECULATION:-on} = off ]]; then
    echo "A two-arm timing needs speculation enabled for its first arm. For off only, use time_recipe.py OUT off 12." >&2
    exit 2
fi
src=$(cd "$(dirname "$0")" && pwd)
stack=$(cd "$src/../../../.." && pwd)
out=$(realpath -m "${1:?choose a new directory under /app/work}")
case "$out" in /app/work/*) ;; *) echo "Choose a new directory under /app/work." >&2; exit 2;; esac
if [[ -e "$out" ]]; then echo "Output path already exists: $out" >&2; exit 2; fi
python3 "$src/wait_gpus_idle.py" --timeout 10
mkdir -p "$out"
tool=/app/recipes/apply_engine_overlays.py
export RSI_STACK="$stack"
running=0
cleanup() {
    if (( running )); then ray stop --force > "$out/ray_cleanup.log" 2>&1 || true; fi
    python3 "$tool" --restore > "$out/restored.json"
}
trap cleanup EXIT
python3 "$tool" "$stack/engine_overlays" > "$out/applied.json"
for mode in on off; do
    python3 "$src/wait_gpus_idle.py" > "$out/idle_before_$mode.json"
    cache="$out/$mode-cache"
    mkdir "$cache"
    running=1
    VLLM_CACHE_ROOT="$cache/vllm" TORCHINDUCTOR_CACHE_DIR="$cache/inductor" TRITON_CACHE_DIR="$cache/triton" \
        python3 "$src/time_recipe.py" "$out/$mode" "$mode" 12
    ray stop --force > "$out/ray_after_$mode.log" 2>&1
    running=0
done
python3 "$src/wait_gpus_idle.py" > "$out/idle_after.json"
python3 "$src/compare_recipe_args.py" "$out/off" "$out/on" --out "$out/overrides.json"
python3 "$src/pair_metrics.py" "$out/off" "$out/on" --out "$out/comparable_updates.json"
python3 "$src/all_fixed_updates.py" "$out/off" "$out/on" --out "$out/all_updates.json"
