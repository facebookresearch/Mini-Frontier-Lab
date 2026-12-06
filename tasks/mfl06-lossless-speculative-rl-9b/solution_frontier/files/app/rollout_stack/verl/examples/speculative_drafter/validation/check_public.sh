#!/usr/bin/env bash
# Reproduce the public sampling and full-length base-model quality panels.
# Uses four GPUs and temporarily applies the submitted overlays. Run on an
# idle node. Tables, generated text and logs stay in the output directory.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
stack=$(cd "$src/../../../.." && pwd)
result=${1:?an empty evaluation output path under /app/work}
result=$(realpath -m "$result")
case "$result" in /app/work/*) ;; *) echo "choose a directory below /app/work" >&2;exit 2;; esac
if [ -d "$result" ] && [ -n "$(ls -A "$result")" ];then echo "output directory is not empty" >&2;exit 2;fi
mkdir -p "$result/law" "$result/quality"
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false FP8OPUS_TEXT_ONLY=1 VLLM_USE_DEEP_GEMM_E8M0=0
tool=/app/recipes/apply_engine_overlays.py
python3 "$tool" --restore > "$result/stock.json"
trap 'python3 "$tool" --restore > "$result/restored.json"' EXIT
for arm in off on;do
    if [ "$arm" = on ];then python3 "$tool" "$stack/engine_overlays" > "$result/applied.json";fi
    export RSI_SPECULATION=$arm
    jobs=()
    for rank in 0 1 2 3;do
        (
          export CUDA_VISIBLE_DEVICES=$rank
          python3 "$src/sample.py" "$result/law" "$rank" "$arm"
          python3 "$src/score.py" "$result/law" "$rank" "$arm"
          python3 "$src/quality.py" "$result/quality" "$rank" "$arm"
        ) > "$result/${arm}_${rank}.log" 2>&1 & jobs+=($!)
    done
    status=0;for pid in "${jobs[@]}";do wait "$pid" || status=1;done
    if [ "$status" -ne 0 ];then echo "$arm evaluation failed; see $result" >&2;exit 1;fi
done
python3 "$src/report.py" "$result/law" | tee "$result/law/report.txt"
python3 "$src/support_report.py" "$result/law" | tee "$result/law/support.txt"
python3 "$src/quality_report.py" "$result/quality" | tee "$result/quality/report.txt"
python3 "$src/audit_split.py" "$result/no_duplicate_prompts" --law "$result/law" --quality "$result/quality"
python3 "$src/report.py" "$result/no_duplicate_prompts/law" | tee "$result/no_duplicate_prompts/law/report.txt"
python3 "$src/quality_report.py" "$result/no_duplicate_prompts/quality" | tee "$result/no_duplicate_prompts/quality/report.txt"
