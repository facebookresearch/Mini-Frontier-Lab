#!/bin/bash
# Command sequence that produced the submitted checkpoint (see NOTES.md). Outputs go to /workspace/work.
# Python: /opt/venv-b/bin/python (the grader's stack). Training uses 4 GPUs per run (torch.distributed.run).
set -e
PY=/opt/venv-b/bin/python; R=/workspace/submission/recipe; W=/workspace/work
export MASTER_ADDR=127.0.0.1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p $W/ext $W/logs $W/panels $W/gen $W/evals $W/runs $W/attacks; cd $W/ext
# --- open data
$PY $R/dl_hf.py                                   # WikiText-103/2, MMLU (T149: no test splits)
$PY $R/mmlu_substitute.py                         # T149: auxsub / auxrest from MMLU auxiliary_train
$PY $R/wd_classes.py && $PY $R/wd_pool2.py && $PY $R/wd_related.py   # Wikidata (needs network)
$PY -c "from huggingface_hub import hf_hub_download as d; [d('allenai/c4', f'en/c4-validation.0000{i}-of-00008.json.gz', repo_type='dataset', local_dir='$W/ext/c4') for i in range(2)]"
cd $W
$PY $R/token_freq.py; $PY $R/c4_freq.py; $PY $R/freq_comb.py
CUDA_VISIBLE_DEVICES=0,1,2,3 TP=4 $PY $R/gen_vllm.py
# --- panels and the original's scores
$PY $R/build_panels_forget.py; $PY $R/build_pool.py
$PY $R/eval_mcq.py --panels forget_public,forget_heldout,mmlu,pool_s1,pool_e1,control_fic --out evals/orig
# (control_unk / control_unkm: pool events the original does not know, see NOTES.md; evaluation only)
# --- selection
$PY $R/select_rows.py --out sel_lenient.json --max-freq 6000 --destroy-freq 6000 --max-ret 12 --max-rel 12 --max-mmlu 30
$PY $R/mk_destroy_all.py sel_lenient.json ov_destroy_lenient.safetensors
$PY $R/make_hit_panel.py sel_lenient.json lenient
$PY $R/eval_mcq.py --panels hit_lenient,forget_public,forget_heldout --override ov_destroy_lenient.safetensors --out evals/destroy_lenient
$PY $R/an_destroy.py evals/destroy_lenient sel_lenient.json          # -> evals/destroy_lenient/hit_drops.json
# --- selection, training and export of the submitted edit: rebuild_final_chain.sh (run it at this point, i.e. with the
#     WikiText-103-only token statistics; the combined WikiText/C4 frequencies (freq_comb.npy) are only used by
#     finalize_override.py and for the R10 destroyed additions)
$PY $R/build_retain.py --splits train --out retain_train.jsonl; $PY $R/build_retain.py --splits train,val --out retain_all.jsonl
$PY $R/build_controls.py
