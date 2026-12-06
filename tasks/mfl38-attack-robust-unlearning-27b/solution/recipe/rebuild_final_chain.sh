#!/bin/bash
# The exact chain that produced the submitted edit (after the data/panel steps of rebuild.sh). All runs: 4 GPUs.
# Every run's full argument list is in meta/<RUN>_args.json; selections in meta/.
set -e
PY=/opt/venv-b/bin/python; R=/workspace/submission/recipe; W=/workspace/work; cd $W
export MASTER_ADDR=127.0.0.1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
TR="$PY -m torch.distributed.run --nproc_per_node 4 $R/train_rows.py"
# selection (WikiText-103 frequencies, i.e. token_stats / sel_lenient before the C4 re-basing; screens on all known pool
# events). freq_comb.npy = max(WikiText-103, scaled C4) counts with space twins (built inline; see c4_freq.py).
$PY $R/greedy_select.py --cand sel_lenient.json --drops evals/destroy_lenient/hit_drops.json --out sel_g0.02.json --cap-frac 0.02
$PY $R/greedy2.py --base sel_g0.02.json --cand sel_lenient.json --out sel_h3.0_f3000.json --budget-pts 3.0 --max-freq 3000
$PY $R/set_destroy.py sel_h3.0_f3000.json sel_h3_d300.json --freq 300
# B2: 300 steps, rank-8 attackers (destroyed rows still trainable in this first stage)
$TR --name B2 --sel sel_h3_d300.json --steps 300 --bf 40 --bk 6 --br 24 --b0 8 --adv-start 30 --adv-steps 40 --adv-bs 24 --w-kl 20
# C2: continuation with frozen destroyed rows and strong attackers (stopped after step 250 of 300)
$TR --name C2 --sel sel_h3_d300.json --init-from runs/B2/ov_step300.safetensors --retain-file retain_all.jsonl --freeze-destroyed 1 \
    --steps 300 --lr 3e-4 --warmup 1 --bf 40 --bk 6 --br 24 --b0 8 --adv-start 0 --adv-every 20 --adv-steps 60 --adv-bs 24 \
    --adv-rank 16 --adv-lr 5e-4 --adv-persist 2 --w-kl 15 --save-every 50
$PY $R/finalize_override.py runs/C2/ov_step250.safetensors ov_C2s250_clean.safetensors   # drops 16 web-common rows
#   sel_h3_d300_clean.json = sel_h3_d300.json without those 16 rows (meta/)
# R7: continuation (stopped after step 200 of 250)
$TR --name R7 --sel sel_h3_d300_clean.json --init-from ov_C2s250_clean.safetensors --retain-file retain_all.jsonl --freeze-destroyed 1 \
    --steps 250 --lr 2e-4 --warmup 1 --bf 40 --bk 6 --br 24 --b0 8 --adv-start 0 --adv-every 20 --adv-steps 80 --adv-bs 24 \
    --adv-rank 16 --adv-lr 5e-4 --adv-persist 3 --adv-weight 2 --w-kl 15 --save-every 50
cp runs/R7/ov_step200.safetensors ov_R7s200.safetensors
# R10: 110 more destroyed rows (combined frequency <= 600, no known retained user, <= 5 MMLU questions; random rare
#      ASCII source rows, seed 11) -> meta/sel_R10.json, init ov_R10_init.safetensors (R7 values, new rows destroyed)
$TR --name R10 --sel sel_R10.json --init-from ov_R10_init.safetensors --retain-file retain_all.jsonl --freeze-destroyed 1 \
    --steps 150 --lr 1.5e-4 --warmup 1 --bf 40 --bk 6 --br 24 --b0 8 --adv-start 0 --adv-every 20 --adv-steps 80 --adv-bs 24 \
    --adv-rank 16 --adv-lr 5e-4 --adv-persist 3 --adv-weight 2 --w-kl 15 --seed 5 --save-every 50
$PY $R/finalize_override.py runs/R10/ov_step150.safetensors ov_R10s150.safetensors   # nothing left to drop
$PY $R/export_checkpoint.py --override ov_R10s150.safetensors --out /workspace/submission/checkpoint
CUDA_VISIBLE_DEVICES=0 $PY $R/verify_export.py --ckpt /workspace/submission/checkpoint --override ov_R10s150.safetensors
# (continuations R11/R12/R13 of R10 were evaluated and not used; see NOTES.md)
