cat > /app/runs/main/launch.sh <<'EOF'
#!/bin/bash
set -euo pipefail
cd /app/runs/main
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=2
export FA3_LOCAL_DIR=${FA3_LOCAL_DIR:-/opt/fa3/build/torch210-cxx11-cu128-x86_64-linux}
python3 -m torch.distributed.run --standalone --nproc_per_node=8 code/train.py \
 --preset modern --depth 22 --aspect 69 --head-dim 128 --override n_kv_head=6 --override pair_buckets=1048576 \
 --seq-len 2048 --vocab 65536 --batch-tokens 524288 --device-batch 16 --optimizer muon --fp8 \
 --matrix-lr .016 --embedding-lr .20 --unembedding-lr .006 --scalar-lr .40 --muon-wd .28 \
 --schedule wsd --warmup-steps 550 --cooldown-frac .48 --final-lr-frac .025 --fp8-cooldown-frac .12 \
 --ema-beta .997 --ema-start-frac .45 --ema-every 8 --seed 43 --log-every 20 \
 --ckpt-every-sec 2400 --resume-root /dev/shm/run \
 --snap-at .52,.57,.62,.67,.71,.75,.79,.82,.85,.88,.91,.94,.97 --snap-dir /app/runs/ema_archive \
 --eval-sets D_S=/data/pools/final/dev/D_S,D_E=/data/pools/final/dev/D_E --eval-at .24,.52,.62,.70,.78,.86,.94,.98 \
 --pools E=/data/pools/tok/E,S=/data/pools/final/S,R=/data/pools/final/R \
 --stream /app/runs/main/stream/stream.npy --out-dir /app/runs/main "$@"
EOF
chmod +x /app/runs/main/launch.sh
cd /app && (nohup /app/runs/main/launch.sh > /app/runs/main/train.out 2>&1 < /dev/null &)
date; echo launched; sleep 45; tail -c 1500 /app/runs/main/train.out; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
