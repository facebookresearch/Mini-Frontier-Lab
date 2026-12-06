mkdir -p /app/runs/main/code /app/runs/design /app/runs/selection /app/runs/ema_archive /app/submission/checkpoint /app/submission/stream /app/submission/train/code /dev/shm/run
R=/app/context/recipes/4-current-solution/recipe
cp $R/runs/main/code/*.py /app/runs/main/code/
cp $R/agent_originals/train.py /app/runs/main/code/train.py
cp $R/runs/design/design.py $R/runs/design/verify_math.py $R/runs/design/prepare_submission.py /app/runs/design/
cd /app/runs/design && (OPENBLAS_NUM_THREADS=1 nohup python3 design.py --steps 25400,7800,3200 > build.log 2> build.err &) 
date; echo started design
# disk write speed test
(dd if=/dev/zero of=/app/runs/ddtest bs=1M count=4000 conv=fdatasync 2>&1 | tail -1; rm -f /app/runs/ddtest) 
diff $R/agent_originals/train.py $R/runs/main/code/train.py
