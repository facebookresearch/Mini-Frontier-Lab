pkill -TERM -f '^python3 -u metrics.py' || true
python3 -u metrics.py >> logs/metrics 2>&1