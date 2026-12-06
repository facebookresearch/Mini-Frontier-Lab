pkill -TERM -f '^python3 -u audit.py' || true
python3 -u audit.py 55 >> logs/qa 2>&1