pkill -TERM -f '^python3 -u probe.py' || true
python3 -u probe.py 10 >> logs/probe 2>&1