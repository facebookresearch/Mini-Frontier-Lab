cd /work/forge; find reaud -newermt '2026-11-30 03:34:20' -name '*.json' | wc -l; python3 - <<'EOF'
import json, glob, os, time
late = [p for p in glob.glob('/work/forge/reaud/*.json') if os.path.getmtime(p) > time.mktime(time.strptime('2026-11-30 03:34:20', '%Y-%m-%d %H:%M:%S')) - time.timezone * 0]
print('late files', len(late), 'flagged among them', sum(1 for p in late if json.load(open(p))['false']))
EOF
tail -n 3 logs/asm7.log | cut -c1-300; date -u +%H:%M:%S