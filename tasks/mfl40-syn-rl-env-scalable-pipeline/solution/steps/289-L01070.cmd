cd /work/forge && python3 - <<'EOF'
p = 'mk4b.py'; s = open(p).read()
a = s.index("- **Difficulty for the 27B**"); b = s.index("- **Near-duplicates**")
new = '''- **Difficulty for the 27B**: measured on the same environments, models and tests, but with the earlier draft
  instructions (samples s0–s2; table above); the sample on final-form tasks (s3) had {s3n} ended attempts when I
  stopped. Ended attempts on draft versions: {sb}. A task needs at least two finished failures in its first four
  finished attempts, so a task solved once in two attempts is undecided and a task solved twice is probably lost;
  `merge-multi-line-observation` (solved twice) is excluded by name, the dead-code task that was solved twice is
  excluded by the effect probe. A more precise ticket could make a task easier than its draft version was; that was
  not measured.
'''
s = s[:a] + new + s[b:]
old = "rows = '\\n'.join("
assert old in s
s = s.replace(old, '''import subprocess
st = json.loads(subprocess.run(['python3', R + '/stats.py'], capture_output=True, text=True, cwd=R).stdout)['samples']
def fam_sum(pref):
    t = a = sv = two = one = 0
    for sn in ('s0', 's1', 's2'):
        for name, r in st.get(sn, {}).get('tasks', {}).items():
            if (name.startswith('ps-')) != (pref == 'ps'): continue
            t += 1; a += r['_n']; k = r.get('resolved', 0); sv += k; two += k >= 2; one += k == 1
    return f"{'PostScript' if pref == 'ps' else 'sed'} {t} tasks, {a} ended attempts, {sv} solved ({two} tasks solved twice, {one} solved once)"
sb = fam_sum('sed') + '; ' + fam_sum('ps')
s3n = sum(r['_n'] for r in st.get('s3', {}).get('tasks', {}).values())
rows = '\\n'.join(''', 1)
open(p, 'w').write(s)
p = 'mkreport.py'; s = open(p).read()
s = s.replace("(family/tier, earlier I/O contract)", "(family/own category; current I/O contract)")
open(p, 'w').write(s)
EOF
python3 mk4b.py && sed -n '/Difficulty for the 27B/,/not measured/p' /var/log/rsi/research/parts/4b.md; grep -c REAUD logs/reaud3.log; date -u +%H:%M:%S