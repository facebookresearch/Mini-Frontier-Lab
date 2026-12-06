cd /work/forge && python3 - <<'EOF'
p = 'lastline.py'; s = open(p).read()
old = 'IGN = r"(?:ignored|discarded|never read|never processed|not processed|skipped|dropped|excluded|never emitted)"'
assert old in s
s = s.replace(old, 'IGN = r"(?:ignored|discarded|never read|never processed|not processed|never examined|not examined|never seen|omitted|skipped|dropped|excluded|never emitted)"')
open(p, 'w').write(s)
p = 'finalize.py'; s = open(p).read()
old = "    wr(dst / 'instruction.md', tk + '\\n\\n' + io + '\\n'); wr(R / ('fincatU' if unaud else 'fincat') / (s + '.txt'), cat); return True"
assert old in s
new = """    if not s.startswith('ps-'):
        # every sed model reads text[:-1].split('\\n'); the writer often paraphrased that as "all lines except the last"
        import lastline
        t2, nfix = lastline.fix(tk)
        if nfix and len(t2.split()) >= 150 and t2.startswith('#'): tk = t2
        left = lastline.unfixed(tk)
        wr(R / 'lastfix' / (s + '.txt'), 'unfixed' if left else ('fixed' if nfix else 'none'))
        if left: shutil.rmtree(dst, ignore_errors=True); return False
""" + old
s = s.replace(old, new); open(p, 'w').write(s)
p = 'assemble.py'; s = open(p).read()
old = "        p = R / FIN / n / 'instruction.md'; return p.exists() and 'wall-clock time' in p.read_text()"
assert old in s
s = s.replace(old, "        p = R / FIN / n / 'instruction.md'; return p.exists() and 'wall-clock time' in p.read_text() and (n.startswith('ps-') or (R / 'lastfix' / (n + '.txt')).exists())")
open(p, 'w').write(s)
EOF
python3 lastline.py /work/forge/ticket | head -3; python3 -c "
import sys; sys.path.insert(0,'/work/forge')
import finalize, assemble" && echo IMPORT_OK; date -u +%H:%M:%S