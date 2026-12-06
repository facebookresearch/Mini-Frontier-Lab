cd /work/forge && mkdir -p trim2 && python3 - <<'EOF'
p = 'finalize.py'; s = open(p).read()
old = "    wr(dst / 'instruction.md', tk + '\\n\\n' + io + '\\n'); wr(R / ('fincatU' if unaud else 'fincat') / (s + '.txt'), cat); return True"
assert old in s
new = """    q2 = R / 'reaud' / (s + '.json'); t2m = R / 'trim2' / (s + '.txt')
    if t2m.exists(): t2m.unlink()
    if not unaud and cat == 'trimmed' and q2.exists():
        # second audit of the trimmed text flagged 1-2 further sentences: delete them too
        f2 = json.loads(q2.read_text())['false']
        if f2 and len(f2) <= 2:
            r2 = __import__('trim').trimmed(tk, [f['quote'] for f in f2])
            if r2 and len(r2[0].split()) >= 150 and r2[0].startswith('#'): tk = r2[0]; wr(t2m, str(r2[1]))
""" + old
s = s.replace(old, new); open(p, 'w').write(s)
p = 'assemble.py'; s = open(p).read()
old = "    t0_ = [n for n in trimmed if ra(n) == 0]; bad = [n for n in trimmed if ra(n)]"
assert old in s
s = s.replace(old, "    t2x = lambda n: (R / 'trim2' / (n + '.txt')).exists()   # second audit's 1-2 flagged sentences were deleted as well\n    t0_ = [n for n in trimmed if ra(n) == 0] + [n for n in trimmed if ra(n) and t2x(n)]; bad = [n for n in trimmed if ra(n) and not t2x(n)]")
old = "{None: '', 0: '+reaudited-clean'}.get(ra(n), '+reaudit-flagged')"
assert old in s
s = s.replace(old, "('+reaudited+trimmed-again' if (ra(n) and t2x(n)) else {None: '', 0: '+reaudited-clean'}.get(ra(n), '+reaudit-flagged'))")
open(p, 'w').write(s)
p = 'mk4b.py'; s = open(p).read()
old = "`trimmed+reaudit-flagged` = the second audit flagged something again;"
assert old in s
s = s.replace(old, "`trimmed+reaudited+trimmed-again` = the second audit flagged 1–2 further sentences and those were deleted\ntoo (not audited a third time); `trimmed+reaudit-flagged` = the second audit flagged sentences that could not be\ndeleted (3 or more, or not locatable);")
s = s.replace("written with method A. When more than 400 tasks were eligible the tiers were filled in this order: clean, trimmed and\nre-audited clean, trimmed (1 sentence), trimmed (2–3), re-audit-flagged, draft-based;", "written with method A. When more than 400 tasks were eligible the tiers were filled in this order: clean, trimmed and\nre-audited (clean, or trimmed again), trimmed without a second audit, re-audit-flagged, draft-based;")
open(p, 'w').write(s)
EOF
python3 -c "
import sys; sys.path.insert(0,'/work/forge'); import finalize, assemble; print('IMPORT_OK')"; grep -c REAUD logs/reaud3.log; date -u +%H:%M:%S