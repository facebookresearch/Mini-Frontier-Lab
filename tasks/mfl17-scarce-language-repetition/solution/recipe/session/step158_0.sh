set -e
cp /app/submission/legality.py /app/runs/legal/legality_pair_table_v1.py      # the first version (pair table only), kept for the record
cp /app/runs/legal2/new/legality.py /app/submission/legality.py
cp /app/runs/legal2/new/legality_table.npz /app/submission/legality_table.npz
cp /app/runs/legal2/new/legality.py /app/runs/legal2/new/legality_table.npz /tmp/egtest/sub/
cp /app/runs/selection/worker.py /tmp/worker.py.bak2
python3 - <<'EOF'
p = '/app/runs/selection/worker.py'
s = open(p).read()
old = '''        flat = LEG.flat_index(x) if legality else None
        if flat is not None:           # the rule must never hit a token that actually follows
            yy = y.view(-1)
            pos = torch.nonzero(yy >= 0).squeeze(1)
            forbidden_targets += int(torch.isin(pos * V + yy[pos], flat).sum())
        for si, s in enumerate(scales):
            lg = logits if (s == 1.0 and (flat is None or len(scales) == 1)) else logits * s
            if flat is not None:
                LEG.apply_(lg, x, flat)
'''
new = '''        m = LEG.mask(x) if legality else None
        if m is not None:              # the table must never cover a token that actually follows
            yy = y.view(-1)
            pos = torch.nonzero(yy >= 0).squeeze(1)
            forbidden_targets += int(m[pos, yy[pos]].sum())
        for si, s in enumerate(scales):
            lg = logits if (s == 1.0 and (m is None or len(scales) == 1)) else logits * s
            if m is not None:
                LEG.apply_(lg, x, m)
'''
assert s.count(old) == 1
s = s.replace(old, new)
assert s.count('        del logits, flat\n') == 1
s = s.replace('        del logits, flat\n', '        del logits, m\n')
open(p, 'w').write(s)
p = '/app/runs/selection/realtest.sh'
s = open(p).read()
old = 'cp /app/submission/model.py /app/submission/gpt_model.py /app/submission/flash_attention.py /app/submission/legality.py $TS/'
assert s.count(old) == 1
s = s.replace(old, 'cp /app/submission/model.py /app/submission/gpt_model.py /app/submission/flash_attention.py /app/submission/legality.py /app/submission/legality_table.npz $TS/')
open(p, 'w').write(s)
p = '/app/runs/selection/finalize.py'
s = open(p).read()
old = '''for f in ('build_pairs.py', 'check_pools.py', 'test_module.py', 'legal_gain.py', 'legality_check.json', 'legal_gain_snapshots.txt'):
    cp('/app/runs/legal/' + f, train / 'selection' / 'legality' / f)     # the tokenizer-legality table: derivation and checks
'''
new = '''for f in ('build_reenc.py', 'make_table.py', 'scan_reenc.py', 'scan_summary.json', 'test_module2.py', 'test_module2.json',
          'check_module_pools2.py', 'module_pool_checks.json', 'mass_cpu.py', 'measurements.txt'):
    cp('/app/runs/legal2/' + f, train / 'selection' / 'legality' / f)    # the tokenizer-legality table: derivation and checks
for f in ('build_pairs.py', 'check_pools.py', 'test_module.py', 'legal_gain.py', 'legality_check.json', 'legal_gain_snapshots.txt',
          'legality_pair_table_v1.py'):
    cp('/app/runs/legal/' + f, train / 'selection' / 'legality' / 'first_version' / f)   # the earlier, smaller pair table
'''
assert s.count(old) == 1
s = s.replace(old, new)
open(p, 'w').write(s)
EOF
grep -n "LEG\.\|del logits" /app/runs/selection/worker.py; python3 -c "import ast; [ast.parse(open('/app/runs/selection/'+f).read()) for f in ('worker.py','finalize.py')]; print('syntax ok')"
ls -la /app/submission/ | grep legal; du -sb --exclude=checkpoint /app/submission | cut -f1
