cd /work/forge && python3 - <<'EOF'
import re, glob, os, collections
DET = re.compile(r"(except (for )?the (last|final) line|all but the (last|final) line|excluding the (last|final) line|(last|final) line (is|are) (ignored|dropped|skipped|discarded|not processed|excluded|never read|never processed)|without the (last|final) line|second-to-last line|ignoring the (last|final) line|except the last\b(?! char)|but the last\b(?! char)|except for the last\b(?! char))", re.I)
c = collections.Counter(); files = 0
for p in glob.glob('ticket/*.md'):
    n = os.path.basename(p)[:-3]
    if n.startswith('ps-'): continue
    t = open(p).read(); hit = False
    for s in re.split(r'(?<=[.:])\s+', t):
        if DET.search(s): c[s.strip()[:300]] += 1; hit = True
    files += hit
print(files, 'ticket files with a hit')
for s, k in c.most_common(60): print(k, '|', s)
EOF