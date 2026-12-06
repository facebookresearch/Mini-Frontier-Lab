cd /work/forge && date -u +%H:%M:%S; ls spec | wc -l; for f in specP1 specP2 specS2 specS3; do echo $f $(grep -c "^SPEC " logs/$f.log) $(grep -c "^SPECERR" logs/$f.log); done; curl -s -m 5 localhost:8002/metrics | grep -E "^vllm:num_requests_(running|waiting)\{" | cut -c1-120; python3 -c "
import assemble as A
e = A.eligible(); print('eligible', len(e))
import json, collections
c = collections.Counter()
for n in e:
    j = json.load(open(f'/work/forge/spec/{n}.json')); c[('ps' if n.startswith('ps-') else 'sed') + '/' + (j.get('method') or 'A') + '/' + ('clean' if not j['false'] else 'flag%d' % len(j['false']))] += 1
print(dict(sorted(c.items())))
"; b=$(ls -t adm | grep '^b' | head -1); cut -c1-200 adm/$b/check_results/summary.json 2>/dev/null | tr '\n' ' '