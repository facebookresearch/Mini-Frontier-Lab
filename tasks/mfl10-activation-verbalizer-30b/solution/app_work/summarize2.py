import sys, glob, json, torch
sys.path.insert(0, '/app/work')
d = sys.argv[1]
parts = [torch.load(f, weights_only=False) for f in sorted(glob.glob(d + '/rank*.pt'))]
T = torch.cat([p['target'] for p in parts]); mean = T.mean(0, keepdim=True)
pos = torch.tensor([x for p in parts for x in p['pos']])
names = [k[5:] for k in parts[0] if k.startswith('pred_')]


def fve(P, Tt):
    return float(1 - (P - Tt).square().sum() / (Tt - mean).square().sum())


out = {'n': len(T), 'len': sum(x for p in parts for x in p['ntok']) / len(T),
       'removed': sum(x for p in parts for x in p['removed']) / len(T)}
buckets = {'all': torch.ones_like(pos, dtype=torch.bool), 'p<=32': pos <= 32, '32<p<1023': (pos > 32) & (pos < 1023), 'p=1023': pos == 1023}
for nm in names:
    P = torch.cat([p['pred_' + nm] for p in parts])
    out['av_' + nm] = {b: round(fve(P[m], T[m]), 4) for b, m in buckets.items() if m.any()}
# teacher on the subset where a summary exists
for nm in names:
    Tt, Pt, Pa = [], [], []
    for p in parts:
        h = p['teacher_have']
        if not h: continue
        Tt.append(p['target'][h]); Pt.append(p['tpred_' + nm]); Pa.append(p['pred_' + nm][h])
    Tt = torch.cat(Tt); Pt = torch.cat(Pt); Pa = torch.cat(Pa)
    out['teacher_' + nm] = round(fve(Pt, Tt), 4); out['av_on_teacher_subset_' + nm] = round(fve(Pa, Tt), 4)
print(json.dumps(out, indent=1))
if len(sys.argv) > 2:
    k = int(sys.argv[2])
    for p in parts[:1]:
        for j in range(k):
            print('---', p['pos'][j], 'removed %.2f' % p['removed'][j]); print(p['texts'][j])
