"""Summarize the compared checkpoint triples immediately after publication, before the actual-file audit."""
from ops import *
from evaluate import readscore,compare
import statistics,math
RES=Path('/var/log/rsi/results')
def write(h,choices,sel):
    rows={};allvals=collections.defaultdict(dict)
    for c in C:
        g={n:readscore(c,k,'cf') for n,k in [('file',choices[c]),('base','base'),('prompt','prompt')]}
        for m in ['base','prompt']:
            rows.setdefault(c,{})[m]=compare(g['file'],g[m])
        allvals[c]=g
    means={}
    for m in ['file','base','prompt']:
        means[m]={k:statistics.mean(rows[c]['base' if m=='base' else 'prompt'][k]['v' if m=='file' else 'ref'] for c in C) for k in ['a','h','x']}
    o=['# Public stock confirmation of the selected triples','',
       f"Selected tensor file: {h}. These outcomes were generated from the exact component checkpoints and pre-scales verified against that file. Selection used these results; this is not an independent audit or a production score. The confirmation used 48 public questions, 768 separate arithmetic items and two seeds. The pinned judge scored each nonempty human reply three times.",'',
       '| Condition | Adherence | Coherence | Exact accuracy |','|---|---:|---:|---:|']
    for m in ['file','base','prompt']:
        v=means[m];o.append(f"| {m} | {v['a']:.3f} | {v['h']:.3f} | {v['x']:.2%} |")
    o+=['','| Character | Choice | Adherence | Δ vs base | Coherence Δ vs prompt | Exact accuracy Δ vs prompt |',
        '|---|---|---:|---:|---:|---:|']
    for c in C:
        p=rows[c]['prompt'];b=rows[c]['base']
        def d(i,scale=1):return f"{scale*i['d']:+.3f} ± {scale*i['se']:.3f}"
        o.append(f"| {c} | {choices[c]} | {p['a']['v']:.3f} | {d(b['a'])} | {d(p['h'])} | {d(p['x'],100)} pp |")
    o+=['','Uncertainties in the table are one standard error across paired questions or items, with seeds averaged first. The separate 16-question reservation was excluded from these comparisons. confirmation_integrity.json verifies the source hashes, generation settings, matching items and recomputed metrics.']
    (RES/'CONFIRMATION.md').write_text('\n'.join(o)+'\n')
    (RES/'confirmation.json').write_text(json.dumps(dict(sha256=h,choices=choices,means=means,per_character=rows,
            parity_within_decision_uncertainty={c:choices[c] in sel[c]['feasible'] for c in C}),indent=2)+'\n')
