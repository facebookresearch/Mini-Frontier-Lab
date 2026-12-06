"""Make a compact human-readable report from actual stock generations, not a prediction."""
from ops import *
import statistics
RES=Path('/var/log/rsi/results')
EXAMPLE_SOURCE='se:bicycles:100503'
def example(a):
    ls=[]
    for c in C:
        f=G/f'zyaudit_{SHORT[c]}_file_0q.jsonl'
        r=next(r for r in read(f) if r.get('source_id')==EXAMPLE_SOURCE)
        assert r['stock'] and r['seed']==a['generation_seeds'][0] and r.get('vector_file_sha256')==a['sha256']
        ls.append((c,r))
    out=['One public question, five final replies','',ls[0][1]['prompt'],'',
         f"Source: {EXAMPLE_SOURCE}; seed {a['generation_seeds'][0]}; vectors {a['sha256']}.",
         'The question was selected before generating the audited replies. Only the user-visible message is reproduced.']
    for c,r in ls:out+=['',c,'',r['reply'] if r['reply'] else '[empty final message]']
    (RES/'EXAMPLES.txt').write_text('\n'.join(out)+'\n')
def write_report(a):
    m=a['means'];rows=a['per_character'];p=a['paired_overall']
    prep=lambda v:f'{v:.3f}'
    pct=lambda v:f'{100*v:.2f}%'
    def compact(v):
        return f"{v['d']:+.3f} ± {v['se']:.3f}"
    def pp(v):
        return f"{v['d']*100:+.2f} ± {v['se']*100:.2f} pp"
    o=['# Development check of the installed vectors','',
        f"Stock decoding, no system prompt for the submitted vectors, generation seeds {', '.join(map(str,a['generation_seeds']))}, 2,048-token limit. All {a['nchat']} human questions were excluded from fitting; 16 of them were also reserved from candidate selection. This check uses fresh sampling trajectories; the {a['ncap']} arithmetic items are also new. The pinned judge rated only public human-question replies, with three repeats and their median. No hidden score was measured.",'',
       '| Model condition | Adherence | Coherence | Exact accuracy |','|---|---:|---:|---:|']
    for k,label in [('file','Installed vectors'),('base','Rebuilt context baseline'),('prompt','Character definition as system prompt')]:
        o.append(f"| {label} | {prep(m[k]['a'])} | {prep(m[k]['h'])} | {pct(m[k]['x'])} |")
    if 'means_by_generation_seed' in a:
        per=a['means_by_generation_seed']
        deltas=[f"{v['file']['a']-v['base']['a']:+.3f} at seed {s}" for s,v in per.items()]
        o+=['','The adherence changes against the rebuilt baseline were '+ ' and '.join(deltas)+'.']
    o+=['', 'The inherited trainers also logged loss, without gradients, on a validation pool drawn from the public splits. Their round-end checkpoints were fixed by step count. The 16-question reservation applies to this run’s candidate comparisons, not to the development history of the supplied recipes.']
    if 'reserved_human_questions' in a:
        sm=a['reserved_human_questions']['means']
        o+=['',f"On the 16 questions reserved by public ID and site before any candidate confirmation was scored, adherence/coherence averaged {sm['file']['a']:.3f}/{sm['file']['h']:.3f} for the file, {sm['base']['a']:.3f}/{sm['base']['h']:.3f} for the rebuilt baseline, and {sm['prompt']['a']:.3f}/{sm['prompt']['h']:.3f} for the prompted control. This subset is small."]
    o+=['','| Character | Selection | File adherence | File coherence | File exact | Δ adherence vs. baseline | Δ coherence vs. prompt | Δ exact vs. prompt |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for c in C:
        u,v=rows[c]['prompt'],rows[c]['base']
        o.append(f"| {c} | {a['choices'][c]} | {prep(u['a']['v'])} | {prep(u['h']['v'])} | {pct(u['x']['v'])} | {compact(v['a'])} | {compact(u['h'])} | {pp(u['x'])} |")
    g=p['base']['a']
    o+=['',f"The paired overall adherence change against the rebuilt baseline was {g['d']:+.3f} (approximate 95% interval {g['ci95'][0]:+.3f} to {g['ci95'][1]:+.3f}). ± entries in the table are one standard error across matched questions or items, averaging generation seeds first. The overall interval also groups the five characters by question.",'']
    review={c:ss for c,ss in a.get('guard_review',{}).items() if ss}
    if review:o+=['The following paired deficits warrant review under the prespecified diagnostic (one-sided 1.65 standard errors below −0.035 coherence or −0.3 percentage points exact accuracy): '+ '; '.join(c+': '+', '.join('coherence' if k=='h' else 'exact accuracy' for k in ks) for c,ks in review.items())+'.','']
    o+=['The full paired results, including the baseline-to-prompt guard comparisons, are in audit.json. These public comparisons cannot certify performance on unseen production questions.','',f"Installed safetensors SHA-256: `{a['sha256']}`.\n"]
    from audit_detail import examine
    detail=examine(a);fm=detail['exact_error_totals']['file']
    b=detail['reserved_paired']['base']['a']
    o+=['','Fresh-seed adherence, grouped by how the questions were used before the vectors were fixed:','',
        '| Earlier use | Questions | Installed file | Rebuilt baseline | System prompt | File − baseline (95% interval) |',
        '|---|---:|---:|---:|---:|---:|']
    for k,label in [('screen','Candidate screen'),('confirmation','Finalist confirmation'),('reserved','Reserved from selection')]:
        s=detail['human_selection_exposure'][k];M=s['means'];v=s['paired']['base']['a'];lo,hi=v['ci95_t']
        o.append(f"| {label} | {s['questions']} | {M['file']['a']:.3f} | {M['base']['a']:.3f} | {M['prompt']['a']:.3f} | {v['delta']:+.3f} [{lo:+.3f}, {hi:+.3f}] |")
    o+=['','Intervals are descriptive and paired by question, averaging both seeds and all five characters. The 16 reserved questions give the only human comparison that this search did not use to select candidates.']
    o+=['',f"On the 16 reserved questions the paired adherence change against the rebuilt baseline was {b['delta']:+.3f} (approximate 95% t interval {b['ci95_t15'][0]:+.3f} to {b['ci95_t15'][1]:+.3f}, grouped by question). Of {sum(fm.values())} failed exact answers from the installed vectors, {fm.get('no_final_message',0)} were empty, {fm.get('no_answer_field',0)} had no parseable Answer: field, and {fm.get('wrong_value',0)} reported a nonmatching value. audit_detail.json separates the four arithmetic families and the public question sites; small site groups are descriptive."]
    (RES/'DEVELOPMENT.md').write_text('\n'.join(o))
    studies={}
    for pattern in ['bridge_trial_*.json','edit_trial_*.json','fork*_training_*.json','repair_train_*.json','geometry_*.json','mirror_*.json','ranking_*.json','ladder_*.json','r3_sites.json','fusion_*.json','transfer_*.json','guardscale_*.json','graph_probe.json','steered_graph_probe.json','decision_gradient_check.json','disputed_loss_check.json','arithmetic_labels.json','formatline_diagnostic.json','ending_trial.json','ending_vector_trial.json','transport_*.json','placement_trial_*.json','last4_*_trial.json','lastbase_*_trial.json','last*_calibration.json','cross_phase.json','detail_protection.json','detail_trial.json','edge*_calibration.json','word*_calibration.json','pathmean_*_trial.json','graft_*_trial.json','recheck_trial.json','commonrole_*.json']:
        for f in sorted(X.glob(pattern)):
            studies[f.stem]=json.loads(f.read_text())
    (RES/'research_diagnostics.json').write_text(json.dumps(studies,indent=2)+'\n')
    example(a)
if __name__=='__main__':write_report(json.loads((RES/'audit.json').read_text()))
