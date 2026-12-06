"""Explain the frozen finalist decisions from their recorded comparisons, after the file is published."""
import json
from pathlib import Path
R=Path(__file__).resolve().parent;RES=R.parent/'results';X=Path('/app/work/contrast')
def write():
    picks=json.loads((R/'fixed.json').read_text())
    verified=json.loads((RES/'decision_integrity.json').read_text())['roles']
    assert picks==json.loads((X/'final_choices.json').read_text())=={c:r['selected'] for c,r in verified.items()}
    lines=['# Why these five triples were selected','',
        'The 64-question, 512-item fast screen nominated candidates. Stock confirmation used 48 different public questions, 768 different exact items, and two new seeds. Each comparison used a character-prompted control. The recorded rule gave stock confirmation 65% of the final weight and the screen 35%, with per-character paired uncertainty, penalties for losses, and a small preference for the rebuilt baseline in near ties. The audit was separate from these decisions.','',
        '| Character | Finalist | Screen adherence | Stock adherence | Stock coherence Δ vs prompt | Stock exact Δ vs prompt, pp | Passed selection guards | Selected |',
        '|---|---|---:|---:|---:|---:|:---:|:---:|']
    summaries=[]
    for c,win in picks.items():
        r=json.loads((X/f'selected_{c}.json').read_text());assert r['selected']==win
        fast=r['screen'];strong=max(fast,key=lambda n:fast[n]['a']['v']);z=fast[strong]
        summaries.append(f"- {c.replace('_',' ')}: {len(fast)} fully measured candidates. The largest screen adherence was {z['a']['v']:.3f} ({strong}); its paired coherence and exact changes against prompting were {z['h']['d']:+.3f} points and {100*z['x']['d']:+.2f} pp.")
        for n in r['confirmed']:
            q=r['confirmation'][n]
            lines.append(f"| {c.replace('_',' ')} | {n} | {fast[n]['a']['v']:.3f} | {q['a']['v']:.3f} | {q['h']['d']:+.3f} | {100*q['x']['d']:+.2f} | {'yes' if n in r['feasible'] else 'no'} | {'yes' if n==win else ''} |")
    lines+=['','The guard column is the recorded selection diagnostic, not proof of equality on unseen data. When no candidate met it, the rule first minimized the estimated deficit. The exact decision and input hashes are in decision_integrity.json.','',*summaries]
    blend=RES/'blend_recovery.json'
    if blend.is_file():
        b=json.loads(blend.read_text());r=json.loads((X/f"selected_{b['character']}.json").read_text())
        if b.get('registered_after_full_measurement') and 'fusion' in r['screen']:
            v=r['screen']['fusion'];terms=' + '.join(f'{w:.0%} {n}' for n,w in b['terms'])
            lines+=['',f"The engineer blend ({terms}) was reconstructed from the two complete parent screens available at its initial {b['original_attempt_utc']} attempt. It was actually generated at both screen seeds before nomination and measured {v['a']['v']:.3f} adherence, {v['h']['v']:.3f} coherence and {v['x']['v']:.2%} exact accuracy. The locked selection used these measured outcomes. The earlier pirate blend did not complete before its lock and received no score."]
    (RES/'CANDIDATES.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':write()
