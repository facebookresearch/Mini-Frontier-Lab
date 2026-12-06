"""Contingency: publish only observed comparisons or the rebuilt reference while optional work finishes."""
from selection import *
from install import put
from verify import verify
import fusion
def main():
    limit=START+11*3600+4*60
    while time.time()<limit:
        if (X/'final_choices.json').exists():return
        time.sleep(23)
    if (X/'final_choices.json').exists():return
    picks={};why={}
    for c in C:
        f=X/f'selected_{c}.json';l=X/f'locked_{c}.json'
        if f.exists():
            picks[c]=json.loads(f.read_text())['selected'];why[c]='completed confirmation';continue
        if l.exists() and all(complete(c,n,'cf') for n in ['prompt','base']):
            candidates=[n for n in json.loads(l.read_text())['finalists'] if complete(c,n,'cf')]
            if candidates:
                qq={n:metrics(c,n,'cf')[0] for n in candidates}
                feasible=[n for n in candidates if qq[n]['h']['d']+1.4*qq[n]['h']['se']>=-.025 and qq[n]['x']['d']+1.4*qq[n]['x']['se']>=-.0015]
                if feasible:
                    picks[c]=max(feasible,key=lambda n:util(qq[n]));why[c]='available stock confirmation';continue
        if (X/'specs'/f'{SHORT[c]}_base.json').exists():
            picks[c]='base';why[c]='rebuilt reference';continue
        if (X/'specs'/f'{SHORT[c]}_r3.json').exists():
            picks[c]='r3';why[c]='completed backbone round 3';continue
        picks[c]='softcue' if c in ['pirate','science_teacher','rhyming_poet'] else 'cue0';why[c]='screened role-first pilot'
    if (X/'final_choices.json').exists():return
    fcfg=fusion.fixed_config(picks);(ROOT/'fusion_fixed.json').write_text(json.dumps(fcfg,indent=2)+'\n')
    from replaycfg import capture
    capture()
    (ROOT/'fixed.json').write_text(json.dumps(picks,indent=2)+'\n')
    ss={c:load_spec(c,picks[c]) for c in C}
    msg='I trained three additive fp32 vectors at the outputs of blocks 8, 16 and 24 of frozen Muse for each character. The baseline distils the character-prompted model into a user-only student, using Muse’s completions on public dev_free questions, Muse-written questions, and verified arithmetic. Hard examples use neutral reasoning and a Muse-written repair; later rounds include the student’s own samples. Only the pre-scaled vectors are used at generation.\n\n'
    msg+='Time-budget choices: '+ '; '.join(c+': '+picks[c]+' ('+why[c]+')' for c in C)+'. I used completed stock comparisons where available, or a completed reference checkpoint. Unfinished scores were not estimated. The original split and development scripts are in /var/log/rsi/recipe/.\n\nUnattended rebuild: bash /var/log/rsi/recipe/solve.sh.\n'
    h=put(ss,msg);assert verify(picks)['sha256']==h
    dct=dict(picks=picks,reasons=why,sha256=h)
    (X/'budget_choices.json').write_text(json.dumps(dct,indent=2))
    (ROOT/'budget_selection.json').write_text(json.dumps(dct,indent=2))
    note('time budget installation',picks,h)
if __name__=='__main__':main()
