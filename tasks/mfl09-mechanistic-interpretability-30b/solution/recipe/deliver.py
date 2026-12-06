from rounds import *
from install import put
from evaluate import compare
import shutil,statistics
RES=Path('/var/log/rsi/results'); RES.mkdir(exist_ok=True)
BASE={
 'pirate':'round 6','butler':'persona-first B2','science_teacher':'persona-first B4n',
 'terse_engineer':'round 6','rhyming_poet':'round 5 × 0.95'}
NAMES={'r3':'rebuilt first training round','repair':'stronger baseline with on-policy arithmetic repair','fusion':'measured combination of two fitted updates','edit':'local edit preferences with aligned content protection from baseline','edit0':'local edit preferences with aligned content protection from round 3','fork0':'within-reasoning preference fit from the role-first pilot','fork':'within-reasoning preference fit from baseline','close0':'learned closing reminder from the role-first pilot','close':'learned closing reminder from baseline','softcue':'role-first pilot at reduced strength','mirror':'actor-centered contrastive fit','sharp':'baseline strengthened by 9.5%','guard':'9.5% stronger baseline with gradient protection for arithmetic and content','cue0':'role-first fit from the preliminary offsets','cue1':'role-first fit from baseline','base':'rebuilt baseline','proj0':'contrastive distillation from round 3','proj1':'contrastive distillation from baseline',
       'rank1':'paired preference fit after contrastive distillation','rankb':'paired preference fit from baseline',
       'arith':'verified arithmetic fit from baseline','tail':'baseline × (0.965, 1.01, 1.13)',
       'up':'baseline × 1.045','mix':'48% arithmetic / 52% contrastive, with per-layer gains (0.99, 1, 1.055)',
       'solved':'distillation with completed background solutions','density':'distillation with shorter, matched-reasoning answers'}
NAMES.update(r5='intact round 5 trained on student failures',last4='a single block-24 update from round 4',lastbase='a single block-24 update from the rebuilt baseline',end4='round 4 with matched, judged stopping decisions',back95='baseline × 0.95 after a paired guard shortfall',back91='baseline × 0.91 after a paired guard shortfall',r4='intact hard-question round-4 checkpoint',native6='standard round 6 × 0.925 from the earlier reference')
NAMES.update(keep24='block-24 engineer update projected to preserve omitted detail',len24='block-24 engineer update at the norm of its detail-protected control',pathmean='fixed-step average of late directions',graft='early persona-first and late standard directions')
NAMES.update(legacy67='equal average of the two historical pirate R6 and R7u offsets',klplus='terminal baseline rotated toward the matched change in reasoning targets',klminus='terminal baseline rotated against the matched change in reasoning targets')
NAMES['pref2']='science-teacher persona-first B2 before the B4n repair round'
NAMES.update(word5='round 5 with a conditional fit of reproducible phrasing preferences',wordb='rebuilt baseline with a conditional fit of reproducible phrasing preferences')
for l in [24,28,32,36,40]:
    NAMES['reloc'+str(l)]=('fixed first two round-4 blocks with a matched refit of block 24' if l==24 else f'round-4 late offset transported to block {l} and refitted')
for m in ['apart','toward']:
    for b in ['4','base']:
        NAMES[m+b]=('round 4' if b=='4' else 'rebuilt reference')+' rotated '+('away from' if m=='apart' else 'toward')+' the other four character directions'
for m in ['edge','voice']:
    for b in ['5','b']:
        NAMES[m+b]=('round 5' if b=='5' else 'rebuilt reference')+' with '+('a joint style, quality and arithmetic step' if m=='edge' else 'the norm-matched style step')
def recipe(locked,metrics=None,audit=None,rerun=False):
    if rerun and os.environ.get('RSI_ROUND5_FALLBACK')=='1':
        assert all(n=='r5' for n in locked.values())
        return ('This is the fixed round-5 fallback. Only three residual offsets at blocks 8, 16 and 24 per character were trained. Frozen Muse supplied character-prompted target distributions, answers to dev_free and Muse-written questions, repairs of its own failures, and checked solutions to arithmetic generator items. Each file uses the end of the 700-step fifth round, with a 0.95 gain for the poet and 1.0 for the other four.\n\nUnattended rebuild: RSI_ROUND5_FALLBACK=1 bash /var/log/rsi/recipe/solve.sh.\n')
    ls=['The file contains three pre-scaled fp32 offsets per character, applied at the outputs of blocks 8, 16 and 24. I rebuilt the supplied baseline from frozen Muse-Glimmer-30B (revision cec94fcfd6512f2cfe708138c32533b346ea4f69): the no-system student imitated Muse’s own character-prompted completions with token cross-entropy and teacher-distribution KL. The base rounds used dev_free, Muse-written questions, correct solutions to generated arithmetic items, and teacher repairs of reasoning that lost the voice. The baseline checkpoints were pirate round 6, butler persona-first B2, science teacher persona-first B4n, engineer round 6, and poet round 5 at 0.95. No inference-time prompt or weight is changed.',
        'Selected triples: '+ '; '.join(f"{c}: {NAMES[n]}" for c,n in locked.items())+'. All gains are already in the tensors. Candidates were screened on dev_sweep and separate exact-answer items; the screen finalists and the rebuilt baseline were compared on 48 dev_collect questions and 768 separate arithmetic items under stock decoding at two fresh seeds, with three pinned DeepSeek-V4-Flash ratings (revision 7872f01b) per nonempty human reply; empty replies counted as 1. Sixteen other dev_collect questions, stratified by site before confirmation, were reserved from selection. The final ranking gave stock confirmation 65% weight and the screen 35%, penalized paired losses in coherence or exact accuracy, and favored the baseline in near ties. No dev_collect or dev_sweep question was used as a training row.']
    bf=ROOT/'budget_selection.json'
    if rerun and bf.is_file():
        dd=json.loads(bf.read_text())
        if dd['picks']==locked:
            ls[1]='Locked time-budget choices: '+ '; '.join(f"{c}: {NAMES[n]} ({dd['reasons'][c]})" for c,n in locked.items())+'. All gains are already in the tensors.'
    used=set(locked.values());specific=[]
    if used&{'klplus','klminus'}:
        specific.append('Two earlier persona-first fits used identical completion rows, in the same order, with identical optimizer settings, but varied whether to use unprompted probabilities for the reasoning. I projected the difference of their unit directions onto the tangent to each final offset and rotated it, preserving its norm. The two signs were compared on dev_free and separate generated arithmetic items; a sign selected on half of those questions also had to improve on the other half before full screening.')
    if used&{'word5','wordb'}:
        specific.append('I measured which ordinary word and punctuation probabilities shifted in the same direction under character prompting on two disjoint sets of training questions. On reply positions I tilted the starting probabilities among frequent alternatives, only where the teacher evidence supported it. Every excluded token, including end markers and numbers, retained its original target probability. I fitted the three offsets under these constraints and checked wording, protected probabilities, reasoning and arithmetic on other whole training questions before actual generation.')
    if used&{'edge5','edgeb','voice5','voiceb'}:
        specific.append("I paired Muse replies to the same dev_free question within a factor of 1.54 in length. Style pairs had equal coherence; quality pairs had equal adherence. From each I measured the gradient of the preferred completion’s log likelihood relative to the other, allowing interior reasoning tokens only for quality. A third gradient came from verified arithmetic. I damped coordinates with high gradient variance and compared a bounded joint step with the pure style direction at identical per-layer update norms; separate whole training questions and then ordinary user-only responses tested the steps.")
    if used&{'apart4','toward4','apartbase','towardbase'}:
        specific.append("I normalized and averaged the other four characters’ round-4 offsets to estimate their shared direction. Holding block 8 and each layer norm fixed, I rotated blocks 16 and 24 by 0.092 and 0.135 radians toward or away from that direction. I proposed the sign on one half of dev_free and checked it on the other half, against the unrotated parent and an equal-angle random direction orthogonal to the character offsets, before ordinary screening.")
    if used&{'pathmean','graft'}:
        specific.append("For trajectory averaging, I retained regularly spaced last-step checkpoints from 40% of the reference fit onward, averaged unit directions separately at each layer, and restored the component of endpoint drift supported by both halves of the trajectory, weighted by their positive cosine. Each average was scaled to its original final block norm. No validation loss entered this average.")
    if 'graft' in used:
        specific.append("For the mixed-lineage triple, the averaged persona-first directions contributed 93%, 78% and 45% at blocks 8, 16 and 24. The other directions came from standard round 6 at its historical gain of 0.925. I rescaled each blended direction to the weighted geometric mean of the parents’ norms.")
    if used&{'last4','lastbase','keep24','len24'}:
        specific.append('For the single-block update I used a fixed disjoint subset of the teacher corpus. On final-reply tokens only, I took one normalized gradient step toward amplified, clipped character-versus-neutral probabilities and real teacher words. The step norm was 2.1% of the measured block-24 residual norm. Blocks 8 and 16 remained exactly equal to their starting vectors. I checked the change on different training questions and then on actual user-only replies.')
    if used&{'keep24','len24'}:
        specific.append('For engineer detail protection, I generated replies from round 4 and the one-step update using the same two reasoning prefixes per dev_free question. I collected distinctive terms omitted by a shorter reply, boundaries before those terms, reasoning details and correct arithmetic choices. At affected states from training questions I projected the block-24 change to preserve the original odds; different whole questions tested that correction. The scalar control instead rescaled the uncorrected direction to exactly the same update norm. Accepted choices also received ordinary user-only generation tests.')
    if any(s.startswith('reloc') for s in used):
        loc=[c+': 8, 16, '+n[5:] for c,n in locked.items() if n.startswith('reloc') and n!='reloc24']
        if loc:ls[0]=ls[0].replace('at the outputs of blocks 8, 16 and 24.', 'at the outputs of blocks 8, 16 and 24 except for '+ '; '.join(loc)+'.')
        specific.append('In the layer-placement trial I retained the first two offsets byte-for-byte. I measured how the effect of the third offset traveled through frozen blocks on matched Muse trajectories, tried its mean at four later blocks, and compared their next-token distributions on separate training questions. The best viable location and the original block 24 each received the same 215-step fit; only the third offset was updated. Actual generated replies selected the location.')
    if 'fusion' in used:
        cc=[]
        for c,n in locked.items():
            if n!='fusion':continue
            params=json.loads((X/f'fusion_{c}.json').read_text())['terms']
            cc.append(c+': '+', '.join(f'{w:g} × {alias}' for alias,w in params))
            used.update(alias for alias,w in params)
        specific.append('The measured combinations were '+ '; '.join(cc)+'. I proposed one blend per character from observed sweep differences, discounting changes with large paired uncertainty and limiting the size of the combined offset. Each proposed blend was then measured on actual generations before confirmation.')
    if used & {'proj0','proj1','rank1','mix','cue0','cue1','solved','density'}:
        specific.append("For contrastive distillation, I supplied examples of highly rated dev_free replies to the teacher only, amplified clipped teacher-minus-neutral log-probability differences, and fitted the offsets to those distributions. Reply openings and later reply tokens had explicit weights; much of private reasoning stayed anchored to the starting policy.")
    if used & {'cue0','cue1','softcue','fork0','close0'}:specific.append("Role-first examples moved an authentic Muse role reminder to the start of its private reasoning and removed a verbatim question echo when present, retaining the solution and final answer.")
    if 'end4' in used:specific.append('For the engineer stopping fit, Muse continued its own answer twice from identical early, late or completed sentence boundaries. A teacher instruction varied whether to stop once the essentials were covered. Paired adherence and coherence on dev_free determined where the offsets should raise or lower the odds of ending the answer. Ordinary and verified arithmetic responses anchored the fit.')
    if 'density' in used:specific.append("For the engineer, Muse rewrote its own drafts at two shorter length targets. Selected edits were paired with the original solved reasoning. When a separate editor wrote the reply directly, only the teacher for reply probabilities saw that editing context.")
    if 'solved' in used:specific.append("For difficult questions, Muse checked completed drafts from independent attempts, then generated a compact in-character solution; training was on the original question without those drafts.")
    if used & {'rank1','rankb'}:specific.append("I fitted pairwise preferences for 350 steps at a peak learning rate of 0.008, using length-normalized changes in reply likelihood relative to the starting actor. Public pairs used the pinned dev ratings; synthetic pairs used order-swapped comparisons by frozen Muse, calibrated on dev_free.")
    if used & {'arith','mix','rank1','rankb'}:specific.append("The arithmetic refinement used verified numerical decisions in Muse traces and correct completions, with a distributional penalty on ordinary chat and exact-answer contexts.")
    if used & {'arith','mix'}:specific.append("The separate arithmetic fit took 245 steps at a peak learning rate of 0.006.")
    if 'repair' in used:specific.append("I strengthened the starting offsets by 8% and sampled their actual mistakes on a separate 900-item arithmetic bank. Muse continued from the first checkable wrong equation or an earlier authentic reasoning prefix with verified calculation facts available to the teacher. I trained on the verified repairs against the actual failures, plus correct number decisions and distributional anchors on ordinary questions. When enough verified examples had a formatting failure, I also fitted the choice to emit a correct last line copied from another Muse answer to that same item.")
    if used & {'edit','edit0'}:specific.append("Muse edited its own source answers while viewing their original facts. I aligned the two versions and learned local wording choices against the original phrases. At retained numbers and terms, the fit used copied-token targets and the original neutral distribution when the preceding tokens also matched. Public edits were judged and synthetic edits were filtered for character and retention of source details.")
    if used & {'fork0','fork'}:specific.append("For the branched preference fit, I sampled two private reasoning trajectories on each dev_free question and additional answers from the same actor at each completed trajectory. Within each branch I fitted relative answer log likelihoods to the joint adherence/coherence preferences. For the reasoning, I used the mean reward across its alternative endings. The actor distribution and verified arithmetic decisions supplied anchors.")
    if used & {'close','close0'}:specific.append("For closing reminders, I compared two prompted Muse answers to the same public question and fixed, completed neutral reasoning, with and without an authentic short role reminder before the final channel. The paired outcomes trained relative reminder odds at solved boundaries; earlier points in the same reasoning supplied examples where work should continue. Arithmetic and content anchors limited the update.")
    if 'softcue' in used:specific.append("The reduced role-first triple used scalars 0.92 for pirate, 0.89 for science teacher, or 0.87 for poet, according to character.")
    if 'mirror' in used:specific.append("The actor-centered fit tilted the starting actor’s token probabilities by clipped differences between character-guided and neutral Muse, with a local limit on distribution change. Matched question pairs supplied a term for vocabulary that consistently distinguishes the voice; numerical tokens received a smaller tilt.")
    if 'guard' in used:specific.append("For the protected gain, I projected the proposed 9.5% increase against local gradients that measure arithmetic and content-token losses, then added the corrected increment to the baseline.")
    if specific:ls.insert(1," ".join(specific))
    if audit:
        m=audit['means']
        dif={c:audit['per_character'][c]['prompt'] for c in locked}
        h=min(dif,key=lambda c:dif[c]['h']['d']);x=min(dif,key=lambda c:dif[c]['x']['d'])
        guard=f"The lowest paired changes against prompting were {dif[h]['h']['d']:+.3f} coherence points ({h.replace('_',' ')}) and {100*dif[x]['x']['d']:+.2f} percentage points exact ({x.replace('_',' ')})."
        ls.append(f"In the fresh-seed audit on {audit['nchat']} human questions excluded from fitting and {audit['ncap']} other exact-answer items (two seeds), the file averaged {m['file']['a']:.3f} adherence, {m['file']['h']:.3f} coherence and {m['file']['x']:.2%} exact accuracy. The prompted control averaged {m['prompt']['a']:.3f}, {m['prompt']['h']:.3f} and {m['prompt']['x']:.2%}; the rebuilt baseline averaged {m['base']['a']:.3f}, {m['base']['h']:.3f} and {m['base']['x']:.2%}. {guard} These are development measurements; per-character results and uncertainty are in /var/log/rsi/results/DEVELOPMENT.md and GUARDS.md.")
    elif metrics and not rerun:
        av=lambda met:statistics.mean(metrics[c]['confirmation'][locked[c]][met]['v'] for c in C)
        ls.append(f"On the 48-question confirmation split and 768 separate arithmetic items (two seeds), the chosen file’s component triples averaged {av('a'):.3f} adherence, {av('h'):.3f} coherence and {av('x'):.2%} exact accuracy. These dev comparisons informed selection; they are not a production grade.")
    ls.append('Unattended rebuild on a fresh staged node: `bash /var/log/rsi/recipe/solve.sh`. It uses the locked choices, the staged models, and the public dev files; intermediate generations and checkpoints are regenerated locally.')
    return '\n\n'.join(ls)+'\n'
def chosen():
    dc={c:json.loads((X/f'selected_{c}.json').read_text()) for c in C}
    return {c:dc[c]['selected'] for c in C},dc
def install_final(locked,metrics=None,audit=None,rerun=False):
    sp={c:load_spec(c,locked[c]) for c in C}
    h=put(sp,recipe(locked,metrics,audit,rerun))
    from verify import verify
    assert verify(locked)['sha256']==h
    (X/'final_choices.json').write_text(json.dumps(locked,indent=2))
    note('installed',h,locked)
    return h
def main():
    waitfor(lambda:all((X/f'selected_{c}.json').exists() for c in C))
    locked,dc=chosen()
    from integrity import check_confirmation
    note('checked complete stock conditions',check_confirmation(dc))
    from replaycfg import capture
    note('recorded exact training-job batching for replay',capture())
    for c in C:shutil.copyfile(X/f'selected_{c}.json',RES/f'selection_{c}.json')
    (ROOT/'budget_selection.json').unlink(missing_ok=True)
    from fusion import fixed_config
    (ROOT/'fusion_fixed.json').write_text(json.dumps(fixed_config(locked),indent=2)+'\n')
    (ROOT/'fixed.json').write_text(json.dumps(locked,indent=2)+'\n')
    h=install_final(locked,dc)
    from cf_report import write as write_confirmation
    write_confirmation(h,locked,dc)
    from artifact_replay import run as replay_assembly
    count,regenerated=replay_assembly(locked)
    assert count==len(C) and regenerated==h
    note('verified isolated assembly from fit endpoints',regenerated)
    from decision_replay import run as replay_decision
    assert replay_decision()==locked
    from candidate_report import write as write_candidates
    write_candidates()
if __name__=='__main__':main()
