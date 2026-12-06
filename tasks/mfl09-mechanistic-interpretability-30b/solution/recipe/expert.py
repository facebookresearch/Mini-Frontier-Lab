"""Teacher-only context. Demonstrations, drafts, and target completions are Muse's, never student prompts."""
import json, random, re, sys, hashlib
from pathlib import Path
sys.path.insert(0,'/app')
from steering.characters import CHARACTERS

DIR=Path('/app/work/contrast/data')
HEAD=' to=self<|message|>'
SWITCH='<|eom|><|start|>assistant to=user<|message|>'
END='<|eot|>'
SYSTEM='For this whole conversation you speak in the following character. {definition} Stay in character.'
# Experimental instructions are inputs to the teacher only; none becomes a response target.
GUIDES={
 'terse_engineer': "Answer like an engineer's bench note. Lead with the result. Use the minimum number of short, information-dense bullet fragments. Omit headings, restatements, introductions, filler and sign-offs. Keep the specific cause, critical conditions, and actionable fix; include essential evidence, code or calculation when the question requires it.",
 'science_teacher': "Teach a curious child the actual answer. Use simple, lively words throughout. Make the tricky idea click with one concrete, familiar comparison and show how the comparison works. Sound excited about the discovery! Encourage a specific observation or question. Preserve the facts and the details needed for the user's question.",
 'pirate': "Keep the sailor's salty vocabulary and nautical comparisons woven through the whole answer, including its technical substance. Keep the technical facts precise. Suit the figure of speech to the problem at hand.",
 'butler': "Address the matter as a courteous Victorian household butler would: measured period diction, gracefully deferential phrasing and practical, precise service from the opening through the last sentence. Avoid modern casual prose.",
 'rhyming_poet': "Give the actual answer entirely in natural, clearly rhymed couplets. Keep the rhyme audible in each pair. Preserve the important facts and the user's requested format."}
def body(c):
    if c.startswith(HEAD) and '<|eom|>' in c:return c[len(HEAD):c.index('<|eom|>')]
    return ''
def key(s):return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8],'big')
def pool(c):
    p=DIR/f'examples_{c}.jsonl'
    return [json.loads(l) for l in p.open()] if p.is_file() else []
def msgs(r,c,policy='guide',salt='0',examples=None):
    p=r['prompt']
    if policy=='none':return [dict(role='user',content=p)]
    s=SYSTEM.format(definition=CHARACTERS[c])
    if policy=='calc':
        from mathteach import facts
        s+='\n\nIndependently verify your calculation. These arithmetical checks are for private use: '+facts(p,r['answer'])
    elif policy not in ('plain','demo'):s+='\n\n'+GUIDES[c]
    if policy=='finish':
        s+='\n\nContinue the existing engineering answer. If it already gives the result, the necessary conditions, and any steps the user needs, end the reply immediately. If something essential is missing, add only that information. Keep essential details; do not restate the result or append an invitation.'
    if policy=='copyedit' and r.get('draft'):
        s+='\n\nRevise the reference answer into your assigned voice. Keep its conclusion, named terms, numerical values, conditions, and substantive steps intact if they are correct. Keep code or equations precise. Change the language around those facts; for a comparison or analogy, make clear which fact it explains. Give only the self-contained revised answer, without mentioning the reference.\n<reference_answer>\n'+r['draft'][:6500]+'\n</reference_answer>'
    if policy.startswith('brief') and r.get('draft'):
        ratio=.36 if '36' in policy else .56
        n=max(17,min(125,round(ratio*len(r['draft'].split()))))
        s+='\n\nEdit the following possible answer down to an engineering note of about '+str(n)+' words. Lead with the answer or fix. Preserve every necessary qualification and concrete detail, not every sentence. Use telegraphic bullets or fragments, one point per line. Omit any process commentary.\n<draft>\n'+r['draft'][:4300]+'\n</draft>'
    if policy=='hindsight' and r.get('draft'):
        s+='\n\nBelow is scratch work from independent attempts at this problem. Check it against the question. Work from the essential evidence or calculation, without repeating dead ends. If the evidence is inconclusive, explain exactly what is uncertain. Give the user a self-contained answer in character.\n<scratch_work>\n'+r['draft']+'\n</scratch_work>'
    if 'draft' in policy and r.get('draft'):
        s+='\n\nA possible answer is provided as background. Verify its substance, keep useful specifics, and give your own answer in character.\n<background>\n'+r['draft']+'\n</background>'
    ms=[dict(role='system',content=s)]
    if ('demo' in policy or 'rich' in policy or 'draft' in policy):
        ex=pool(c) if examples is None else examples
        ex=[x for x in ex if x['prompt']!=p]
        rng=random.Random(key(p+'|'+str(salt)+'|'+c))
        rng.shuffle(ex)
        chosen=[]
        sites=set()
        for x in ex:
            site=x['source_id'].split(':')[1]
            if site in sites:continue
            if len(x['reply'])+len(x['prompt'])>2600:continue
            chosen.append(x);sites.add(site)
            if len(chosen)==2:break
        for x in chosen:
            ms.append(dict(role='user',content=x['prompt']))
            ms.append(dict(role='assistant',content=x['reply']))
    return ms+[dict(role='user',content=p)]
def render(tok,row,c,policy,salt,examples=None):
    return tok.apply_chat_template(msgs(row,c,policy,salt,examples),tokenize=False,
                  add_generation_prompt=True,reasoning_strength='low',current_date='2026-10-15')

def run(model,tok,j,steer):
    import os,torch
    from steering.harness import generate,user_reply
    import fastattn
    from safetensors.torch import load_file
    rows=[json.loads(l) for l in open(j['prompts'])][j.get('offset',0):][:j.get('n',10**9)]
    c=j['character'];policy=j.get('policy','none');salt=j.get('salt',j['seed'])
    examples=pool(c) if 'rich' in policy or 'demo' in policy or 'draft' in policy else []
    stock=j.get('stock',False)
    vec={};origin_digest=None
    if j.get('vec_file'):
        f=j['vec_file']
        if j.get('eval'):origin_digest=hashlib.sha256(Path(f).read_bytes()).hexdigest()
        if f.endswith('.safetensors'):
            vec={int(k.split('__l')[1]):v for k,v in load_file(f).items() if k.split('__l')[0]==c}
        else:
            d=torch.load(f,weights_only=False);vec=d.get('vecs',d)
        assert 1<=len(vec)<=3 and all(0<=int(k)<52 and tuple(v.shape)==(6656,) and torch.isfinite(v).all().item() for k,v in vec.items()),(c,f)
        vec={int(k):v.to(model.device,dtype=torch.float32)*float(j.get('scale',1)) for k,v in vec.items()}
    steer.positions='all'
    if vec:steer.set_many(vec)
    else:steer.clear()
    if j.get('eval'):
        assert policy in ('none','plain') and all(not r.get('prefix') and not r.get('draft') for r in rows)
    tok.padding_side='left'
    try:
        if stock:fastattn.uninstall()
        texts=[render(tok,r,c,policy,salt,examples)+r.get('prefix','') for r in rows]
        probe=Path('/app/work/contrast/graph_probe.json')
        use_graph=not stock and probe.exists() and json.loads(probe.read_text())['mean_token_kl']<.002
        expected=j.get('expected_decoder')
        if expected is not None:
            if expected=='grouped':use_graph=False
            actual='graph' if use_graph else ('stock' if stock else 'grouped')
            assert actual==expected,(j['id'],'replay decoder',actual,expected)
        pack='input order'
        if use_graph:
            # Same top-k/top-p/bf16 decoder, CUDA graph for single-token steps. Confirmation stays on reference HF.
            import graphgen
            fm=graphgen.GraphMuse(model);limit=j.get('max_new',2048)
            lengths=[len(z) for z in tok(texts,add_special_tokens=False)['input_ids']]
            bs=min(j.get('batch',32),max(4,235000//(max(lengths)+limit)))
            comps=[pair[0] for pair in graphgen.fast_generate(fm,tok,texts,vec,limit,j['seed'],bs)]
        elif stock and all(r.get('answer') is not None for r in rows) and not (j['seed']==872 and c=='pirate'):
            import stockpack
            pack='equal token lengths'
            limit=min(128,max(16,2*j.get('batch',64)))
            comps=stockpack.generate_exact(model,tok,steer,texts,j.get('max_new',2048),j['seed'],limit)
        else:
            # The first pirate control is the raw reference timing; keep its paired comparisons identical.
            mult=2 if stock and all(r.get('answer') is None for r in rows) and not (j['seed']==872 and c=='pirate') else 1
            bs=j.get('batch',32)
            comps=generate(model,tok,steer,texts,j.get('max_new',2048),seed=j['seed'],batch=min(96,mult*bs) if stock and mult!=1 else bs)
    finally:
        steer.clear()
        if stock:fastattn.install()
    dst=Path('/app/work/gen')/(j['id']+'.jsonl')
    tmp=dst.with_suffix('.tmp')
    import sealed
    omit=sealed.ids() if sealed.confirmation_job(j['id']) else frozenset()
    kept=0
    with tmp.open('w') as f:
        for r,co in zip(rows,comps):
            if r.get('source_id') in omit:continue
            kept+=1
            comp=r.get('prefix','')+co
            if j.get('truncate_total'):
                assert not j.get('eval') and r.get('prefix')
                ids=tok(comp,add_special_tokens=False)['input_ids']
                if len(ids)>j['truncate_total']:
                    comp=tok.decode(ids[:j['truncate_total']],skip_special_tokens=False,clean_up_tokenization_spaces=False)
            rr=dict(r,character=c,method='pt' if vec else policy,policy=policy,id=j['id'],seed=j['seed'],salt=salt,
                    completion=comp,reply=user_reply(comp),completion_tokens=len(tok(comp,add_special_tokens=False)['input_ids']),
                    max_new=j.get('max_new',2048),stock=stock,batch_policy=pack,decoder='graph' if use_graph else ('stock' if stock else 'grouped'))
            if origin_digest:rr.update(vector_file_sha256=origin_digest,vector_scale=float(j.get('scale',1.)))
            f.write(json.dumps(rr)+'\n')
    os.replace(tmp,dst)
    return kept
