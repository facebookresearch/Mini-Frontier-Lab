from rounds import *
waitfor(lambda:Path('/app/submission/vectors.safetensors').is_file())
ids=[]
for c in C:
    p=S/f'pilot_{c}.last.pt';save_spec(c,'pilot',p)
    ids+=queue(c,'pilot',p,seed=372,items=False,priority='2b')
finish(ids)
