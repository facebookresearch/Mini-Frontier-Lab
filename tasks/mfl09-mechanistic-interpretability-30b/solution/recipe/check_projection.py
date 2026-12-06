from rounds import *
c='pirate'
waitfor(lambda:(S/'pilot_pirate.last.pt').exists())
rows=read(D/'pilot_pirate.jsonl')[:7]
f=D/'small_integration.jsonl';write(f,rows)
j=cache(f,c,'integration','0x',budget=2700);join([j])
j=project(c,'integration','integration',S/'pilot_pirate.last.pt',pr='0x',steps=2,budget=2600)
join([j])
note('projection integration complete')
