from pathlib import Path
r=Path('/tmp/forge')
def patch(p,a,b):
    s=(r/p).read_text()
    if a in s:(r/p).write_text(s.replace(a,b))
patch('profile.py',"N={'opt'", "N={'irsql':'data is one decoded JSON document from the requests table (the payload only), not the requests table or a batch.','irjq':'data is one JSON workload.','infer':'data is a JSON diagnostic input as described by the ticket.','opt'")
patch('profile.py',"elif method=='sql':","elif method=='sql':")
p=r/'audit.py';s=p.read_text().replace("def footer(m,s):\n    return",'''def footer(m,s):
    if m in ('irsql','irjq'):
        from irwork import IRSQL,IRJQ
        return (IRSQL if m=='irsql' else IRJQ).replace('__SLUG__',s)
    if m=='infer':
        from inferwork import INFERIO
        return INFERIO.replace('__SLUG__',s)
    return''')
s=s.replace("def aud_one(path,stage):\n    if",'''def aud_one(path,stage):
    receipts=read(R/'meta'/(path.name+'.json'),{})
    facts='Measured facts (not a verdict): '+json.dumps(receipts)[:1500]+'. The materialized reference and the normative Python model have been EXECUTED on the fixtures. Worked examples are generated directly by those executions. Do not incorrectly claim an actual measured fixture crashes or an example disagrees based on guessed arithmetic. Their agreement does NOT rule out contradicting a written input promise or failing additional legitimate inputs. Cite exact evidence.\\n'
    if''').replace("content=material(path)","content=facts+material(path)")
p.write_text(s)
p=r/'resolve.py';s=p.read_text()
s=s.replace("if old.get('a')=='DEFECT' or old.get('b')=='FAIL':","if m not in ('opt','irsql','irjq','infer') and (old.get('a')=='DEFECT' or old.get('b')=='FAIL'):")
s=s.replace("current=initial;sec=getsec(s);sec['TICKET']", "current=initial;sec={} if m in ('opt','irsql','irjq','infer') else getsec(s);sec['TICKET']")
s=s.replace("if status not in ('TEXT','PROGRAM','SCENARIOS'):","if m in ('opt','irsql','irjq','infer') and status in ('PROGRAM','SCENARIOS'):break\n            if status not in ('TEXT','PROGRAM','SCENARIOS'):")
s=s.replace("pp=d/f'adjudication{iteration}.json'", """if iteration==0 and guard.get('bad'):
                evidence+='\\nSPECIAL INPUT PROMISE AUDIT: Look up each flagged promise VERBATIM in the current instruction/docstring. If a supplied case violates what the prose says, return TEXT with a corrected domain ticket, even if EVERY test passes and the public model accepts the value. That is a contradiction, not a harmless implication of the model being normative. Do not use PASS just because an example itself shows what was intended. Distinguish true statements about a latent source from the observable input guarantee. For a false guard, quote the actual prose that refutes it.'
            pp=d/f'adjudication{iteration}.json'""")
p.write_text(s)
