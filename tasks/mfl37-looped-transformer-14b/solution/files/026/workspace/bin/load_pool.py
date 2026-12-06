import json, pickle, time
t=time.time(); rows=[]
with open('/opt/data/pool/admission/rows/dense.jsonl') as f:
    for line in f:
        r=json.loads(line)
        rows.append(r)
pickle.dump(rows, open('/workspace/gen/pool_rows.pkl','wb'), protocol=4)
print(len(rows), 'rows', round(time.time()-t), 's')
print(sorted(rows[0].keys()))
