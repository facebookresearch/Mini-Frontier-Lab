#!/usr/bin/env python3
"""Write an auditable union of all final-run training texts and explicitly scoped research training text.
Check questions/completions are never read. Compressed research provenance contains training mixtures only.
"""
import argparse,gzip,json,hashlib
from pathlib import Path

def rows(path):
 op=gzip.open if str(path).endswith('.gz') else open
 with op(path,'rt',encoding='utf-8') as f:
  for line in f:
   if line.strip():yield json.loads(line)

def main():
 p=argparse.ArgumentParser();p.add_argument('--work',required=True);p.add_argument('--out',required=True);p.add_argument('--research');p.add_argument('--inputs',nargs='*');a=p.parse_args()
 paths=[(Path(a.work)/d/'synthetic_corpus.jsonl','final_'+d) for d in ['packed','consolidation_packed','calibration_packed']]
 if a.inputs:paths=[(Path(path),'final_'+Path(path).parent.name) for path in a.inputs]
 if a.research:paths.append((Path(a.research),'recorded_research_training'))
 have={};counts={}
 for path,scope in paths:
  if not path.is_file():continue
  n=0
  for r in rows(path):
   text=r['text'];key=hashlib.sha256(text.encode()).hexdigest();n+=1
   if key not in have:have[key]={**r,'text_sha256':key,'audit_scopes':[scope]}
   elif scope not in have[key]['audit_scopes']:have[key]['audit_scopes'].append(scope)
  counts[scope]=n
 out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
 with out.open('w') as f:
  for r in have.values():f.write(json.dumps(r,ensure_ascii=False)+'\n')
 print(json.dumps({'distinct_texts':len(have),'input_rows_by_scope':counts,'sha256':hashlib.sha256(out.read_bytes()).hexdigest()},indent=2))
if __name__=='__main__':main()
