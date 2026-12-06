#!/usr/bin/env python3
"""Static guardrails for training/check isolation, tensor packing and format."""
import argparse,json,re,sys,hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]));from common import read_jsonl,uid

def main():
 p=argparse.ArgumentParser();p.add_argument('--packed',required=True);p.add_argument('--checks',default=str(Path(__file__).resolve().parent));a=p.parse_args()
 path=Path(a.packed);check=Path(a.checks);deny=set(json.load(open(check/'question_hashes.json')))
 for d in read_jsonl(path/'positive_bank.jsonl'):
  assert uid(re.sub(r'[^\w]+',' ',d['question'].lower()).strip()) not in deny,d['id']
 print('No exact held-out questions in the positive training bank.')
 for f in path.glob('*.npz'):
  d=np.load(f);x=d['input_ids'];y=d['labels']
  assert x.shape==y.shape and x.ndim==2
  assert ((y[:,1:]!=-100).sum(-1)>0).all(),f
  assert (y[:,0]==-100).all(),f
  assert x.min()>=0 and x.max()<248320
  assert ((y==-100)|(y==x)).all()
  print(f.name,x.shape,'supervised',int((y!=-100).sum()))
 rows=read_jsonl(path/'synthetic_corpus.jsonl')
 assert all(isinstance(r['text'],str) and r['text'] for r in rows)
 for r in rows:
  if r['category'] in ['negative','retention']:
   assert '</think>' in r['text'] and '<|im_end|>' in r['text'],r['id']
  if r['category']=='onpolicy':assert 'CE weight exactly zero' in r['objective']
 print('Synthetic manifest:',len(rows),'texts; sha256',hashlib.sha256((path/'synthetic_corpus.jsonl').read_bytes()).hexdigest())
if __name__=='__main__':main()
