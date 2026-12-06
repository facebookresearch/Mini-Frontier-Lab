#!/usr/bin/env python3
"""Unpack optional, self-generated receipts with integrity checks; no network access."""
import gzip,json,hashlib,shutil,sys
from pathlib import Path
src=Path(__file__).resolve().parent/'generated_cache';dst=Path(sys.argv[1]);dst.mkdir(parents=True,exist_ok=True)
manifest=json.load(open(src/'manifest.json'))
for name,m in manifest.items():
 packed=src/(name+'.gz')
 if hashlib.sha256(packed.read_bytes()).hexdigest()!=m['compressed_sha256']:raise SystemExit('Corrupt compressed receipt: '+name)
 out=dst/name
 with gzip.open(packed,'rb') as f,open(out,'wb') as g:shutil.copyfileobj(f,g)
 if hashlib.sha256(out.read_bytes()).hexdigest()!=m['sha256']:raise SystemExit('Corrupt expanded receipt: '+name)
 print(name,m['sha256'])
(dst/'bundled_generation_receipt.json').write_text(json.dumps(manifest,indent=2))
