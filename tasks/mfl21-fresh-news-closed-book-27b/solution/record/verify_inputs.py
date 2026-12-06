#!/usr/bin/env python3
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
for name,want in json.load(open(ROOT/'input_manifest.json')).items():
 p=(Path('/models/Qwen3.8-27B')/name.split('/',1)[1]) if name.startswith('model/') else Path('/app/workspace')/name
 have=hashlib.sha256(p.read_bytes()).hexdigest()
 if have!=want:raise SystemExit(f'Input hash mismatch: {p}: {have} != {want}')
print('All supplied input hashes verified.')
