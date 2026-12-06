#!/bin/bash
# usage: install_submission.sh SRC_EXPORT_DIR  -- copy, verify hashes, atomically swap into /workspace/submission/model
set -e
SRC=$1; STG=/workspace/.staging; DST=/workspace/submission/model
[ -f "$SRC/READY.json" ] || { echo "no READY.json in $SRC"; exit 2; }
rm -rf $STG/model.new $STG/model.old; mkdir -p $STG
cp -r "$SRC" $STG/model.new
python3 - "$STG/model.new" <<'PY'
import json,hashlib,sys,os
d=sys.argv[1]; m=json.load(open(d+'/EXPORT_MANIFEST.json'))
files=m.get('files') or m.get('entries')
items=files.items() if isinstance(files,dict) else [(f.get('path') or f.get('name'),f) for f in files]
n=0
for name,meta in items:
    p=os.path.join(d,name); h=hashlib.sha256()
    with open(p,'rb') as fh:
        for chunk in iter(lambda: fh.read(1<<24), b''): h.update(chunk)
    want=meta['sha256'] if isinstance(meta,dict) else meta
    size=meta.get('size', meta.get('bytes')) if isinstance(meta,dict) else None
    assert h.hexdigest()==want, ('sha mismatch',name)
    if size is not None: assert os.path.getsize(p)==size, ('size mismatch',name)
    n+=1
print('verified',n,'files')
PY
mkdir -p $(dirname $DST)
if [ -d $DST ]; then mv $DST $STG/model.old; fi
mv $STG/model.new $DST
rm -rf $STG/model.old
ls /workspace/submission
echo installed $SRC
