mkdir -p /tmp/lab/bridge /tmp/lab/prompts
cat > /tmp/lab/prompts/bridge-source <<'EOF'
You own a real legacy data exporter. Design a self-contained, domain-specific *physical* interchange representation of the logical engineering job below and implement its existing writer plus a reference reader for use in migration. It should faithfully model the kind of layout that would actually be used in this domain (directory/index+variable sections, grouped/repeated records, delta coordinates, correlated columns, nested/optional subrecords, etc. as appropriate). A genuinely nontrivial reader should need TWO or more interlocking technical mechanisms, not a wrapper around JSON/msgpack/pickle/zip, record renaming, generic tagged serializer, static struct-of-three-ints or arbitrary repeated layers. Include actual technical field semantics from the supplied schema. It is lossless on the supplied job profile. Most jobs should reach the hard path. Avoid invented unrelated special cases or a cryptographic obfuscation. Design for variable sizes, zero/negative values and non-ASCII strings where present; use arbitrary-size ints/64-bit as appropriate and store every field that matters. Binary payloads under 1 MiB, fast stdlib only. Never execute embedded code or use pickle/marshal/eval. Do not modify the input object. All relations and examples in your text must agree with the actual code. Use no other modules except standard library and the one named below.
Two sections, exact markers, raw source only:
=== CONTRACT ===
Public legacy.py with a descriptive module docstring, function valid(job) -> bool (structural validity, not solving the recovery), and encode(job) -> bytes. Annotate the precise wire layout around actual packing code. This code is what an existing field exporter runs. Must preserve enough information for a general reader, regardless of latent witnesses or RNG seed. No public decode function and no trivial raw-payload bypass.
=== PROGRAM ===
Private reference reader implementation source. Defines load_input(blob:bytes)->JSON-compatible job. Can import constants or helpers from legacy (which is the above writer) but no profiles, original producer seed or answer. A genuine parsing/decoding algorithm, exact value round-trip for all supported logical job objects. No CLI. One contiguous Python module.
EOF
cat > /tmp/lab/prompts/bridge-target <<'EOF'
You maintain the consuming side of a deployable technical artifact. Given a job and possible valid logical result format, design a *different domain-specific native target image* representing the result. Provide the consumer's public parser and a reference emitter. The consuming runtime expects a genuine application artifact; encoding should require a substantial synthesis step, e.g. planning offsets/references, packing domain-specific tables with alignment/sharing, mapping result fields into a constrained representation or forming checked transition runs. Make the normal paths nontrivial and realistic for this exact domain, not just a generic JSON TLV wrapper, ad-hoc obfuscation or unrelated compression layers. Use the logical job to provide natural cross-references if appropriate, but never require the exact planted witness. Equivalent logical answers should be representable; if positions, dimensions, numeric bounds or lossless representation matter, ensure every reasonable result reachable on the job profile can be represented. For nonintegral real values use IEEE float64, preserving checker precision; very large exact integers might require signed varints. The acceptance definition will be the actual reader and original public logical predicate. Do not make up extra prose claims that the reader does not implement. Little-endian or bit order must be clear in the public code. All artifacts passive data, no pickle/marshal/eval/executable expressions, stdlib only. No external files or side effects. No writing the answer under a raw unvalidated fallback field. Keep each image small and efficient.
Two exact sections with source only:
=== CONTRACT ===
The COMPLETE public device.py module, with docstrings/field comments on the format, and read_image(blob:bytes, job) -> JSON logical result. It interprets the artifact for the given logical job and raises ValueError or similar if outside the supported format. No writer in the public code. Can expose shared pure constants/helpers. The incoming job is a JSON object/array as shown, never a source filename. Do not import any private modules.
=== PROGRAM ===
Complete reference producer module defines emit_image(answer,job)->bytes; can import public device helpers but cannot call the data generator or solver. Must be a genuine emitter from the logical answer/job, with all checksums/lengths calculated, not fixture-specific. No CLI or test code. Match the reader exactly.
EOF
cat > /tmp/lab/bridge_auth.py <<'PY'
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time,os,re,json,random,sys,hashlib
from pack import R,sections,write
from modwrite import code
from sample import read
from api import chat
B=R/'bridge'
def author(p,st,side):
 nm=p.name;w=B/nm;w.mkdir(exist_ok=True);fam=st['fam'];pub=p/'environment/work'
 main='runtime.py' if fam=='compile' else 'semantics.py'
 inp=pub/'example.json';out=pub/'example-result.json'
 material='Base objective and interface:\n'+(p/'instruction.md').read_text()+'\nPublic logical acceptance/evaluation:\n'+(pub/main).read_text()+'\nInput shape (fixtures for your inspection only, do not disclose a seed or embed generation):\n'+(pub/'profiles.py').read_text()[:19000]+'\nExample logical job and valid result (previews):\n'+inp.read_text()[:1700]+'\n'+out.read_text()[:1700]
 try:
  prompt=(R/'prompts'/('bridge-'+side)).read_text()
  s,reason,u,_=chat([dict(role='system',content=prompt),dict(role='user',content=material)],'d',12500,.55,True,budget=2900)
  write(w/(side+'.raw'),s);sec=sections(s)
  k1,k2=('encode','load_input') if side=='source' else ('read_image','emit_image')
  a=code(sec.get('CONTRACT',s),k1);b=code(sec.get('PROGRAM',s),k2)
  assert a and b and (side!='source' or re.search(r'\bdef valid\s*\(',a))
  # Reject a public module that accidentally contains the inverse.
  assert not re.search(r'\bdef '+k2+r'\s*\(',a)
  write(w/(side+'.public.py'),a);write(w/(side+'.inverse.py'),b)
  print(time.strftime('%H:%M:%S'),nm,side,len(a),len(b),flush=True)
 except Exception as e:print('adapter failed',nm,side,str(e)[:100],flush=True)
def main():
 seen=set();pend={};rng=random.Random(203)
 with ThreadPoolExecutor(50) as ex:
  while not (R/'BRIDGE_STOP').exists():
   pend={k:v for k,v in pend.items() if not v.done()};opts=[]
   for f in (R/'stats').glob('*.json'):
    st=read(f);nm=f.stem;p=R/'cand'/nm
    if st.get('fam') not in ('inv','opt','compile') or not p.is_dir() or not read(R/'adm'/f.name).get('ok'):continue
    if read(R/'probe'/f.name).get('ok')==False:continue
    for side in ('source','target'):
     k=(nm,side)
     if k in seen or (B/nm/(side+'.inverse.py')).exists():continue
     opts.append((rng.random(),p,st,side))
   opts.sort(key=lambda x:x[0])
   for _,p,st,side in opts[:max(0,50-len(pend))]:
    k=p.name,side;seen.add(k);pend[k]=ex.submit(author,p,st,side)
   time.sleep(3)
if __name__=='__main__':main()
PY
cd /tmp/lab && python3 -u bridge_auth.py > logs/bridge-auth 2>&1