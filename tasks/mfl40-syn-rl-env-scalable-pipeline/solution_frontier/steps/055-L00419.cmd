cat > /tmp/lab/native.tpl <<'PY'
"""Compare the native deployment artifact with the public workstation model."""
import io,json,os,subprocess,sys,tempfile,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'spec'))
import semantics,profiles
FAMILY='__FAMILY__'
SEEDS=__SEEDS__
STAGES=__STAGES__
def canon(x):
    return json.dumps(x,ensure_ascii=True,sort_keys=True,separators=(',',':'),allow_nan=False)
def xmlshape(el):
    def norm(t):
        return t if t and t.strip() else ''
    return [el.tag,dict(el.attrib),norm(el.text),[[xmlshape(ch),norm(ch.tail)] for ch in el if isinstance(ch.tag,str)]]
def one_xslt(seed,scale):
    import xml.etree.ElementTree as ET
    from lxml import etree as X
    source=profiles.make(seed,scale)
    if isinstance(source,str): source=source.encode('utf-8')
    expected=semantics.transform(ET.fromstring(source))
    parser=X.XMLParser(resolve_entities=False,no_network=True)
    transform=X.XSLT(X.parse('/work/transform.xsl',parser),access_control=X.XSLTAccessControl.DENY_ALL)
    actual=transform(X.fromstring(source,parser)).getroot()
    if actual is None or xmlshape(actual)!=xmlshape(expected):
        got='(empty)' if actual is None else X.tostring(actual,encoding='unicode')[:500]
        raise ValueError(f'wrong XML tree: got {got}, expected {ET.tostring(expected,encoding="unicode")[:500]}')
    return source,ET.tostring(expected,encoding='utf-8'),canon(xmlshape(expected))
def one_ps(seed,scale):
    job=json.loads(canon(profiles.make(seed,scale)))
    expected=semantics.compute(json.loads(canon(job)))
    with tempfile.TemporaryDirectory() as d:
        folder=Path(d);folder.chmod(0o755);inp=folder/'job.json';inp.write_text(canon(job));inp.chmod(0o644)
        run=subprocess.run([sys.executable,'/tests-helper/run-press.py' if Path('/tests-helper/run-press.py').exists() else '/work/run-press.py',str(inp),'/work/filter.ps'],cwd=folder,user=65534,group=65534,extra_groups=(),capture_output=True,timeout=100)
        if run.returncode:raise ValueError(f'printer returned {run.returncode}: '+(run.stderr+run.stdout)[-850:].decode(errors='replace'))
        actual=json.loads(run.stdout)
    if canon(actual)!=canon(expected):raise ValueError(f'wrong print result {str(actual)[:450]}, expected {str(expected)[:450]}')
    return (canon(job)+'\n').encode(),(canon(expected)+'\n').encode(),canon(expected)
def main(capture=False):
    distinct=set()
    for i,(seed,scale) in enumerate(zip(SEEDS,STAGES)):
        try:
            source,target,sig=(one_xslt if FAMILY=='xslt' else one_ps)(seed,scale)
            if capture and i==0:
                ext='xml' if FAMILY=='xslt' else 'json'
                (Path('/capture')/('example.'+ext)).write_bytes(source)
                (Path('/capture')/('example-result.'+ext)).write_bytes(target)
            distinct.add(sig)
        except Exception as exc:raise RuntimeError(f'seed={seed}, scale={scale}') from exc
    if capture:(Path('/capture')/'diversity.json').write_text(json.dumps({'distinct':len(distinct)}))
    print(f'{len(SEEDS)} instances passed')
if __name__=='__main__':main()
PY
cat > /tmp/lab/run-press.py <<'PY'
"""Exercise the print engine's array ABI. Usage: python3 run-press.py INPUT.json FILTER.ps"""
import json,subprocess,sys
from pathlib import Path
def literal(x):
    if type(x) is int:return str(x)
    if type(x) is list:return '['+' '.join(literal(y) for y in x)+']'
    raise TypeError('the press accepts nested integer arrays')
# A private dictionary keeps serialization helpers separate from the filter's dictionary.
PRINT=r"""
10 dict begin
/emit {
  dup type /arraytype eq 1 index type /packedarraytype eq or
  { ([) print true exch { exch { } { (,) print } ifelse emit false } forall pop (]) print }
  { dup type /integertype ne { (result must contain integers) = quit } if =only } ifelse
} bind def
emit (\n) print flush
end
"""
if __name__=='__main__':
    data=literal(json.loads(Path(sys.argv[1]).read_bytes()))+' pressfilter\n'+PRINT
    p=subprocess.run(['gs','-q','-dSAFER','-dNODISPLAY','-dBATCH','-dNOPAUSE','-f',str(Path(sys.argv[2]).resolve()),'-f','-'],input=data.encode('ascii'))
    raise SystemExit(p.returncode)
PY
cat > /tmp/lab/prompts/xslt-doc <<'EOF'
Deliver **/work/transform.xsl**, a standalone XSLT 1.0 stylesheet for the installed libxslt engine (Python lxml==6.1.3). The application compiles it using lxml.etree.XSLT, without application extension functions, calls it on the input document with no stylesheet parameters, and uses its single XML document element. Use native XSLT/EXSLT facilities with all file and network access disabled, and no external imports/includes.

The precise output tree is defined by **transform(root) in /work/semantics.py** on the same input parsed with Python's xml.etree.ElementTree. Match expanded names, attribute names and values, child order, and non-whitespace character content (including tails); whitespace-only text, namespace prefix choices, declaration, attribute order, comments and processing instructions are ignored. Input documents are those produced by the supplied **make(seed, scale) in /work/profiles.py** for nonnegative 63-bit seeds and scale levels 1 through 4. The sheet receives only the XML. Inspect /work/example.xml and /work/example-result.xml for a matched pair.
EOF
cat > /tmp/lab/prompts/ps-doc <<'EOF'
Deliver **/work/filter.ps** for the printer's native Ghostscript PostScript interpreter. Loading the file must define a procedure named **pressfilter** in the current dictionary. The caller pushes one integer array (possibly containing nested arrays), invokes `pressfilter`, and consumes its top operand as the result. Return the integer or nested array of integers corresponding to **compute(job) in /work/semantics.py**, the workstation's exact specification. Array order and integer values matter at every depth. Do not print an alternative representation; the caller serializes the returned operand. The filter must be self-contained and usable with Ghostscript 10 in SAFER, NODISPLAY, BATCH mode, without external programs, files or devices supplying the computation.

Input arrays use the JSON form of `make(seed, scale)` from `/work/profiles.py`, for nonnegative 63-bit seeds and scales 1 through 4. The procedure receives the array only. One input and the corresponding result are in `/work/example.json` and `/work/example-result.json`. You can run the actual calling convention with `python3 /work/run-press.py /work/example.json /work/filter.ps`. Each call must complete within 100 seconds.
EOF
python3 - <<'PY'
from pathlib import Path
p=Path('/tmp/lab/pack.py');s=p.read_text()
s=s.replace("marks=list(re.finditer", """s=re.sub(r'(?mi)^[ \\t]*(?:#{1,4}[ \\t]+|\\*\\*)(OVERVIEW|SCHEMA|CONTRACT|PROGRAM|PROFILE)(?:\\*\\*)?[ \\t]*$',r'=== \\1 ===',s)
 marks=list(re.finditer""")
s=s.replace('sqlite3?|sql|py|text','sqlite3?|sql|py|text|xslt|xsl|xml|postscript')
s=s.replace("if fam=='sql':return program","if fam in ('sql','xslt','ps'):return program").replace('"inv":("solve","json.loads(Path(sys.argv[1]).read_bytes())")','"inv":("solve","json.loads(Path(sys.argv[1]).read_bytes())"),"opt":("solve","json.loads(Path(sys.argv[1]).read_bytes())")')
s=s.replace("s=sections(path.read_text());assert",'''s=sections(path.read_text())
 if fam=='ps':
  from pscompile import translate
  s['PROGRAM']=translate(s['CONTRACT'])
 assert''')
s=s.replace("'codec':'decode.py'}[fam]","'codec':'decode.py','opt':'recover.py','xslt':'transform.xsl','ps':'filter.ps'}[fam]")
s=s.replace("(() if fam=='sql' else ('PROGRAM',))","(() if fam in ('sql','xslt','ps') else ('PROGRAM',))").replace("if fam!='sql':assert re.search","if fam not in ('sql','xslt','ps'):assert re.search").replace("if fam!='sql' else True,'reference", "if fam not in ('sql','xslt','ps') else True,'reference")
s=s.replace("verify=(R/'verify.tpl').read_text().replace('__FAMILY__',fam)", "verify=(R/('native.tpl' if fam in ('xslt','ps') else 'verify.tpl')).read_text().replace('__FAMILY__','inv' if fam=='opt' else fam)")
s=s.replace("write(d/'environment/Dockerfile',f'FROM {BASE}\\nWORKDIR /work\\nCOPY work/ /work/\\n')", """build={'xslt':'xml','ps':'ps','opt':'math'}.get(fam)
  pre=(R/('build-'+build)/'Dockerfile').read_text().rstrip()+'\\n' if build else f'FROM {BASE}\\n'
  write(d/'environment/Dockerfile',pre+'WORKDIR /work\\nCOPY work/ /work/\\n')
  if fam=='ps':
   shutil.copyfile(R/'run-press.py',pub/'run-press.py');shutil.copyfile(R/'run-press.py',spec/'run-press.py')""")
a=s.index("  text=s['OVERVIEW']");b=s.index("  write(d/'instruction.md'",a)
s=s[:a]+"""  if fam in ('xslt','ps'): tail=(R/'prompts'/(fam+'-doc')).read_text()
  else:
   tail=DOC['inv' if fam=='opt' else fam]+(CLIENV%('12' if fam=='fast' else '60') if fam!='sql' else '\\n')
   if fam=='opt':tail=tail.replace('Python 3.12 and its standard library are installed.', 'Python 3.12 is installed with NumPy 2.2.6, SciPy 1.14.1, SymPy 1.14.0, mpmath 1.3.0 and z3-solver 5.3.2.0.')
  text=s['OVERVIEW'].strip()+'\\n\\n'+tail
"""+s[b:]
s=s.replace("f'{cap}:/capture',BASE,'python3'", "f'{cap}:/capture',({'xslt':'lab-xslt','ps':'lab-ps','opt':'lab-math'}.get(fam,BASE)),'python3'")
s=s.replace("'--cpus','1.5'","'--cpus','1.5'").replace("'-e','PYTHONHASHSEED=0'","'-e','OPENBLAS_NUM_THREADS=1','-e','OMP_NUM_THREADS=1','-e','PYTHONHASHSEED=0'")
p.write_text(s)
p=Path('/tmp/lab/sample.py');p.write_text(p.read_text().replace("'port','delta'","'xslt','ps','opt','port','delta'"))
PY
pkill -TERM -f '^python3 -u pack.py' || true
cd /tmp/lab && python3 -u pack.py 18 >> logs/pack 2>&1