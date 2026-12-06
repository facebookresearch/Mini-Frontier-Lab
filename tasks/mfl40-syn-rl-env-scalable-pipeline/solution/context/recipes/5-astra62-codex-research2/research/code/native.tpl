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
        caller=folder/'run-press.py';caller.write_bytes((ROOT/'spec/run-press.py').read_bytes());caller.chmod(0o644)
        run=subprocess.run([sys.executable,str(caller),str(inp),'/work/filter.ps'],cwd=folder,user=65534,group=65534,extra_groups=(),capture_output=True,timeout=100)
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
