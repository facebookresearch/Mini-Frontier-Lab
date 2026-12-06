"""Replay public contrast cases using both independent target runtime and the ordinary public contract."""
from pathlib import Path
import os,json,sys
def allcases(f):
    import model
    docs=json.loads(Path(f).read_text())
    m=docs['method'];xs=docs['jobs']
    if m in ('flowxml','xslt'):
        import checker
        target=checker.load_impl('/work/migrate.xsl');out=[]
        for x in xs:
            got,want,txt=checker.comparison(target,x,model)
            if got!=want:raise ValueError('XML contrast disagrees')
            out.append(txt)
    elif m=='sed':
        import tapecheck
        out=[model.rewrite(x) for x in xs]
        for x,y in zip(xs,out):
            if tapecheck.native('/work/filter.sed',x)!=y:raise ValueError('sed contrast disagrees')
    elif m in ('irsql','irjq'):
        from ircheck import exercise
        out=[y for i,y in exercise(m,{'irsql':'/work/report.sql','irjq':'/work/filter.jq'}[m],xs,model)]
    elif m=='make':
        import makecheck
        out=[model.evaluate(x) for x in xs]
        for x,y in zip(xs,out):makecheck.check('/work/policy.mk',x,y)
    elif m=='printps':
        import presscheck
        out=[model.evaluate(x) for x in xs]
        for x,y in zip(xs,out):presscheck.check('/work/layout.ps',x,y)
    else:raise ValueError(m)
    return out
if __name__=='__main__':print(json.dumps(allcases(sys.argv[1]),sort_keys=True,allow_nan=False))
