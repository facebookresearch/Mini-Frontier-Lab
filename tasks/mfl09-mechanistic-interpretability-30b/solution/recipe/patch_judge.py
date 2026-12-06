from pathlib import Path
import shutil
R=Path(__file__).resolve().parent
W=Path('/app/work')
shutil.copy(R/'sharedjudge.py',W/'sharedjudge.py')
shutil.copy(R/'publicgate.py',W/'publicgate.py')
p=W/'jburst.py';s=p.read_text()
if 'sharedjudge' not in s:
    a=s.index('class Paused:');b=s.index('\n\ndef main():',a)
    s=s[:a]+"from sharedjudge import session as Paused\n"+s[b:]
    p.write_text(s)
p=W/'judgeq.py';s=p.read_text()
if 'sharedjudge' not in s:
    s=s.replace('def judge_rows(rows,', 'def _unlocked_judge_rows(rows,')
    a=s.index('\ndef summarize(rows):')
    s=s[:a]+"""
def judge_rows(rows, character=None, repeats=3, concurrency=96, do_adh=True, do_coh=True):
    from sharedjudge import session
    with session(any(r.get('answer') is None and r.get('reply') for r in rows)):
        return _unlocked_judge_rows(rows, character, repeats, max(80,concurrency), do_adh, do_coh)

"""+s[a:]
    p.write_text(s)
if 'from publicgate import check_row' not in s:
    marker='    c = character or r["character"]'
    assert s.count(marker)==1
    s=s.replace(marker,'    from publicgate import check_row\n    check_row(r)\n'+marker)
    p.write_text(s)
