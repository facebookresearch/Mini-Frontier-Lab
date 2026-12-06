"""Catch unbound global names in controller and worker code, including nested functions, without starting GPU work."""
from pathlib import Path
import sys,builtins,types,dis,importlib
p=Path(__file__).resolve().parent
sys.path[:0]=[str(p),'/app/work','/app']
names='ops study newdata expert evaluate rounds selection audit early softcue install deliver verify extended brevity hindsight geometry orthofit projection mirror mirrorcache pairscore pairs rankfit mathteach capgen cues bridge closures bridgefit forks branchfit copytrial localedits editfit fusion ladder faults repair repairfit budget_install rebuild endfit endings sealed stockpack guardscale intact report transport placement forecast sourcecheck lastblock crossphase detailfit details trajectory commonrole screen_clock integrity cf_report audit_detail'.split()
names+='edges edgefit rechecking fusion_early publicgate judge_provenance finalize errorfamilies judgenoise replaycfg wordmap wordfit wordstudy audited_io pairedparents predecessors replay_input_check artifact_replay guardband batch_identity decision_replay'.split()
errors=[]
def walk(code,m):
    for ins in dis.get_instructions(code):
        if ins.opname in ('LOAD_GLOBAL','LOAD_FROM_DICT_OR_GLOBALS') and ins.argval not in vars(m) and ins.argval not in vars(builtins):
            errors.append((m.__name__,code.co_name,ins.argval))
    for v in code.co_consts:
        if isinstance(v,types.CodeType):walk(v,m)
for name in names:
    m=importlib.import_module(name)
    for f in vars(m).values():
        if isinstance(f,types.FunctionType) and f.__module__==m.__name__:walk(f.__code__,m)
print('checked',len(names),'modules;',len(set(errors)),'unbound global references')
for e in sorted(set(errors)):print(*e)
if errors:raise SystemExit(1)
