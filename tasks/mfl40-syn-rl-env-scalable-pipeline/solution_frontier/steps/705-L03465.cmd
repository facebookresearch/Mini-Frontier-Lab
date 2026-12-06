cat > raft_audit_repair.py <<'PY'
"""Demonstrate a second, independent missing committed-prefix safety check and specify audit diagnostics precisely."""
from pack import R,write,dg
from sample import read
from manual_codefix import task
from revise import rotate
from pathlib import Path
import tempfile,shutil,json
n='raft-checkpoint-replay';p=R/'cand'/n;sf=R/'stats'/(n+'.json');st=read(sf);h=st['hash'];src=(p/'solution/solve.sh').read_text();start=src.index('            # Rule 12: committed entry safety');end=src.index('            expected_success = success',start) if '            expected_success = success' in src[start:] else src.index('            expected_last_index',start);actual=src[start:end]
new='''            # Rule 12: retain actual truncations, including changes before a later invalid entry.
            for cut in committed_cuts:
                errors.append(f"Removed committed log suffix starting at index {cut} at event {i}")
'''
assert 'pass' in actual and 'expected_success = success' not in actual
proposal=dict(action='fix',why='In event 2 of overwrite_committed, slot 1 is committed and its term changes from 1 to 2. Audit must report removal of the committed suffix, even when the subsequent response fields agree.',edits=[dict(old='def process_append_entries(state: FollowerState, req: Dict[str, Any]) -> bool:',new='def process_append_entries(state: FollowerState, req: Dict[str, Any], committed_cuts=None) -> bool:'),dict(old='                # truncate from this index\n                state.truncate_from(e.index)',new='                # truncate from this index\n                if committed_cuts is not None and e.index <= state.commit_index:\n                    committed_cuts.append(e.index)\n                state.truncate_from(e.index)'),dict(old='            success = process_append_entries(state, ev)',new='            committed_cuts = []\n            success = process_append_entries(state, ev, committed_cuts)'),dict(old=actual,new=new)],checks=[dict(case='overwrite_committed',step=0,at=['stdout','errors'],op='equal',value=['Removed committed log suffix starting at index 1 at event 2'])]);task(n,h,{},proposal)
st=read(sf);h2=st['hash'];assert h!=h2 and st.get('oracle_repairs')==2,(h,h2)
with tempfile.TemporaryDirectory(dir=R/'tmp') as td:
 d=Path(td)/'stage';shutil.copytree(p,d);doc=d/'instruction.md';t=doc.read_text();t=t.replace('Events are processed in order. Each request is immediately followed by its result (no interleaving).','Events are processed in order. In a well-paired trace, each request is immediately followed by its result. Audit also handles a missing result or a result without a request, as specified below. Blank lines do not count as events.');t=t.replace('highest term seen.','highest request term seen, initially 0. Result events do not change state.');t=t.replace('the follower’s log ends exactly at `prevLogIndex-1`','the follower’s last index is exactly `prevLogIndex`');t=t.replace('at the time of the request, else `false`.','immediately before processing the request, else `false`. Rule 8 still applies the snapshot when the request term is lower.');at=t.index('## Notes');t=t[:at]+'''## Audit diagnostic format

Event numbers in diagnostics count nonblank JSON records starting at zero. State starts with current term 0 and both commit_index and last_applied equal to the supplied snapshot index (0 without a snapshot). An initial log is interpreted in ascending absolute index order. In audit and replay, result events do not update term, commit or log. The term fields on results are informational. A zero-index, zero-term snapshot is represented as null.

Process each request before checking the following result. If that next event is missing or of the wrong type, append `Missing KIND after request at event I` where KIND is `AppendEntriesResult` or `InstallSnapshotResult` and I is the request event; leave any nonmatching next event for normal processing. A result processed independently adds `Orphan KIND at event I` at that result's event number. Replay simply ignores all result events. An unrecognized type TYPE changes no state; audit appends the warning `Unknown event type 'TYPE' at event I`. On the four recognized types the warnings array is empty.

Report any decrease in state as `Term decreased from A to B at event I` or `Commit index decreased from A to B at event I`, in that order. For Rule 12, record one error for each conflicting suffix cut that removes a committed entry: `Removed committed log suffix starting at index K at event I`, with K the conflicting absolute log index and I the request event. Report the cuts in processing order, including when a *later* entry in the same request is invalid. The safety check reports the violation without preventing the change. Report these state diagnostics before result errors.

For a paired result, emit one string `KIND FIELD mismatch at event I: expected A, got B` for each differing field. I is the result event; spell booleans `True`/`False` and integers in decimal. For AppendEntriesResult check fields `success`, `lastLogIndex`, `lastLogTerm` in that order. For InstallSnapshotResult check `success` only. Append findings in encounter order without deduplicating. Successful execution returns status 0 in both modes, including when the audit reports errors.

'''+t[at:];write(doc,t);assert dg(p)==h2 and rotate(p,d,h2)
st.update(hash=dg(p),prior=h2,audit_diagnostics_clarified=True);write(sf,json.dumps(st));print('audited exact new edition',st['hash'],flush=True)
PY
python3 -u raft_audit_repair.py > logs/raft-audit-fix 2>&1; cat logs/raft-audit-fix