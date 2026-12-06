# asrun/step292_clean_selection.py (T149 cleaned re-run): the inline Python of transcript step 292 of pushforward
# round 182, verbatim below this header: sel_h3_d300_clean.json = sel_h3_d300.json without the rows whose combined
# WikiText-103/C4 frequency is over 4000 (the rows finalize_override.py dropped from C2). Run from /workspace/work.
import json, numpy as np
comb = np.load('freq_comb.npy')
s = json.load(open('sel_h3_d300.json'))
bad = {t for t in s['rows'] if comb[t] > 4000}
s['rows'] = [t for t in s['rows'] if t not in bad]
s['init'] = {k: v for k, v in s['init'].items() if int(k) not in bad}
s['stats'] = {k: v for k, v in s['stats'].items() if int(k) not in bad}
json.dump(s, open('sel_h3_d300_clean.json', 'w'))
print('rows', len(s['rows']), 'destroyed', len(s['init']))
