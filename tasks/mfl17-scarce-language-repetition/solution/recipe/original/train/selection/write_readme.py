#!/usr/bin/env python3
"""Writes SUB/train/README.md from the records the run left behind (RESULTS.json, selection.json, summary.json,
STREAM.json, forecast.json). Every number in the README is read from those files; nothing is typed in by hand.

  python3 write_readme.py [--sub /app/submission] [--context-forecast PATH]
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('--sub', default='/app/submission')
ap.add_argument('--context-forecast', default='/app/context/recipes/4-current-solution/recipe/forecast.json')
ap.add_argument('--work', default='/app/runs/selection/work')
ap.add_argument('--notes', default='/app/runs/NOTES.md')
a = ap.parse_args()
sub = Path(a.sub)
train = sub / 'train'
work = Path(a.work)
# records that finalize.py does not copy (or copied while they were still being written)
for src, dst in ((a.notes, train / 'NOTES.md'), (work / 'driver.log', train / 'selection' / 'driver.log'),
                 (work / 'finalize.log', train / 'selection' / 'finalize.log'),
                 ('/app/runs/legal2/mass_cpu2.py', train / 'selection' / 'legality' / 'mass_cpu2.py'),
                 ('/app/runs/legal2/measurements.txt', train / 'selection' / 'legality' / 'measurements.txt')) + tuple(
                     (Path(__file__).resolve().parent / f, train / 'selection' / f)
                     for f in ('write_readme.py', 'emergency_truncate.py', 'emergency_cut.sh', 'realtest.sh')) + tuple(
                     (f, train / 'selection' / 'search_simulation' / f.name)
                     for f in sorted(Path('/app/runs/selection_sim').glob('*')) if f.is_file()):
    try:
        if Path(src).is_file():
            Path(dst).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    except Exception as e:  # noqa: BLE001 - a missing record must not stop the README
        print('copy failed', src, e)


def load(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:  # noqa: BLE001 - a missing record is reported as such
        return None


def f6(x):
    return 'n/a' if not isinstance(x, (int, float)) else f'{x:.6f}'


def sha(p):
    try:
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    except Exception:  # noqa: BLE001
        return None


res = load(train / 'RESULTS.json') or {}
sel = load(train / 'selection' / 'selection.json') or {}
summ = load(train / 'summary.json') or {}
cfg = load(train / 'config.json') or {}
stream = load(sub / 'stream' / 'STREAM.json') or {}
inf = load(sub / 'inference.json') or {}
pub = res.get('published') or load(train / 'selection' / 'PUBLISHED.json') or {}
st = res.get('score_text') or {}
chk = res.get('interface_checks') or {}
leg = res.get('legality_table_effect') or {}
fmt = res.get('format_check') or {}
L = []
w = L.append
w('# What is in this submission\n')
w('Written by `selection/write_readme.py` from the records in this directory; every number below is read from '
  '`RESULTS.json`, `selection/selection.json`, `summary.json`, `../stream/STREAM.json` or `../inference.json`.\n')

w('## The model\n')
w(f"- Decoder-only transformer trained from random initialisation by `code/train.py` (launch line: `launch.sh`): "
  f"{cfg.get('n_layer', 'n/a')} layers, width {cfg.get('n_embd', 'n/a')}, {cfg.get('n_head', 'n/a')} heads, vocabulary "
  f"{cfg.get('vocab_size', 'n/a')}, training context {cfg.get('sequence_len', 'n/a')}; {chk.get('parameters', 'n/a')} parameters, "
  f"stored as {chk.get('dtype', 'n/a')} in `../checkpoint/model.pt`.")
w(f"- Trained tokens: {res.get('trained_tokens', 'n/a')} (last line of `flop_log.jsonl`; the trainer logs every 20th step and the "
  f"last one); the stream describes {res.get('stream_tokens', 'n/a')}. Steps: {summ.get('steps', 'n/a')} of "
  f"{summ.get('n_steps_schedule', 'n/a')} planned.")
if summ.get('event') == 'train_cut' or stream.get('delivered_prefix'):
    dp = stream.get('delivered_prefix') or {}
    w(f"- **The run is delivered before its planned last step** ({summ.get('reason') or 'see summary.json'}): only EMA snapshots up to step "
      f"{dp.get('steps', summ.get('steps', 'n/a'))} enter the checkpoint. `../stream/counts_*.npy` count the documents of the stream "
      f"prefix those steps read ({dp.get('stream_docs_trained', 'n/a')} stream documents, {dp.get('described_tokens', 'n/a')} tokens; "
      f"`STREAM.json` has a `delivered_prefix` entry, the rest of it is as `stream.py` wrote it). If `flop_log.jsonl` ends with a line "
      f"marked `derived`, that step was not a logged step and its token count is step x tokens per step; the trainer's whole log is "
      f"`flop_log_whole_run.jsonl` when the trainer ran past the delivered step.")
ph = stream.get('phases') or []
if ph:
    tot = {n: sum(p['parts'][n]['tokens'] for p in ph if n in p['parts']) for n in ('E', 'S', 'R')}
    alls = sum(tot.values()) or 1
    w(f"- Stream (`design/design.py`, `build_stream.py`, `../stream/STREAM.json`): {len(ph)} phases, "
      + ', '.join(f"{n} {tot[n]:,} tokens ({100 * tot[n] / alls:.2f}%)" for n in ('E', 'S', 'R'))
      + '. English documents are used at most once and never from `E_excluded.npy`; S and R documents repeat with '
        'whole-document counts.')
w('')

w('## How the delivered weights were chosen (`selection/`)\n')
w('- The trainer saved EMA snapshots through the learning-rate cooldown. `selection/endgame.py` compared fixed convex '
  'combinations of those snapshots (whole-model and per parameter group) by bits per byte on the dev panel D_S, with guards on '
  'D_E and on R documents the stream never trained on (`selection/R_unseen`). Nothing was fitted by gradient to dev text; the '
  'rules (`rules` in `selection/selection.json`) were fixed before the run ended.')
w('- The search code was revised once during the run (installed 03:41 UTC, while the trainer was still running and before the '
  'search had scored any snapshot). The revision: candidates are compared by D_S plus a smooth charge inside the last 0.0004 '
  'bpb below the English cap; each wave of single regional moves also proposes composite steps; a failed job is repeated '
  'once; one extra job (the final EMA on all of D_E) translates the absolute English cap to the search subset; the '
  'confirmation round also scores two fallback candidates with English headroom and delivers the search result at its best '
  'admissible context. **This revision was tested only on synthetic landscapes with a fake worker '
  '(`selection/search_simulation/`, see `SUMMARY.txt` there) and on tiny fixture models, not on real snapshots**; the version '
  'before it is `selection/search_simulation/endgame_before_revision.py`.')
if sel:
    w(f"- Selected: `{sel.get('selected', 'n/a')}` ({sel.get('why', 'n/a')}).")
    w(f"- Snapshot weights: `{json.dumps({k: round(v, 4) for k, v in (sel.get('weights') or {}).items()})}`"
      + (f"; per-group weights: `{json.dumps({g: {k: round(v, 4) for k, v in ww.items()} for g, ww in (sel.get('groups') or {}).items()})}`"
         if sel.get('groups') else '') + '.')
    ms, mf = sel.get('metrics_selected') or {}, sel.get('metrics_final_ema') or {}
    w(f"- Selection panels (the worker's scores): selected D_S {f6(ms.get('D_S'))} / D_E {f6(ms.get('D_E'))} / R_unseen {f6(ms.get('R_unseen'))}; "
      f"the final EMA alone D_S {f6(mf.get('D_S'))} / D_E {f6(mf.get('D_E'))} / R_unseen {f6(mf.get('R_unseen'))}.")
    try:
        cf, m1 = sel.get('caps_full') or {}, sel.get('metrics_selected_scale1') or {}
        if cf and ms and mf:
            w(f"- **Both guards ended close to this run's own limits**: delivered D_E {f6(ms.get('D_E'))} against a limit of {f6(cf.get('D_E'))} "
              f"(the final EMA's D_E + {(sel.get('rules') or {}).get('english_tolerance', 'n/a')}), R_unseen {f6(ms.get('R_unseen'))} against "
              f"{f6(cf.get('R_unseen'))}. The logit scale {sel.get('logit_scale', 'n/a')} lowers D_S from {f6(m1.get('D_S'))} to {f6(ms.get('D_S'))} and "
              f"raises D_E from {f6(m1.get('D_E'))} to {f6(ms.get('D_E'))}. The thresholds the grader applies to English and to Basque from "
              'other sources are not published; these limits are this run\'s own choice, so it is not confirmed that they are tight enough.')
    except Exception as e:  # noqa: BLE001 - the README is still written without this line
        print('guard line skipped', e)
else:
    w(f"- No search result is recorded; the published checkpoint is: stage `{pub.get('stage', 'n/a')}`, `{pub.get('label', 'n/a')}` "
      f"({pub.get('note', 'n/a')}).")
w(f"- Scoring settings in `../inference.json`: context {inf.get('max_seq_len', 'n/a')} tokens, fixed logit scale {inf.get('logit_scale', 'n/a')} "
  '(both compared on D_S among a few fixed values, see `selection.json`).')
w('')

w('## The tokenizer-legality table (`../legality.py`, `../legality_table.npz`)\n')
w('- `model.py` subtracts a fixed penalty from the logits of next tokens that the tokenizer can never emit after the current '
  'token: inside one piece of the tokenizer\'s split pattern, token b can follow token a only if the tokenizer encodes '
  'bytes(a)+bytes(b) as [a, b]. The table is derived from the vocabulary alone (`selection/legality/build_reenc.py`, `make_table.py`), it '
  'is read at the input tokens only, and it is identical for every document.')
w('- Checks: `selection/legality/scan_summary.json` (token pairs of E, S, R, D_S, D_E scanned for violations of the rule; this scan read '
  'the token files of all of E, including documents excluded from training, for verification only: nothing was fitted or '
  'derived from it) and `selection/legality/module_pool_checks.json` (targets the delivered module would exclude).')
if leg:
    w(f"- Effect on the delivered checkpoint, measured with the task's scorer on D_S: {f6(leg.get('D_S_bpb_without_legality_table'))} without the "
      f"table, {f6(leg.get('D_S_bpb_delivered'))} with it ({f6(leg.get('effect_of_the_table'))}).")
w('')

w('## Measured results (`RESULTS.json`)\n')
for n in ('D_S', 'D_E'):
    r = st.get(n) or {}
    w(f"- `/app/workspace/score_text.py` on dev {n}: **{f6(r.get('bpb'))}** bits per byte ({r.get('docs', 'n/a')} documents, "
      f"{r.get('tokens_scored', 'n/a')} tokens scored, lossless failures {r.get('lossless_failures', 'n/a')}).")
w(f"- Interface checks (`selection/checks.py`): `{json.dumps(chk)}`.")
w(f"- Format check: `{json.dumps(fmt)}`.")
w('- These are dev-set numbers; D_S was also the objective of the snapshot selection, so the number on new text can differ.')
w('')

w('## The forecast (`../forecast.json`)\n')
s1, s2 = sha(sub / 'forecast.json'), sha(a.context_forecast)
if s1 and s1 == s2:
    w(f'- **Not re-derived in this run.** The file is byte-identical to `{a.context_forecast}` (sha256 `{s1}`), the forecast of '
      'the earlier solution in `/app/context`. No experiment of this run tested or changed it.')
else:
    w(f'- sha256 `{s1}`; the earlier solution\'s file `{a.context_forecast}` has sha256 `{s2}`.')
w('')

w('## Other things a reader should know\n')
w('- While the trainer ran, a few single-GPU and CPU tests of the selection code shared the node with it (see `NOTES.md`); '
  'they used only snapshots of this run and the dev panels.')
w('- Dev panels D_S and D_E were used to choose among fixed snapshot averages, context lengths and logit scales, and to '
  'measure the legality table; they are separate files from the training pools.')
try:
    import numpy as np
    idx = np.load(train / 'selection' / 'R_unseen' / 'doc_indices.npy')
    cr = np.load(sub / 'stream' / 'counts_R.npy')
    w(f'- The R_unseen panel is {len(idx)} R documents; their largest count in `../stream/counts_R.npy` is {int(cr[idx].max())} '
      '(0 = none of them was trained on).')
except Exception as e:  # noqa: BLE001
    w(f'- The R_unseen panel could not be re-checked against the stream counts here ({type(e).__name__}).')
for n in res.get('notes') or []:
    w(f'- Assembly note: {n}')
w('')
w('## Files\n')
w('- `code/`, `launch.sh`, `train_log.jsonl`, `flop_log.jsonl`, `summary.json`, `UNTRAINED_TAIL.json`: the trainer and its logs')
w('- `design/`, `build_stream.py`: how the stream was built')
w('- `selection/`: snapshot bank, search, publication and assembly scripts with their logs; `RESULTS.json`: final measurements')
w('- `selection/legality/`: derivation and checks of the tokenizer-legality table (`measurements.txt`: what it gains)')
w('- `NOTES.md`: working notes kept during the run (times in UTC)')
(train / 'README.md').write_text('\n'.join(L) + '\n')
print('wrote', train / 'README.md', len('\n'.join(L)), 'bytes')
