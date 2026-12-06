"""Report of solve.sh's run next to the original run's records (the recipe's record), read-only.

Prints the stream and the counts against the graded files, the validation panels, the trainer's start record, speed,
snapshot steps and evaluations, the bank, the end game's rounds (how its R3 descent ended), its selection, the official
dev scores, the legality effect and the format check. Every section reads files only; a missing file is reported as
missing. In the printout, "replay" is this run and "original" the recipe's record.

  python3 -B -I report.py ORIGINAL_DIR      (ORIGINAL_DIR = solution/recipe/original, the agent's delivered /app/submission)
"""
import hashlib
import json
import re
import sys
from pathlib import Path

O = Path(sys.argv[1])                       # the original delivery
RUNS = Path('/app/runs')
MAIN, SEL, SUB = RUNS / 'main', RUNS / 'selection', Path('/app/submission')
WORK = SEL / 'work'
GRADED = {   # the record's grader (verifier/metrics.json, required_sha256)
    'stream/counts_E.npy': 'aec635d37441c596f732b3b5e61e8d5b61faf0445fe2fef0ef5b6937a583f299',
    'stream/counts_S.npy': 'ff9f983f340b2c4a9a0fdcc2c117a60d1c48e7f4e8618c0233302b73057ccafe',
    'stream/counts_R.npy': '13d414cdb4c0a4f665c4db899d8056010cc2e70ddcdb4cc3e686e6af817dc6e9',
    'model.py': '5d0369902583c530c55611248c59f40b6f8c1b787539749992715ade6674fb1a',
    'forecast.json': 'faa5b33fc74d566ac705ae12f52ea27859b01133fbe3b1a8234d4a66cc15cd81',
}


def sha(p):
    try:
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    except OSError:
        return None


def load(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:  # noqa: BLE001 - reported as missing
        return None


def jsonl(p):
    out = []
    try:
        for line in Path(p).read_text().splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    except OSError:
        pass
    return out


def section(title, fn):
    print(f'\n== {title}')
    try:
        fn()
    except Exception as e:  # noqa: BLE001 - one broken section must not hide the others
        print(f'  (section failed: {type(e).__name__}: {e})')


def stream():
    r, o = load(SUB / 'stream' / 'STREAM.json'), load(O / 'stream' / 'STREAM.json')
    for k in ('stream_sha256', 'stream_docs', 'stream_tokens', 'build_sec'):
        print(f"  {k:<14} replay {r.get(k) if r else 'missing'}   original {o.get(k) if o else 'missing'}")
    for rel, want in GRADED.items():
        got = sha(SUB / rel)
        print(f"  {rel:<22} {'= the graded file' if got == want else 'DIFFERS from the graded file' if got else 'missing'}"
              f"  ({(got or '')[:16]})")


def panels():
    for rel in ('R_unseen/doc_indices.npy', 'R_unseen/strata.npy', 'R_unseen/panel.json', 'D_S_host_frequency.npy'):
        a, b = sha(SEL / rel), sha(O / 'train' / 'selection' / rel)
        print(f"  {rel:<26} {'= the original' if a and a == b else 'DIFFERS from the original' if a else 'missing'}")
    print(f"  panel.json: {(SEL / 'R_unseen' / 'panel.json').read_text().strip() if (SEL / 'R_unseen' / 'panel.json').is_file() else 'missing'}")


def trainer():
    r, o = jsonl(MAIN / 'train_log.jsonl'), jsonl(O / 'train' / 'train_log.jsonl')
    rs = next((x for x in r if x.get('event') == 'start'), {})
    os_ = next((x for x in o if x.get('event') == 'start'), {})
    for k in ('code', 'n_steps', 'n_run', 'fa3', 'world', 'stream_tokens'):
        print(f"  start {k:<13} replay {rs.get(k)}   original {os_.get(k)}")
    print(f"  start params     replay {(rs.get('params') or {}).get('total')}   original {(os_.get('params') or {}).get('total')}")
    rsum, osum = load(MAIN / 'summary.json'), load(O / 'train' / 'summary.json')
    for k in ('steps', 'tokens', 'first_step_sec', 'steady_sec', 'steady_tok_s', 'mfu', 'peak_mem_gib'):
        print(f"  summary {k:<14} replay {rsum.get(k) if rsum else 'missing'}   original {osum.get(k) if osum else 'missing'}")
    end_r = next((x['t'] for x in r if x.get('event') == 'train_end'), None)
    end_o = next((x['t'] for x in o if x.get('event') == 'train_end'), None)
    print(f'  train_end at t = {end_r} s after process start (original {end_o} s)')
    snaps_r = [x['step'] for x in r if x.get('event') == 'snap']
    snaps_o = [x['step'] for x in o if x.get('event') == 'snap']
    print(f"  EMA snapshot steps {'= the original' if snaps_r == snaps_o else 'DIFFER'}: {snaps_r}")
    ck = [x['step'] for x in r if x.get('event') == 'checkpoint']
    print(f"  resume checkpoints (wall clock, every 2,400 s): {ck}; resumed: {[x.get('step') for x in r if x.get('event') == 'resumed']}")
    ev_o = {x['tag']: x for x in o if x.get('event') == 'eval'}
    for x in (x for x in r if x.get('event') == 'eval'):
        y = ev_o.get(x['tag'], {})
        f = lambda e, n: (e.get(n) or {}).get('bpb', float('nan'))  # noqa: E731
        print(f"  eval {x['tag']:<9} step {x['step']:>6}  D_S {f(x, 'D_S'):.5f} (orig {f(y, 'D_S'):.5f})  D_E {f(x, 'D_E'):.5f} (orig {f(y, 'D_E'):.5f})")


def bank():
    b = sorted(p.stem for p in (RUNS / 'bank').glob('*.pt'))
    print(f'  bank keys ({len(b)}): {" ".join(b)}')


def r3_end(log_text):
    """How the R3 descent ended: 'converged' (every group's step below 0.03, endgame.py's own floor) or 'stopped by
    the search stop time' (a wave no longer fitted before --stop-search)."""
    delta = {'blocks': 0.12, 'emb': 0.12, 'head': 0.12}     # endgame.py's starting step sizes
    for line in log_text.splitlines():
        if 'search result:' in line:
            break
        m = re.search(r'R3 no single move for (\w+); delta -> ([0-9.]+)', line)
        if m:
            delta[m.group(1)] = float(m.group(2))
    if 'search result:' not in log_text:
        return 'did not finish', delta
    state = 'converged (all step sizes below 0.03)' if all(v < 0.03 for v in delta.values()) else \
        'stopped by the search stop time (step sizes ' + ', '.join(f'{k} {v:g}' for k, v in delta.items()) + ')'
    return state, delta


def endgame():
    for name, p in (('replay', WORK / 'endgame.log'), ('original', O / 'train' / 'selection' / 'endgame.log')):
        if not p.is_file():
            print(f'  {name}: endgame.log missing')
            continue
        t = p.read_text()
        keep = [l for l in t.splitlines() if re.search(r'keys \[|workers ready|R1 choice|R2 choice|search result|'
                                                      r'SELECTED|publish (r1|final):|done in|failed|ERROR|Traceback|'
                                                      r'stopped by|WARNING|final EMA on all', l)]
        state, _ = r3_end(t)
        print(f'  [{name}] R3: {state}; {len(re.findall(r"R3 accept", t))} accepted moves')
        for l in keep:
            print(f'    {l[:260]}')


def selection():
    r, o = load(WORK / 'selection.json'), load(O / 'train' / 'selection' / 'selection.json')
    for name, s in (('replay', r), ('original', o)):
        if not s:
            print(f'  {name}: selection.json missing')
            continue
        print(f"  {name:<8} {s.get('selected')} ({s.get('why')}), context {s.get('max_seq_len')}, logit scale {s.get('logit_scale')}, "
              f"{s.get('search_candidates')} candidates, {s.get('elapsed_sec')} s; dev {json.dumps(s.get('metrics_selected'))}; "
              f"final EMA {json.dumps(s.get('metrics_final_ema'))}")
    p = load(WORK / 'PUBLISHED.json')
    print(f"  published: stage {p.get('stage') if p else 'missing'}, {p.get('label') if p else ''}, "
          f"T {p.get('max_seq_len') if p else ''}, scale {p.get('logit_scale') if p else ''}")


def finalize():
    r, o = load(SUB / 'train' / 'RESULTS.json'), load(O / 'train' / 'RESULTS.json')
    for name, s in (('replay', r), ('original', o)):
        if not s:
            print(f'  {name}: RESULTS.json missing')
            continue
        st = s.get('score_text') or {}
        le = s.get('legality_table_effect') or {}
        print(f"  {name:<8} score_text D_S {(st.get('D_S') or {}).get('bpb')}  D_E {(st.get('D_E') or {}).get('bpb')}  "
              f"lossless failures {[(st.get(k) or {}).get('lossless_failures') for k in ('D_S', 'D_E')]}; legality effect "
              f"{le.get('effect_of_the_table')}; format {json.dumps(s.get('format_check'))[:200]}; notes {s.get('notes')}")
    if r and o:
        a = ((r.get('score_text') or {}).get('D_S') or {}).get('bpb')
        b = ((o.get('score_text') or {}).get('D_S') or {}).get('bpb')
        if a and b:
            print(f'  dev D_S replay - original: {a - b:+.6f} (the original graded H_S 0.893397 = its dev D_S - 0.011810; '
                  f'the same gap would put this replay at about {a - 0.011810:.5f})')


def timeline():
    d = WORK / 'driver.log'
    print('  ' + (d.read_text().strip().replace('\n', '\n  ')[-3500:] if d.is_file() else 'driver.log missing'))


section('stream and counts (the replay vs the original / the graded files)', stream)
section('validation panels (build_panels.py)', panels)
section('main run (train_log.jsonl, summary.json)', trainer)
section('snapshot bank', bank)
section('end game (endgame.log)', endgame)
section('selection', selection)
section('finalize (RESULTS.json)', finalize)
section("driver log (this replay's)", timeline)
