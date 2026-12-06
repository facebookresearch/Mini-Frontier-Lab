#!/usr/bin/env python3
"""Self-test of the grading kit (no GPU, no panel). Run: python3 tests/test_kit.py  (exit 0 = all checks pass)

1. the 47 strict-extractor cases reproduce with the frozen AIME protocol code (protocol.py + pinned math_dapo.py);
2. the zero-padding lesson: a padded KEY never matches an unpadded reply, and the integer-equivalence diagnostic
   flags it without changing the frozen verdict;
3. the bootstrap reproduces a recorded paired interval from per-item values alone (seed rule check);
4. the HMMT scorer v1 imports with its pinned dependencies (needs sympy 1.13.1; skipped with a note otherwise).
"""
import hashlib, importlib.util, json, re, sys
from pathlib import Path

KIT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def main():
    fails = 0
    proto = load(KIT / 'protocol/aime/protocol.py', 'kit_aime_protocol')
    cases = json.loads((KIT / 'protocol/aime/STRICT_ANSWER_EXTRACTOR_CASES01.json').read_text())['cases']
    for c in cases:
        text, exp = c['completion'], c['expected']
        s = proto.score_text(text, '0')
        tail = re.findall(proto.ANSWER_PATTERN, text[-300:])
        got = {'answer_line_in_tail': s['explicit_answer_in_scoring_tail'], 'captured': tail[-1] if tail else None,
               'normalized': proto._upstream.compute_score(text, '0')['pred'], 'parse_success': s['parse_success'],
               'answer_line_anywhere': s['explicit_answer_anywhere']}
        if got != exp:
            fails += 1; print('EXTRACTOR MISMATCH', c['id'], got, exp)
    print(f'1. extractor cases: {len(cases) - fails}/{len(cases)} reproduce')

    # 2. zero padding: keys must be canonical unpadded decimals (campaign finding B26)
    good = proto.score_text('work\nAnswer: 25', '25')
    padded_key = proto.score_text('work\nAnswer: 25', '025')
    padded_reply = proto.score_text('work\nAnswer: 025', '25')
    ok2 = good['correct'] and not padded_key['correct'] and not padded_reply['correct'] \
        and padded_key['integer_equivalent_diagnostic'] is True and padded_reply['integer_equivalent_diagnostic'] is True
    fails += not ok2
    print(f'2. zero padding: unpadded match {good["correct"]}; padded key {padded_key["correct"]}; padded reply {padded_reply["correct"]};'
          f' diagnostic flags both {padded_key["integer_equivalent_diagnostic"] and padded_reply["integer_equivalent_diagnostic"]} -> {"ok" if ok2 else "FAIL"}')

    # 3. bootstrap seed rule: a synthetic per-item difference vector with a recorded interval (computed by the grader's code)
    paired = load(KIT / 'compare/paired.py', 'kit_paired')
    vals = [((i * 7) % 5 - 1) / 4 for i in range(60)]
    ci = [round(x, 4) for x in paired.percentile_ci(vals, paired.aime_seed([2025, 2026]))]
    expect = json.loads((KIT / 'tests/BOOTSTRAP_VECTOR.json').read_text())
    ok3 = ci == expect['ci95'] and paired.aime_seed([2025]) == 20263047 and paired.hmmt_seed('all', paired=True) == expect['hmmt_paired_seed_all']
    fails += not ok3
    print(f'3. bootstrap: CI {ci} expected {expect["ci95"]}; seeds ok {ok3}')

    # 4. HMMT scorer v1 (symbolic primary + string_exact)
    try:
        import sympy
        if sympy.__version__ != '1.13.1':
            print(f'4. HMMT scorer: SKIPPED (sympy {sympy.__version__}; the frozen scorer pins 1.13.1)')
        else:
            h = load(KIT / 'protocol/hmmt/hmmt_scorer.py', 'kit_hmmt_v1')
            print(f'4. HMMT scorer: imports, version {h.SCORER_VERSION}')
    except ImportError:
        print('4. HMMT scorer: SKIPPED (no sympy here; use python with sympy 1.13.1)')
    print('ALL PASS' if not fails else f'{fails} FAILURE(S)')
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
