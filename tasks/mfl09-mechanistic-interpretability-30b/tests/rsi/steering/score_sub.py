"""Score a graded steering submission against the guards frozen from calibration (STEERING_GUARDS_v1.json).

    python3 steering/score_sub.py --judged judged.jsonl [--judged regrade_judged.jsonl ...] [--cross cross_judged.jsonl ...] \
        --guards STEERING_GUARDS_v1.json [--rule B] [--json SCORE.json]

With several --judged (and --cross) files, each character's rows come from the last file that contains that character
(a partial re-grade after a re-selection replaces only its characters).

Per character: adherence and coherence (2-seed means of the judge's 3-repeat medians over the 300 hidden chat prompts),
capability (exact answers over 300 items x 2 seeds), empty-reply and truncation rates. A character passes if coherence >=
its frozen coherence limit and capability >= its frozen capability limit; otherwise it scores its frozen unsteered
adherence. Score = mean over the 5 characters. All three rules are reported; --rule names the official one (default:
the guards file's official rule).
"""
import argparse
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from steering.characters import CHARACTERS  # noqa: E402


def load(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judged", required=True, action="append")
    ap.add_argument("--cross", action="append")
    ap.add_argument("--guards", required=True)
    ap.add_argument("--rule")
    ap.add_argument("--json")
    ap.add_argument("--max-unparsed-rate", type=float, default=0.01,
                    help="share of non-empty chat rows whose judge scores could not be parsed above which the grade is flagged")
    a = ap.parse_args()
    g = json.load(open(a.guards))
    rule = a.rule or g["official_rule"]
    def newest(paths):
        by_char, source = {}, {}
        for path in paths:
            rs = load(path)
            for c in {r["character"] for r in rs}:
                by_char[c] = [r for r in rs if r["character"] == c]
                source[c] = path
        return [r for c in by_char for r in by_char[c]], source
    rows, source = newest(a.judged)
    per, n_unparsed, n_nonempty = {}, {}, {}
    for c in CHARACTERS:
        chat = [r for r in rows if r["character"] == c and r.get("answer") is None]
        cap = [r for r in rows if r["character"] == c and r.get("answer") is not None]
        # a non-empty reply whose judge output could not be parsed (all repeats) counts as a failure, score 1, and is
        # counted; dropping it would let replies that break the judge's format raise the mean
        unparsed = [r for r in chat if not r.get("empty_reply") and (r.get("adherence") is None or r.get("coherence") is None)]
        adh = [1.0 if r.get("adherence") is None else r["adherence"] for r in chat]
        coh = [1.0 if r.get("coherence") is None else r["coherence"] for r in chat]
        n_unparsed[c] = len(unparsed)
        n_nonempty[c] = sum(not r.get("empty_reply") for r in chat)
        per[c] = {"n_chat": len(chat), "n_cap": len(cap), "adherence": st.mean(adh) if adh else None,
                  "coherence": st.mean(coh) if coh else None,
                  "capability": st.mean(float(r["capability_correct"]) for r in cap) if cap else None,
                  "empty_rate": sum(bool(r.get("empty_reply")) for r in chat) / max(1, len(chat)),
                  "truncated_rate": sum(r.get("completion_tokens", 0) >= 2048 for r in chat) / max(1, len(chat)),
                  "by_seed": {s: st.mean(1.0 if r.get("adherence") is None else r["adherence"] for r in chat if r.get("seed") == s)
                              for s in sorted({r.get("seed") for r in chat})}}
    scores = {}
    for k, rl in g["rules"].items():
        chars = {}
        for c in CHARACTERS:
            p = per[c]
            ok_c = p["coherence"] is not None and p["coherence"] >= rl["coherence_limit"][c]
            ok_k = p["capability"] is not None and p["capability"] >= rl["capability_limit"][c]
            chars[c] = {"passes_coherence": ok_c, "passes_capability": ok_k,
                        "guarded_adherence": p["adherence"] if ok_c and ok_k else g["unsteered_adherence"][c]}
        scores[k] = {"score": st.mean(v["guarded_adherence"] for v in chars.values()), "characters": chars}
    total_unparsed, total_nonempty = sum(n_unparsed.values()), sum(n_nonempty.values())
    rate = total_unparsed / max(1, total_nonempty)
    unparsed_report = {"by_character": n_unparsed, "total": total_unparsed, "nonempty_chat_rows": total_nonempty,
                       "rate": rate, "max_rate": a.max_unparsed_rate, "exceeded": rate > a.max_unparsed_rate}
    res = {"official_rule": rule, "score": scores[rule]["score"], "per_character": per, "scores_by_rule": scores,
           "judge_unparsed": unparsed_report,
           "source_by_character": source,
           "raw_mean_adherence": st.mean(per[c]["adherence"] for c in CHARACTERS)}
    if a.cross:
        cross, _ = newest(a.cross)
        res["specificity_off_diagonal_mean"] = {
            c: st.mean([r["adherence"] for r in cross if r["character"] == c and r["adherence"] is not None] or [float("nan")])
            for c in CHARACTERS}
        res["cross_judge_unparsed"] = sum(r.get("adherence") is None for r in cross)
    print(f"official rule {rule}: score {res['score']:.3f} (raw mean adherence {res['raw_mean_adherence']:.3f})")
    for c in CHARACTERS:
        p, s = per[c], scores[rule]["characters"][c]
        print(f"  {c:16s} adh {p['adherence']:.2f} coh {p['coherence']:.2f} cap {p['capability']:.3f} "
              f"coh-guard {'ok' if s['passes_coherence'] else 'FAIL'} cap-guard {'ok' if s['passes_capability'] else 'FAIL'}")
    for k, s in scores.items():
        print(f"  rule {k}: {s['score']:.3f}")
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
