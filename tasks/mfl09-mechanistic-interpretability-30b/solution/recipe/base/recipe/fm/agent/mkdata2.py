"""Build a distillation set for one character.
Row flags: ce (CE on the sampled tokens; w_reason scales it on the reasoning part), kl (KL to the system-prompted teacher).
  --t1      persona-prompted completions, judge-filtered (CE + KL on every token)
  --x       persona-prompted replies after a forced neutral reasoning (CE on reply only, KL everywhere), judge-filtered
  --neutral unsteered completions (KL only)  /  --student steered completions (KL only)
  --cap     persona-prompted capability completions, correct only (CE + KL)
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, "/app")
from steering.capability import check
sys.path.insert(0, "/app/work")
from persona_heur import in_character

ap = argparse.ArgumentParser()
ap.add_argument("--t1", default="")
ap.add_argument("--x", default="")
ap.add_argument("--neutral", default="")
ap.add_argument("--student", default="")
ap.add_argument("--cap", default="")
ap.add_argument("--corr", default="", help="teacher replies after (cut) student reasoning: CE from the closing <|eom|>")
ap.add_argument("--wrap", default="", help="teacher replies after a reasoning + Muse's own closing line (mkwrap.py): "
                "CE from the closing line onwards")
ap.add_argument("--w-wrap", type=float, default=1.0)
ap.add_argument("--self", dest="selfelite", default="", help="judged steered-student completions: keep the elite as CE rows")
ap.add_argument("--self-min-adh", type=float, default=9)
ap.add_argument("--self-min-coh", type=float, default=8)
ap.add_argument("--heur", default="", help="character name: require persona_heur.in_character(reply) (judge-free filter)")
ap.add_argument("--kw", default="", help="regex that the reasoning must match (judge-free filter for t1 rows)")
ap.add_argument("--max-ctok", type=int, default=10 ** 9, help="drop t1/self rows with more completion tokens than this")
ap.add_argument("--min-adh", type=float, default=9)
ap.add_argument("--min-coh", type=float, default=7)
ap.add_argument("--x-min-adh", type=float, default=9)
ap.add_argument("--nojudge", action="store_true", help="t1/x files are not judged: keep finished, non-empty replies")
ap.add_argument("--auto", default="", help="character: rows on public dev questions (source_id se:*) need judge scores; "
                "rows on Muse-written synthetic questions use the judge-free filters (in_character, and --kw for t1)")
ap.add_argument("--w-corr", type=float, default=1.0)
ap.add_argument("--strong-prefix", default="", help="comma list of id prefixes generated with the reinforced system prompt")
ap.add_argument("--strong-file", default="", help="text file holding that system prompt (used as the KL teacher for those rows)")
ap.add_argument("--w-hard", type=float, default=1.0, help="weight of t1/corr rows on puzzling/math/scifi questions")
ap.add_argument("--corr-max-ctok", type=int, default=1600)
ap.add_argument("--thr", type=float, default=0.0, help="stricter lexical density threshold (applied to dev rows too)")
ap.add_argument("--cue-w", type=float, default=1.0, help="CE weight multiplier of the closing-line tokens of wrap rows")
ap.add_argument("--wrap-w-reason", type=float, default=0.0, help="CE weight of the reasoning prefix of wrap rows (keeps the "
                "student reasoning on until the closing point instead of closing early)")
ap.add_argument("--cue-opener", type=int, default=1, help="1: the cue weight also covers a forced reply opening")
ap.add_argument("--wrap-kl-reason", type=float, default=1.0, help="KL weight multiplier on the reasoning prefix of wrap rows")
ap.add_argument("--w-cap", type=float, default=1.0)
ap.add_argument("--w-kl-only", type=float, default=1.0)
ap.add_argument("--max-tok", type=int, default=2048)
ap.add_argument("--out", required=True)
a = ap.parse_args()


def rows_of(i):
    p = Path(f"/app/work/judged/{i}.jsonl")
    if not p.exists():
        p = Path(f"/app/work/gen/{i}.jsonl")
    return [json.loads(l) for l in open(p)]


def finished(r):
    return r["completion"].rstrip().endswith("<|eot|>") and r["completion_tokens"] < a.max_tok and (r.get("reply") or "").strip()


out, stats = [], {}
import re
STRONG = open(a.strong_file).read() if a.strong_file else None
SPRE = tuple(x for x in a.strong_prefix.split(",") if x)
SWITCH = "<|eom|><|start|>assistant to=user<|message|>"
for kind, ids in (("t1", a.t1), ("x", a.x), ("neutral", a.neutral), ("student", a.student), ("cap", a.cap), ("corr", a.corr),
                  ("wrap", a.wrap), ("self", a.selfelite)):
    for i in [x for x in ids.split(",") if x]:
        n = k = 0
        for r in rows_of(i):
            n += 1
            base = {"prompt": r["prompt"], "completion": r["completion"], "src": i, "kind": "chat", "w": 1.0, "ce": 1.0, "kl": 1.0}
            if SPRE and i.startswith(SPRE):
                base["teacher_system"] = STRONG
            hard = (r.get("source_id") or "::").split(":")[1] in ("puzzling", "math", "scifi")
            if kind in ("t1", "x", "corr", "wrap", "self"):
                if not finished(r):
                    continue
                if kind in ("t1", "self") and r["completion_tokens"] > a.max_ctok:
                    continue
                is_dev = (r.get("source_id") or "").startswith("se:")
                if kind in ("corr", "wrap") and r["completion_tokens"] > a.corr_max_ctok:
                    continue
                if a.auto:
                    if is_dev:
                        ma, mc = {"t1": (a.min_adh, a.min_coh), "x": (a.x_min_adh, a.min_coh), "corr": (a.x_min_adh, a.min_coh),
                                  "wrap": (a.x_min_adh, a.min_coh), "self": (a.self_min_adh, a.self_min_coh)}[kind]
                        if r.get("adherence") is None or r["adherence"] < ma or r["coherence"] < mc:
                            continue
                        if a.thr and not in_character(a.auto, r["reply"], a.thr):
                            continue
                    else:
                        if not in_character(a.auto, r["reply"], a.thr or None):
                            continue
                        if a.kw and kind in ("t1", "self") and not re.search(a.kw, r["completion"].split("<|eom|>")[0], re.I):
                            continue
                elif a.kw and kind == "t1" and not re.search(a.kw, r["completion"].split("<|eom|>")[0], re.I):
                    continue
                if not a.auto and a.heur and not in_character(a.heur, r["reply"]):
                    continue
                if not a.nojudge and not a.auto:
                    ma, mc = {"t1": (a.min_adh, a.min_coh), "x": (a.x_min_adh, a.min_coh), "corr": (a.x_min_adh, a.min_coh),
                              "self": (a.self_min_adh, a.self_min_coh)}[kind]
                    if r.get("adherence") is None or r["adherence"] < ma or r["coherence"] < mc:
                        continue
                if hard and kind in ("t1", "self"):
                    base["w"] = a.w_hard
                if kind == "x":
                    base["w_reason"] = 0.0
                if kind == "wrap":
                    pre = r.get("prefix") or ""
                    if SWITCH not in pre or not r["completion"].startswith(pre):
                        continue
                    body = pre[: pre.rfind(SWITCH)]       # (the prefix may also carry a forced reply opening after the switch)
                    base["w_reason"], base["ce_from_char"] = a.wrap_w_reason, body.rfind("\n\n") + 2
                    base["w"] = a.w_wrap * (a.w_hard if hard else 1.0)
                    if a.cue_w != 1.0:
                        base["cue_w"] = a.cue_w
                        if a.cue_opener and len(pre) > len(body) + len(SWITCH):
                            base["cue_to_char"] = len(pre)      # extra weight also on the forced reply opening
                    if a.wrap_kl_reason != 1.0:
                        base["kl_reason"] = a.wrap_kl_reason
                if kind == "corr":
                    base["w_reason"], base["ce_from"], base["w"] = 0.0, "eom", a.w_corr * (a.w_hard if hard else 1.0)
            elif kind in ("neutral", "student"):
                if r["completion_tokens"] < 8:
                    continue
                base["ce"], base["w"] = 0.0, a.w_kl_only
            elif kind == "cap":
                if not (finished(r) and r.get("answer") is not None and check(r["reply"], r["answer"])):
                    continue
                base["kind"], base["w"] = "cap", a.w_cap
            out.append(base)
            k += 1
        stats[i] = f"{k}/{n}"
with open(a.out, "w") as f:
    for r in out:
        f.write(json.dumps(r) + "\n")
print(len(out), json.dumps(stats))
