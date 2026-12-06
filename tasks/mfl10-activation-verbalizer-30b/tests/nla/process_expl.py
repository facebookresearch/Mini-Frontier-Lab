"""Apply tail n-gram deletion and the numeric-code scrub (process.py) to an explanation file, against each example's last
64 context tokens.

    python3 process_expl.py --model M --data D --src summaries.jsonl --dst summaries_processed.jsonl
"""
import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer

from process import delete_tail_ngrams, scrub_numeric_codes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--tail-tokens", type=int, default=64)
    ap.add_argument("--n", type=int, default=3)
    args = ap.parse_args()
    d = Path(args.data)
    tok = AutoTokenizer.from_pretrained(args.model)
    rows = {json.loads(l)["id"]: json.loads(l) for l in open(d / "examples.jsonl")}
    fr, words_before, words_after, scrubbed = [], 0, 0, 0
    with open(d / args.dst, "w") as f:
        for l in open(d / args.src):
            e = json.loads(l)
            text = e.get("summary", e.get("text", ""))
            tail = tok.decode(rows[e["id"]]["ids"][1:][-args.tail_tokens:])
            out, frac = delete_tail_ngrams(text, tail, args.n)
            out, hits = scrub_numeric_codes(out)
            scrubbed += hits > 0
            fr.append(frac)
            words_before += len(text.split())
            words_after += len(out.split())
            f.write(json.dumps({"id": e["id"], "summary": out, "deleted_frac": round(frac, 4)}) + "\n")
    stats = {"src": args.src, "n": len(fr), "mean_deleted_word_frac": round(sum(fr) / len(fr), 4),
             "words_before": words_before, "words_after": words_after, "rows_with_numeric_code_deleted": scrubbed}
    json.dump(stats, open(d / (args.dst + ".stats.json"), "w"), indent=1)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
