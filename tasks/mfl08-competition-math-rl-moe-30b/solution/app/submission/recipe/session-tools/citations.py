"""citations.py OUT.json -- per replica: rounds read, groups in which a sampled reply cites a contest by name (trainer.CONTEST_CITATION).
Such a group is dropped from that round's update and its row from later rounds (trainer.exclude_citations)."""
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, "/app/work/recipe")
TOK = None


def one(path):
    global TOK
    if TOK is None:
        from transformers import AutoTokenizer
        from data import BASE
        TOK = AutoTokenizer.from_pretrained(BASE)
    from trainer import CONTEST_CITATION
    batch = pickle.loads(Path(path).read_bytes())
    rows, replies = [], 0
    for g in batch["groups"]:
        n = sum(bool(CONTEST_CITATION.search(TOK.decode(s["tokens"], skip_special_tokens=True))) for s in g["samples"])
        if n:
            rows.append(int(g["row"])); replies += n
    return path, len(batch["groups"]), rows, replies


if __name__ == "__main__":
    out = {}
    with ProcessPoolExecutor(10) as ex:
        for r in "abc":
            files = sorted(str(p) for p in Path(f"/app/work/run-{r}/rollouts").glob("rl-*.pkl"))
            done = int(json.loads(Path(f"/app/work/run-{r}/rounds.jsonl").read_text().strip().splitlines()[-1])["round"])
            files = [f for f in files if int(Path(f).stem.split("-")[1]) <= done]
            res = list(ex.map(one, files))
            rows = sorted({x for _, _, rs, _ in res for x in rs})
            out[f"replica_{r}"] = {"rounds_read": len(res), "groups": sum(n for _, n, _, _ in res), "groups_with_a_citation": sum(len(rs) for _, _, rs, _ in res),
                                   "replies_with_a_citation": sum(k for _, _, _, k in res), "rows": rows}
            print(r, {k: v for k, v in out[f"replica_{r}"].items() if k != "rows"}, flush=True)
    Path(sys.argv[1]).write_text(json.dumps(out)+"\n")
