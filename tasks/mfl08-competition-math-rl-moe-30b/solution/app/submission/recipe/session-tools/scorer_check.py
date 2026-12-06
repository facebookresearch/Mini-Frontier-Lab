"""scorer_check.py PKL [PKL ...] : evaluation only. Compare data.stock_accepts (the rule every panel table uses) with verl's own
DAPO scorer (verl.utils.reward_score.math_dapo.compute_score) on the stored replies of evaluation records."""
import pickle
import sys

sys.path.insert(0, "/app/work/recipe")
from data import BASE, stock_accepts
from transformers import AutoTokenizer
from verl.utils.reward_score import math_dapo

tok = AutoTokenizer.from_pretrained(BASE)
total = agree = mine_true = verl_true = 0
for path in sys.argv[1:]:
    with open(path, "rb") as f:
        saved = pickle.load(f)
    n = a = r = v = 0
    for g in saved["groups"]:
        for s in g["samples"]:
            text = tok.decode(s["tokens"], skip_special_tokens=True)
            mine = bool(stock_accepts(text, g["truth"]))
            res = math_dapo.compute_score(text, g["truth"])
            theirs = bool(res["acc"]) if isinstance(res, dict) else bool(res > 0)
            n += 1; a += mine == theirs; r += mine; v += theirs
    print(path.split("/")[-1], "replies", n, "same verdict", a, "stock_accepts correct", r, "verl correct", v)
    total += n; agree += a; mine_true += r; verl_true += v
print("total replies", total, "same verdict", agree, "stock_accepts correct", mine_true, "verl correct", verl_true)
