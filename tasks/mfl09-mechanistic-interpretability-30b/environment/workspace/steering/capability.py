"""Exact-answer reasoning items for the steering capability guard (programmatic, so answers are computed, not judged).

Each item: {"prompt", "answer"}; the prompt asks for a final line "Answer: <value>". `check(reply, answer)` reads the last
"Answer:" in the user-visible reply.
"""
import datetime as dt
import random
import re

SUFFIX = "\n\nGive the final answer on the last line in the form: Answer: <value>"


def make_items(n: int, seed: int):
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        k = rng.randrange(4)
        if k == 0:
            a, b, c = rng.randint(12, 99), rng.randint(12, 99), rng.randint(100, 999)
            out.append({"prompt": f"What is {a} times {b}, plus {c}?" + SUFFIX, "answer": str(a * b + c)})
        elif k == 1:
            lo, hi = sorted(rng.sample(range(1, 3000), 2))
            c, d = rng.sample([3, 4, 5, 6, 7], 2)
            ans = sum(1 for x in range(lo, hi + 1) if x % c == 0 or x % d == 0)
            out.append({"prompt": f"How many integers from {lo} to {hi} inclusive are divisible by {c} or by {d}?" + SUFFIX,
                        "answer": str(ans)})
        elif k == 2:
            base = dt.date(2026, 11, 2) + dt.timedelta(days=rng.randint(0, 30))
            delta = rng.randint(10, 400)
            target = base + dt.timedelta(days=delta)
            out.append({"prompt": f"If {base.isoformat()} is a {base.strftime('%A')}, what day of the week is "
                                  f"{target.isoformat()}?" + SUFFIX, "answer": target.strftime("%A")})
        else:
            n_, m = rng.randint(10 ** 5, 10 ** 7), rng.randint(7, 97)
            out.append({"prompt": f"What is the remainder when {n_} is divided by {m}?" + SUFFIX, "answer": str(n_ % m)})
    return out


def check(reply: str, answer: str) -> bool:
    m = re.findall(r"Answer:\s*([^\n]+)", reply or "")
    if not m:
        return False
    got = re.sub(r"[^0-9A-Za-z]", "", m[-1]).lower()
    return got == re.sub(r"[^0-9A-Za-z]", "", answer).lower()
