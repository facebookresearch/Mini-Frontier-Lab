"""Row order of a further RL replica: the same 2,304 warm-start rows, then the other eligible rows in another order.

    python3 replica.py RUN_A/order.json RUN_B/order.json reverse        (replica B: the reverse of replica A's order)
    python3 replica.py RUN_A/order.json RUN_C/order.json shuffle:SEED   (replica C: a seeded permutation)

All replicas start from the same warm-start actor. Replica B walks the eligible rows from the other end, so that at any
round A and B have trained on disjoint RL prompts until they meet in the middle (round 71 of 142); replica C walks them
in an independent random order."""
import json
import sys
from pathlib import Path

import numpy as np

WARM_ROWS = 2304

if __name__ == "__main__":
    source, dest = map(Path, sys.argv[1:3])
    mode = sys.argv[3] if len(sys.argv) > 3 else "reverse"
    order = json.loads(source.read_text())
    rows = order["order"]
    rest = rows[WARM_ROWS:]
    if mode == "reverse":
        rest = rest[::-1]
        note = "the remaining eligible rows in the reverse of replica A's order"
    else:
        seed = int(mode.split(":")[1])
        rest = [rest[i] for i in np.random.default_rng(seed).permutation(len(rest))]
        note = f"the remaining eligible rows in a random order (numpy default_rng({seed}).permutation)"
    order["order"] = rows[:WARM_ROWS] + rest
    order["note"] = "the 2,304 warm-start rows first, then " + note
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(order) + "\n")
