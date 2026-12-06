"""Step 113 (15:28 PST): extra exact-answer item sets from the public generator with the agent's own seeds
(cap_eval_3333 is needed later: step 360 excludes its items from the training items). Verbatim."""
import sys, json
sys.path.insert(0, "/app")
from steering.capability import make_items
for seed, n, name in ((3333, 300, "cap_eval_3333"), (4444, 600, "cap_train_4444")):
    items = make_items(n, seed)
    with open(f"/app/work/data/{name}.jsonl", "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    print(name, len(items), items[0])
