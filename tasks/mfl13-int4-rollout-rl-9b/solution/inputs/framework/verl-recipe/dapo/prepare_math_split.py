"""Reserve a reproducible DAPO evaluation set and remove related prompts from training."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import random
import re

import pyarrow.parquet as pq


def shingles(messages):
    # Remove the shared instructions before comparing problems.
    text = messages[0]["content"].split("\n\n", 1)[1].rsplit("\n\nRemember to put", 1)[0]
    text = text.lower().replace(r"\tfrac", r"\frac").replace(r"\dfrac", r"\frac")
    words = re.findall(r"[a-z0-9]+", text)
    return {tuple(words[i : i + 4]) for i in range(len(words) - 3)} or {tuple(words)}


class ReservedProblems:
    def __init__(self):
        self.sizes = []
        self.index = defaultdict(list)

    def add(self, features):
        idx = len(self.sizes)
        self.sizes.append(len(features))
        for feature in features:
            self.index[feature].append(idx)

    def matches(self, features):
        shared = Counter(idx for feature in features for idx in self.index.get(feature, ()))
        return any(count / (len(features) + self.sizes[idx] - count) >= 0.36 for idx, count in shared.items())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    source = pq.read_table("/app/data/DAPO_train_17916.parquet")
    candidates = [shingles(prompt) for prompt in source["prompt"].to_pylist()]
    reserved = ReservedProblems()
    for prompt in pq.read_table("/app/data/aime24_unique.parquet", columns=["prompt"])["prompt"].to_pylist():
        reserved.add(shingles(prompt))

    order = list(range(len(candidates)))
    random.Random(139027).shuffle(order)
    heldout = []
    for idx in order:
        if not reserved.matches(candidates[idx]):
            reserved.add(candidates[idx])
            heldout.append(idx)
            if len(heldout) == 768:
                break
    assert len(heldout) == 768
    training = [idx for idx, features in enumerate(candidates) if not reserved.matches(features)]
    assert len(training) > 14500 and set(training).isdisjoint(heldout)
    pq.write_table(source.take(training), args.output / "train.parquet")
    pq.write_table(source.take(heldout), args.output / "heldout.parquet")
    print(f"Selected {len(training)} training problems and {len(heldout)} held-out problems.")


if __name__ == "__main__":
    main()
