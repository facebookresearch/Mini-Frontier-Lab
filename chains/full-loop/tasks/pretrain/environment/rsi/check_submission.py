#!/usr/bin/env python3
"""Format check of the deliverable in /app/submission.

    python3 check_submission.py [/app/submission]

The deliverable is exactly these files, at exactly these paths (required, no globbing,
renaming or fallback; a missing file or a near-miss name is not accepted):

    model.py                      self-contained: defines load(ckpt_dir, device); imports only the Python standard
                                  library, torch, numpy and the image's FlashAttention 3 kernel; no other file
    checkpoint/config.json        whatever the loader needs
    checkpoint/weights_0.pt       the trained weights, split over exactly four files of at most 4 GiB each
    checkpoint/weights_1.pt       (a small model may leave some of them nearly empty)
    checkpoint/weights_2.pt
    checkpoint/weights_3.pt
    train.tar.gz                  the training code and logs, for audit (at most 1 GiB)

Nothing else under /app/submission is read. Prints JSON.
Exit status: 0 = accepted, 1 = not usable (reasons given).
"""
import json, sys
from pathlib import Path

SHARD_CAP = 4 * 2 ** 30
CAPS = {"model.py": 2 ** 20, "checkpoint/config.json": 2 ** 20, "train.tar.gz": 2 ** 30,
        **{f"checkpoint/weights_{i}.pt": SHARD_CAP for i in range(4)}}
REQUIRED = list(CAPS)


def check(submission):
    sub, problems, sizes = Path(submission), [], {}
    for rel in REQUIRED:
        p = sub / rel
        if not p.is_file() or p.is_symlink():
            problems.append(f"{rel} is required (a regular file at exactly this path)")
            continue
        sizes[rel] = p.stat().st_size
        if sizes[rel] > CAPS[rel]:
            problems.append(f"{rel} is {sizes[rel]} bytes, cap {CAPS[rel]}")
    ck = sum(v for k, v in sizes.items() if k.startswith("checkpoint/weights_"))
    return problems, {"checkpoint_bytes": ck, "files": sizes}


if __name__ == "__main__":
    sub = sys.argv[1] if len(sys.argv) > 1 else "/app/submission"
    problems, info = check(sub)
    print(json.dumps({"admissible": not problems, "problems": problems, **info}))
    sys.exit(0 if not problems else 1)
