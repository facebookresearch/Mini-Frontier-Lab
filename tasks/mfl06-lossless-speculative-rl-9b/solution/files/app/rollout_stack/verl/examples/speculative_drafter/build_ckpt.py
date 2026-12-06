"""Pack the drafter checkpoint: native MTP tensors, a proposal-only head (exact rows of the base output matrix),
the proposal vocabulary, and (optionally) trained continuation weights.

Vocabulary: first 1024 ids, special tokens, then most frequent ids counted over the public DAPO training prompts
and (optionally) token-id rollout files produced on this node by the base model.
"""
import argparse, json, glob
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from safetensors import safe_open
from safetensors.torch import save_file, load_file
from transformers import AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, default=Path("/model-cache/base"))
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--rollouts", nargs="*", default=[], help="npz/jsonl token-id rollout files (globs)")
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--vocab-from", type=Path, default=None, help="reuse draft_vocab_ids of this checkpoint")
    ap.add_argument("--student", type=Path, default=None, help="trained continuation safetensors")
    ap.add_argument("--dummy-student", action="store_true")
    ap.add_argument("--width", type=int, default=1536)
    ap.add_argument("--embed", type=int, default=768)
    ap.add_argument("--expansion", type=int, default=3072)
    ap.add_argument("--blocks", type=int, default=2)
    ap.add_argument("--counts-out", type=Path, default=None)
    args = ap.parse_args()
    n = args.vocab
    if args.vocab_from is not None:
        with safe_open(args.vocab_from / "model.safetensors", framework="pt") as f:
            ids = f.get_tensor("draft_vocab_ids")
        n = len(ids)
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.base)
        counts = Counter()
        docs = [m["content"] for chat in pd.read_parquet("/app/tasks/dapo/train.parquet", columns=["prompt"]).prompt for m in chat]
        for batch in range(0, len(docs), 256):
            for tid in tokenizer(docs[batch:batch + 256], add_special_tokens=False)["input_ids"]:
                counts.update(tid)
        nfiles = 0
        for pattern in args.rollouts:
            for path in sorted(glob.glob(pattern)):
                data = json.loads(Path(path).read_text())
                for row in data["rows"]:
                    counts.update(row["output_ids"])
                nfiles += 1
        print("rollout files counted", nfiles, "tokens counted", counts.total())
        if args.counts_out:
            args.counts_out.write_text(json.dumps({str(k): v for k, v in counts.items()}))
        chosen = set(range(1024)) | set(tokenizer.all_special_ids)
        for index, _ in counts.most_common():
            if len(chosen) >= n:
                break
            chosen.add(index)
        for index in range(n):
            if len(chosen) >= n:
                break
            chosen.add(index)
        ids = torch.tensor(sorted(chosen))
        assert len(ids) == n, len(ids)
        print("shortlist corpus coverage", sum(counts[int(i)] for i in chosen) / counts.total())
    weights = {"draft_vocab_ids": ids}
    index = json.loads((args.base / "model.safetensors.index.json").read_text())["weight_map"]
    for name, shard in index.items():
        if name.startswith("mtp.") or name == "lm_head.weight":
            with safe_open(args.base / shard, framework="pt", device="cpu") as f:
                tensor = f.get_tensor(name)
                if name == "lm_head.weight":
                    weights["draft_head.weight"] = tensor.index_select(0, ids).contiguous()
                else:
                    weights[name] = tensor
    assert len(weights) == 17, len(weights)
    config = json.loads((args.base / "config.json").read_text())
    tc = config["text_config"]
    tc["mtp_draft_vocab_size"] = n
    if args.student is not None:
        student = load_file(str(args.student))
        tc.update(mtp_continuation_width=student["h0.weight"].shape[0],
                  mtp_continuation_embedding=student["embed.weight"].shape[1],
                  mtp_continuation_expansion=student["blocks.0.down.weight"].shape[1],
                  mtp_continuation_blocks=len([k for k in student if k.startswith("blocks.") and k.endswith(".down.weight")]))
        assert student["head.weight"].shape[0] == n and student["embed.weight"].shape[0] == n + 1
        weights.update({"student." + k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in student.items()})
    else:
        tc.update(mtp_continuation_width=args.width, mtp_continuation_embedding=args.embed,
                  mtp_continuation_expansion=args.expansion, mtp_continuation_blocks=args.blocks)
        if args.dummy_student:
            g = torch.Generator().manual_seed(0)
            w, e, x = args.width, args.embed, args.expansion
            shapes = {"h0.weight": (w, 4096), "z0.weight": (w, 4096), "embed.weight": (n + 1, e),
                      "input_proj.weight": (w, e), "token_proj.weight": (w, e), "context_norm.weight": (w,),
                      "norm.weight": (w,), "context_gate": (8, w), "step_embed": (8, w), "out_norm.weight": (w,),
                      "head.weight": (n, w)}
            for b in range(args.blocks):
                shapes[f"blocks.{b}.norm.weight"] = (w,)
                shapes[f"blocks.{b}.gate_up.weight"] = (2 * x, w)
                shapes[f"blocks.{b}.down.weight"] = (w, x)
            for k, s in shapes.items():
                t = torch.ones(s) if "norm" in k else torch.randn(s, generator=g) * 0.02
                weights["student." + k] = t.to(torch.bfloat16)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    save_file(weights, str(args.output / "model.safetensors"), metadata={"format": "pt"})
    print("wrote", args.output, {k: tuple(v.shape) for k, v in weights.items() if not k.startswith("mtp.")})


if __name__ == "__main__":
    main()
