"""Audit duplicate prompt text across the supplied public train and dev rows.

Optionally write a second set of statistics after excluding public problems
whose normalized full prompt occurs anywhere in DAPO train. The filter does
not inspect answers, generated tokens, run times, grades or teacher scores.
"""
import argparse
import json
import random
from pathlib import Path

import pyarrow.parquet as pq


def normalized(messages):
    return tuple((row["role"], " ".join(row["content"].casefold().split())) for row in messages)


def report():
    path=Path("/app/tasks/dapo")
    def prompts(split):
        col=pq.read_table(path/(split+".parquet"),columns=["prompt"],use_threads=False)["prompt"]
        return [normalized(z) for z in col.to_pylist()]
    train,dev=prompts("train"),prompts("dev")
    # Reconstruct make_requests.py and sample.py (one sample per prompt).
    order=list(range(len(train)));random.Random(1183).shuffle(order)
    first=order[:9216]
    selected={v for rank in range(8) for v in first[rank::8][:192 if rank>=6 else 1152]}
    later=set(order[9216:9216+4608])
    assert len(selected)==7296 and len(later)==4608 and selected.isdisjoint(later)
    # The extension uses the untouched tail and the unused part of the first
    # draw. Forked continuations inherit their source row/fold. The student
    # fits still exclude row%53==0; label collection alone is not fitting.
    extra=set(order[9216+4608:]) | (set(first)-selected)
    assert len(extra)==5756 and not extra.intersection(selected|later)
    all_sources=selected|later|extra
    assert all_sources==set(range(len(train)))
    meta=json.loads((path/"DATASET.json").read_text())
    assert set(meta["train_indices"]).isdisjoint(meta["dev_indices"])
    tr=set(train);first_text={train[i] for i in selected};later_text={train[i] for i in later}
    fitted={train[i] for i in all_sources}
    dup=[i for i,text in enumerate(dev) if text in tr]
    chosen=[i for i,text in enumerate(dev) if text in fitted]
    aime=Path("/app/tasks/aime24/aime2024.jsonl")
    al=[];aq=[]
    if aime.is_file():
        for i,line in enumerate(aime.read_text().splitlines()):
            row=json.loads(line)
            if normalized([{"role":"user","content":row["problem"]}]) in tr:
                al.append("aime"+str(i));aq.append(str(row["id"]))
    law_order=list(range(len(dev)));random.Random(216).shuffle(law_order)
    qual_order=list(range(len(dev)));random.Random(4732).shuffle(qual_order)
    return dict(dapo_train_rows=len(train),selected_training_rows=len(all_sources),
                stock_source_rows=len(selected),boundary_source_rows=len(later),extension_source_rows=len(extra),
                gradient_eligible_source_rows=sum(i%53!=0 for i in all_sources),
                first_distinct_texts=len(first_text),later_distinct_texts=len(later_text),
                overlap_between_fits_by_text=len(first_text & later_text),sampled_distinct_texts=len(fitted),
                dapo_dev_rows=len(dev),source_row_overlap=0,
                dev_in_selected_training_rows=chosen,dev_in_all_training_rows=dup,
                development_timing_rows_in_selected=len(set(law_order[96:192])&set(chosen)),
                development_timing_rows_in_all=len(set(law_order[96:192])&set(dup)),
                excluded_law_tags=sorted(["dev"+str(i) for i in law_order[96:224] if i in dup]+al),
                excluded_quality_tags=sorted(["dapo"+str(i) for i in qual_order[:146] if i in dup]+aq),
                method="Full ordered (role, case-folded content) messages with whitespace collapsed; no semantic matching.")


def filter_stats(source, dest, pattern, excluded):
    dest.mkdir(parents=True,exist_ok=True)
    files=sorted(source.glob(pattern))
    assert len(files)==8,(pattern,len(files))
    removed=set()
    for file in files:
        rows=json.loads(file.read_text())
        filtered=[r for r in rows if r["tag"] not in excluded]
        removed.update(r["tag"] for r in rows if r["tag"] in excluded)
        (dest/file.name).write_text(json.dumps(filtered))
    assert removed==excluded,(removed,excluded)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path);p.add_argument("--law",type=Path);p.add_argument("--quality",type=Path)
    args=p.parse_args();out=args.out.resolve()
    if Path("/app/work") not in out.parents:
        raise ValueError("choose an evaluation output directory below /app/work")
    out.mkdir(parents=True,exist_ok=True)
    stats=report();(out/"split.json").write_text(json.dumps(stats,indent=2)+"\n")
    print("Disjoint source row IDs. DAPO development rows with a matching prompt:",
          len(stats["dev_in_selected_training_rows"]),"in the selected rollouts;",
          len(stats["dev_in_all_training_rows"]),"anywhere in train.",flush=True)
    if args.law:
        filter_stats(args.law,out/"law","*.stats.json",set(stats["excluded_law_tags"]))
    if args.quality:
        filter_stats(args.quality,out/"quality","quality_*.json",set(stats["excluded_quality_tags"]))


if __name__=="__main__":main()
