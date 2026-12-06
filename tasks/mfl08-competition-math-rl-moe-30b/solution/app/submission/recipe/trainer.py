"""Outcome-verified warm start followed by asynchronous group-relative policy updates."""
import argparse
import json
import math
import os
import pickle
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
from transformers import AutoTokenizer

from data import ANSWER, BASE, BOX, DATA, integer, stock_accepts
from jobs import submit
from policy import Policy, ShardedAdam


@dataclass
class Sample:
    row: int
    prompt: np.ndarray
    response: np.ndarray
    logp: np.ndarray | None = None
    advantage: float = 0.0

    def __len__(self):
        return len(self.prompt) + len(self.response) - 1


def canonical_completion(text, truth):
    # Use the first parseable explicit answer. Never search multiple guesses for the label.
    for m in ANSWER.finditer(text):
        pred = integer(m[1])
        if pred is not None:
            if pred != truth:
                return None
            trace = text[:m.start()].rstrip()
            break
    else:
        cut = text.rstrip()
        boxes = list(BOX.finditer(cut))
        if not boxes or len(cut)-boxes[-1].end() > 180 or integer(boxes[-1][1]) != truth:
            return None
        trace = cut
    if len(trace) < 100 or "<|im_start|>" in trace or trace.count("Remember to put your answer") > 0:
        return None
    return trace + "\n\nAnswer: " + truth


CONTEST_CITATION = re.compile(r"\b(?:AIME|AMC\s*(?:8|10|12)[AB]?|USA[J]?MO|MATHCOUNTS|HMMT|(?:19|20)\d{2}\s+IMO)\b", re.I)


def exclude_citations(groups, tokenizer, excluded):
    clean = []
    for group in groups:
        if group["row"] in excluded:
            continue
        if any(CONTEST_CITATION.search(tokenizer.decode(s["tokens"], skip_special_tokens=True))
               for s in group["samples"]):
            excluded.add(group["row"])
        else:
            clean.append(group)
    return clean


def warm_samples(groups, tokenizer, messages):
    chosen = []
    for group in groups:
        options = []
        for s in group["samples"]:
            text = tokenizer.decode(s["tokens"], skip_special_tokens=True)
            result = canonical_completion(text, group["truth"])
            if result is not None:
                # Choose one verified trace per problem, preferring worked algebra to a code stub.
                options.append((int("```" in result), result))
        if options:
            result = min(options,key=lambda item:item[0])[1]
            ids = tokenizer.encode(result, add_special_tokens=False) + [tokenizer.eos_token_id]
            response=np.asarray(ids,dtype=np.int32)
            default=tokenizer.apply_chat_template(messages[group["row"]],tokenize=True,add_generation_prompt=True)
            disabled=tokenizer.apply_chat_template(messages[group["row"]],tokenize=True,add_generation_prompt=True,
                                                    enable_thinking=False)
            for prompt in (default,disabled):
                chosen.append(Sample(group["row"],np.asarray(prompt,dtype=np.int32),response))
    return chosen


def rl_groups(groups, failure_length_penalty=0.0, soft_length=4096, max_length=6144, truncation_penalty=0.0,
              truncated_success=1.0, tokenizer=None, decorated_line_reward=1.0):
    mixed, rows = [], []
    for group in groups:
        truth = group["truth"]
        scores = np.asarray([1.0 if s["pred"]==truth else 0.70 if s["flex"]==truth else 0.0
                             for s in group["samples"]], dtype=np.float64)
        if decorated_line_reward != 1.0:
            # A correct answer whose final line the reference DAPO scorer would not read (for example the
            # markdown-bold "**Answer: 25**") earns the partial reward; the plain "Answer: 25" line earns 1.
            for i, s in enumerate(group["samples"]):
                if scores[i]==1.0 and not stock_accepts(tokenizer.decode(s["tokens"],skip_special_tokens=True),truth):
                    scores[i]=decorated_line_reward
        if truncated_success != 1.0:
            scores = scores*np.where([s["finish"]=="length" for s in group["samples"]], truncated_success, 1.0)
        outcome_only_max=scores.max()
        shaped=False
        if failure_length_penalty and max_length>soft_length:
            lengths=np.asarray([len(s["tokens"]) for s in group["samples"]])
            excess=np.clip((lengths-soft_length)/(max_length-soft_length),0,1)
            scores=scores-failure_length_penalty*(scores==0)*excess
            shaped=True
        if truncation_penalty:
            # A reply cut off at the response limit can never be scored as correct by a grader;
            # a finished wrong answer keeps reward 0, an unfinished reply gets a small negative reward.
            cut=np.asarray([s["finish"]=="length" for s in group["samples"]])
            scores=scores-truncation_penalty*(scores==0)*cut
            shaped=True
        if scores.max() == scores.min():
            continue
        adv = (scores-scores.mean()) / (scores.std() + 0.05)
        if shaped and outcome_only_max==0:
            # A length comparison alone has less weight than a verified success.
            adv*=0.30
        group_samples = []
        for s, a in zip(group["samples"],adv,strict=True):
            group_samples.append(Sample(group["row"],group["prompt"],s["tokens"],s["logp"],float(a)))
        mixed.append(group_samples)
        rows.append(group["row"])
    return mixed, rows


def batches(items, target):
    n = len(items)
    if n:
        # Avoid a disproportionately small optimizer update at the end of the rollout batch.
        count = math.ceil(n/target)
        for j in range(count):
            yield items[j*n//count:(j+1)*n//count]


def assign_packs(samples, limit, world):
    packs, sizes = [], []
    for sample in sorted(samples, key=len, reverse=True):
        possible = [i for i,size in enumerate(sizes) if size+len(sample)<=limit]
        if possible:
            i = max(possible,key=sizes.__getitem__)
            packs[i].append(sample)
            sizes[i] += len(sample)
        else:
            packs.append([sample])
            sizes.append(len(sample))
    ranks, loads = [[] for _ in range(world)], [0]*world
    for idx in sorted(range(len(packs)), key=sizes.__getitem__, reverse=True):
        rank = min(range(world),key=loads.__getitem__)
        ranks[rank].append(packs[idx])
        loads[rank] += sizes[idx]
    return ranks


def as_gpu(a, dtype):
    return torch.as_tensor(a, device="cuda",dtype=dtype)


def pack_loss(model, pack, warm, denom, entropy_fraction=1.0, entropy_coeff=0.0, weight_cap=2048, policy_temperature=1.0):
    lens = np.asarray([len(s) for s in pack], dtype=np.int32)
    lengths = [len(s.response) for s in pack]
    seq = [np.concatenate((s.prompt,s.response)) for s in pack]
    tokens = as_gpu(np.concatenate([a[:-1] for a in seq]),torch.long)
    labels = as_gpu(np.concatenate([np.concatenate((np.full(len(s.prompt)-1,-100,dtype=np.int32),s.response))
                                    for s in pack]),torch.long)
    cu = as_gpu(np.r_[0,np.cumsum(lens)],torch.int32)
    entropy=None
    if not warm and (entropy_fraction<1 or entropy_coeff):
        lp,entropy=model.logprobs(tokens,labels,cu,int(lens.max()),return_entropy=True,policy_temperature=policy_temperature)
        if entropy_fraction<1:
            active=entropy.detach()[labels!=-100]
            threshold=torch.kthvalue(active,max(1,int((1-entropy_fraction)*active.numel()))).values
            # Full response ratios in the forward pass, gradients through uncertain decisions.
            lp=torch.where(entropy.detach()>=threshold,lp,lp.detach())
    else:
        lp = model.logprobs(tokens,labels,cu,int(lens.max()),policy_temperature=policy_temperature)
    if warm:
        # Triple the weight on the last eight supervised tokens, including the terminal EOS.
        tail = torch.cat([torch.arange(int(end)-min(8,n),int(end),device="cuda")
                          for end,n in zip(np.cumsum(lens),lengths,strict=True)])
        loss = -(lp.sum() + 2*lp[tail].sum())/denom
        loss.backward()
        return torch.stack((loss.detach(),loss.new_zeros(()),loss.new_zeros(()),loss.new_zeros(())))
    old = as_gpu(np.concatenate([np.pad(s.logp, (len(s.prompt)-1,0)) for s in pack]),torch.float32)
    n = as_gpu(lengths,torch.float32)
    advantage = as_gpu([s.advantage for s in pack],torch.float32)
    log_delta = lp - old
    prefix = torch.cat([lp.new_zeros(1),log_delta.cumsum(0)])
    seq_log_ratio = (prefix[cu[1:].long()] - prefix[cu[:-1].long()])/n
    ratio = seq_log_ratio.clamp(-3,3).exp()
    clipped = ratio.clamp(0.995,1.008)
    obj = torch.minimum(ratio*advantage,clipped*advantage)
    weight = n.clamp(max=weight_cap)
    loss = -(obj*weight).sum()/denom
    if entropy is not None and entropy_coeff:
        cumulative=torch.cat([entropy.new_zeros(1),entropy.cumsum(0)])
        mean_entropy=(cumulative[cu[1:].long()]-cumulative[cu[:-1].long()])/n
        loss=loss-entropy_coeff*(mean_entropy*weight).sum()/denom
    loss.backward()
    with torch.no_grad():
        saturated = ((advantage>0)&(ratio>1.008)) | ((advantage<0)&(ratio<0.995))
        return torch.stack((loss.detach(), seq_log_ratio.abs().sum(),saturated.float().sum(), log_delta.abs().sum()))


def update(model, optim, samples, warm, lr, cfg, counter):
    weight_cap=getattr(cfg,"weight_cap",2048)
    denom = (sum(len(s.response)+2*min(8,len(s.response)) for s in samples) if warm
             else sum(min(len(s.response),weight_cap) for s in samples))
    packs = assign_packs(samples,cfg.pack,optim.world)[optim.rank]
    stats = torch.zeros(4,device="cuda")
    for pack in packs:
        stats += pack_loss(model,pack,warm,denom,getattr(cfg,"entropy_fraction",1.0),
                           getattr(cfg,"entropy_coeff",0.0),weight_cap,getattr(cfg,"policy_temperature",1.0))
    if optim.world>1:
        dist.all_reduce(stats)
    norm = optim.step(lr)
    if optim.rank==0:
        loss, delta, clipped, tok_delta = stats.tolist()
        tokens = sum(len(s.response) for s in samples)
        print(json.dumps({"step":counter,"stage":"warm" if warm else "rl","samples":len(samples),"tokens":tokens,
                          "loss":round(loss,6),"grad_norm":round(norm,5),"lr":lr,
                          "seq_abs_log_ratio":round(delta/len(samples),6),
                          "clip_fraction":round(clipped/len(samples),4),"token_abs_log_ratio":round(tok_delta/tokens,5)}),
              flush=True)


def wait_batch(root, name):
    out = root / "rollouts" / (name+".pkl")
    while not out.is_file():
        if (root/"rollout.error").exists():
            raise RuntimeError((root/"rollout.error").read_text())
        time.sleep(1)
    with out.open("rb") as f:
        batch = pickle.load(f)
    assert batch["job"]["split"]=="train" and batch["job"]["kind"] in {"warm","rl"}
    return batch


def policy_path(root, stage):
    return root/"states"/f"actor-{stage:04d}.safetensors"


def write_jsonl(path, row):
    with path.open("a") as f:
        f.write(json.dumps(row)+"\n")


def priority_order(root,order,size,epoch):
    # Use only an already completed, fixed prefix of the first traversal. The seed and
    # cutoff do not depend on how fast the two sampler processes finish.
    cache = root / f"priority-{epoch}.json"
    if cache.is_file():
        return json.loads(cache.read_text())
    weights = {i:1.0 for i in order}
    cutoff = (len(order)-2304)//size-4
    for rd in range(1,cutoff+1):
        with (root/"rollouts"/f"rl-{rd:04d}.pkl").open("rb") as f:
            groups = pickle.load(f)["groups"]
        for group in groups:
            p = np.mean([s["flex"]==group["truth"] for s in group["samples"]])
            if p == 0:
                weight=1.15
            elif p <= 0.50:
                weight=2.50
            elif p < 1:
                weight=1.35
            else:
                weight=0.45
            weights[group["row"]]=weight
    rng=np.random.default_rng(71831+epoch)
    keys=rng.exponential(size=len(order))/np.asarray([weights[i] for i in order])
    result=[order[i] for i in np.argsort(keys)]
    tmp=cache.with_suffix(".part")
    tmp.write_text(json.dumps(result))
    tmp.replace(cache)
    return result


DEFAULT_CONTROL = {
    # Entries are [first_round, value]; the last entry whose first_round <= round applies.
    "lr": [[1, 4.0e-6], [65, 2.8e-6], [129, 2.0e-6]],
    "length": [[1, 3072], [13, 4096], [41, 6144]],
    "truncation_penalty": [[1, 0.0]],
    # Reward multiplier for a correct answer line inside a reply that was cut off at the response limit.
    "truncated_success": [[1, 1.0]],
    # Reward for a correct answer on a final line that the reference scorer does not accept (see rl_groups).
    "decorated_line_reward": [[1, 1.0]],
    # After batch r is learned, batches up to r+lag are sampled from actor r. With three samplers, lag 3 leaves a
    # sampler idle while the learner works; lag 4 keeps one batch waiting in the queue.
    "lag": [[1, 3]],
    "eval_every": 12,
    "stop_after": 100000,
}


def control(root):
    """Round-keyed schedule. The file is re-read every round, so a later segment can be appended while training runs."""
    merged = dict(DEFAULT_CONTROL)
    try:
        merged.update(json.loads((root/"control.json").read_text()))
    except (FileNotFoundError, json.JSONDecodeError):
        pass
    return merged


def scheduled(entries, rd):
    value = entries[0][1]
    for first, v in entries:
        if rd >= first:
            value = v
    return value


def rollout_job(root, order, rd, policy_round, cfg):
    # A separate shuffle for every traversal. The initial 2304 rows supplied the warm start.
    size = cfg.prompts
    pos = 2304+(rd-1)*size
    ids = []
    while len(ids)<size:
        epoch,off=divmod(pos,len(order))
        seq = order if epoch==0 else priority_order(root,order,size,epoch)
        take = min(size-len(ids),len(order)-off)
        ids.extend(map(int,seq[off:off+take]))
        pos += take
    length=int(scheduled(control(root)["length"],rd))
    exploratory=cfg.hot_every>0 and rd%cfg.hot_every==0
    if exploratory and cfg.hot_length:
        length=cfg.hot_length
    job={"name":f"rl-{rd:04d}", "split":"train","kind":"rl","ids":ids,"n":8,
         "seed":cfg.seed_base+103*rd,"length":length,"temp":1.0,"template":"mixed",
         "mix":int(control(root).get("mix",4)),
         "policy":str(policy_path(root,policy_round))}
    if exploratory:
        job["policy_temperature"]=cfg.exploration_temperature
    return job


def submit_ahead(root, order, cfg, rd, ctl):
    """Queue every batch up to rd+lag that is not yet queued, running or finished; all are sampled from actor rd."""
    horizon = min(rd+int(scheduled(ctl["lag"],rd)), cfg.rounds, int(ctl["stop_after"]))
    for j in range(rd+1, horizon+1):
        known = (root/"rollouts"/f"rl-{j:04d}.pkl").is_file() or any((root/"queue").glob(f"rl-{j:04d}.*"))
        if not known:
            submit(root, rollout_job(root,order,j,rd,cfg))


def eval_job(root, rd):
    return {"name":f"eval-{rd:04d}","kind":"eval","split":"dev","ids":list(range(256)),"seed":734,
            "n":1,"temp":0.0,"length":3072,"template":"default","policy":str(policy_path(root,rd))}


def replay_expirations(recipe, rounds):
    """Release a snapshot after the learner consumes its last scheduled training batch."""
    selection=json.loads((recipe/"selection.json").read_text())
    keep=set(selection["snapshots"])
    if "continuation" in selection:
        keep.add(selection["continuation"]["anchor"])
    last_use = {i:i for i in range(rounds+1)}
    for jobs in json.loads((recipe/"sampler_plan.json").read_text()).values():
        for job in jobs:
            if not job.get("policy"):
                continue
            inputs = [int(n) for n in Path(job["policy"]).stem.split("-")[1:]]
            if job["kind"] == "rl":
                rd = int(job["name"].split("-")[-1])
                for number in inputs:
                    last_use[number] = max(last_use[number], rd)
            else:
                # Evaluation and averaging can happen at different times on the two engines.
                keep.update(inputs)
    expire = {}
    for number, rd in last_use.items():
        if number not in keep:
            expire.setdefault(rd, []).append(number)
    return expire


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--rounds",type=int,default=180)
    p.add_argument("--pack",type=int,default=6144)
    p.add_argument("--prompts",type=int,default=96)
    p.add_argument("--groups-per-update",type=int,default=12)
    p.add_argument("--failure-length-penalty",type=float,default=0.0)
    p.add_argument("--soft-length",type=int,default=4096)
    p.add_argument("--weight-cap",type=int,default=2048)
    p.add_argument("--hot-every",type=int,default=0)
    p.add_argument("--exploration-temperature",type=float,default=1.0)
    p.add_argument("--hot-length",type=int,default=0)
    p.add_argument("--through",type=int,help="Stop at this snapshot within a multi-stage reproduction")
    p.add_argument("--entropy-fraction",type=float,default=1.0)
    p.add_argument("--entropy-coeff",type=float,default=0.0)
    p.add_argument("--init-round",type=int,default=-1,help="Resume from an actor export, restarting Adam at that point")
    p.add_argument("--replay", action="store_true",help="The samplers replay the archived prompt schedule")
    p.add_argument("--seed-base",type=int,default=1597,help="Rollout seed offset; the two replicas use different values")
    p.add_argument("--shuffle-seed",type=int,default=5591,help="Seed offset for the order of groups within a batch")
    cfg = p.parse_args()
    root = cfg.root.resolve()
    rank,world=int(os.environ.get("LOCAL_RANK",0)),int(os.environ.get("WORLD_SIZE",1))
    torch.cuda.set_device(rank)
    if world>1:
        dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    torch.manual_seed(32457)
    tok=AutoTokenizer.from_pretrained(BASE)
    order=json.loads((root/"order.json").read_text())["order"]
    if rank==0:
        print("Loading shared attention actor and frozen experts",flush=True)
    model=Policy(BASE)
    if cfg.init_round>=0:
        from safetensors import safe_open
        with torch.no_grad(),safe_open(policy_path(root,cfg.init_round),framework="pt",device="cpu") as f:
            for name,t in model.dense_hf():
                t.copy_(f.get_tensor(name))
    optim=ShardedAdam(model,rank,world)
    if world>1:
        dist.barrier()
    if rank==0:
        print("Actor ready",torch.cuda.memory_allocated()/2**30,flush=True)
    excluded=set()
    counter=0
    if cfg.init_round<0:
        messages=pq.read_table(DATA/"train.parquet",columns=["prompt"])["prompt"].to_pylist()
        for j in range(6):
            name=f"010-warm-{j:02d}"
            batch=wait_batch(root,name)
            samples=warm_samples(exclude_citations(batch["groups"],tok,excluded),tok,messages)
            np.random.default_rng(311+j).shuffle(samples)
            if rank==0:
                print("WARM",name,len(samples)//2,"distinct verified completions, two renderings each",flush=True)
                write_jsonl(root/"training-rows.jsonl", {"name":name,"rows":sorted({s.row for s in samples}),"renderings":2})
            for mini in batches(samples,20):
                counter+=1
                update(model,optim,mini,True,1.6e-5*min(counter/4,1),cfg,counter)
        if rank==0:
            model.save_dense(policy_path(root,0))
        optim.reset_moments()
    start = max(0,cfg.init_round)
    if rank==0 and not cfg.replay:
        submit_ahead(root,order,cfg,start,control(root))
        if start==0 and not (root/"eval"/"eval-0000.json").is_file():
            submit(root,eval_job(root,0))
    rl_steps=0
    end=cfg.rounds if cfg.through is None else min(cfg.rounds,cfg.through)
    for rd in range(start+1,end+1):
        t0=time.perf_counter()
        ctl=control(root)
        if rd>ctl["stop_after"]:
            break
        batch=wait_batch(root,f"rl-{rd:04d}")
        waited=time.perf_counter()-t0
        cfg.policy_temperature=float(batch["job"].get("policy_temperature",1.0))
        cut_penalty=float(scheduled(ctl["truncation_penalty"],rd))
        line_reward=float(scheduled(ctl["decorated_line_reward"],rd))
        mixed,rows=rl_groups(exclude_citations(batch["groups"],tok,excluded),
                             cfg.failure_length_penalty,cfg.soft_length,batch["job"]["length"],cut_penalty,
                             float(scheduled(ctl["truncated_success"],rd)),tok,line_reward)
        np.random.default_rng(cfg.shuffle_seed+rd).shuffle(mixed)
        base_lr=float(scheduled(ctl["lr"],rd))
        if rank==0:
            write_jsonl(root/"training-rows.jsonl",{"name":batch["job"]["name"],"rows":rows,"n":8})
            print("ROUND",rd,"informative groups",len(mixed),"lr",base_lr,flush=True)
        for groups in batches(mixed,cfg.groups_per_update):
            rl_steps+=1
            counter+=1
            lr=base_lr*min(rl_steps/6,1)
            update(model,optim,[s for g in groups for s in g],False,lr,cfg,counter)
        if rank==0:
            model.save_dense(policy_path(root,rd))
            ctl=control(root)
            if rd in (2,4,8) or rd%int(ctl["eval_every"])==0:
                submit(root,eval_job(root,rd))
            submit_ahead(root,order,cfg,rd,ctl)
            total=time.perf_counter()-t0
            write_jsonl(root/"rounds.jsonl",{"round":rd,"step":counter,"groups":len(mixed),"lr":base_lr,"truncation_penalty":cut_penalty,
                                             "decorated_line_reward":line_reward,
                                             "lag":int(scheduled(ctl["lag"],rd)),
                                             "length":batch["job"]["length"],"policy":Path(batch["job"]["policy"]).name,
                                             "wait_seconds":round(waited,1),"update_seconds":round(total-waited,1),
                                             "time":time.time()})
            print("SAVED",rd,"step",counter,"seconds inc wait",round(total,1),"waited",round(waited,1),flush=True)
        if world>1:
            dist.barrier()
    if world>1:
        dist.destroy_process_group()


if __name__=="__main__":
    main()
