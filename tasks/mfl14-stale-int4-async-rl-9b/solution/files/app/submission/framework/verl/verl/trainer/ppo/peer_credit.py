"""Score sampled actions again with private feedback from their own rollout group.

Runs on the trainer before the optimizer step. The actual actor training prompt
and its sampler log-probabilities are never modified by the scoring pass.
"""
from collections import defaultdict

import torch
from verl import DataProto
from verl.utils import tensordict_utils as tu
from verl.workers.utils.padding import left_right_2_no_padding, no_padding_2_padding


def feedback_batch(src, tokenizer, max_excerpt):
    b = src.batch
    nt = src.non_tensor_batch
    groups = defaultdict(list)
    for i,uid in enumerate(nt["uid"]):
        groups[uid].append(i)
    length = b["response_mask"].long().sum(-1).tolist()
    responses = b["responses"]
    selected = {}
    for group in groups.values():
        positive = sorted((i for i in group if bool(nt["acc"][i])),key=lambda i:length[i])
        if not positive:
            raise RuntimeError("Expected a strictly correct peer in an accepted group")
        gold = str(nt["pred"][positive[0]]).strip()
        for i in group:
            peer = next((j for j in positive if i != j),None)
            selected[i] = (peer,gold)
    close_think = tokenizer.convert_tokens_to_ids("</think>")
    end_user = tokenizer.convert_tokens_to_ids("<|im_end|>")
    pad = tokenizer.pad_token_id
    excerpts = {}
    for j,_ in selected.values():
        if j is None or j in excerpts: continue
        ans = responses[j,:length[j]]
        ends = (ans == close_think).nonzero(as_tuple=True)[0]
        start = int(ends[-1])+1 if len(ends) else 0
        ans = ans[start:]
        if len(ans)>max_excerpt:
            # Keep how the peer started its written solution and reached the answer.
            nhead=max_excerpt//3
            excerpt=(tokenizer.decode(ans[:nhead],skip_special_tokens=True)
                     + "\n[...]\n" + tokenizer.decode(ans[-(max_excerpt-nhead):],skip_special_tokens=True))
        else:
            excerpt=tokenizer.decode(ans,skip_special_tokens=True)
        excerpts[j]=excerpt.strip()

    prefix_w=b["prompts"].shape[1]
    attn=b["attention_mask"]
    prompts=[]
    n_peer=0
    extra=0
    for i in range(len(src)):
        p=b["prompts"][i][attn[i,:prefix_w].bool()].tolist()
        ix=len(p)-1-p[::-1].index(end_user)
        j,gold = selected[i]
        # The reference information is private to this extra forward pass.
        # The current actor scores the very same sampled continuation in context.
        note = "\n\nPrivate verification note: the correct numerical result is "+gold+"."
        if j is not None and excerpts[j]:
            note+=" A verified attempt at the same problem gave this derivation:\n"+excerpts[j]
            n_peer+=1
        note+="\nGive an independent, self-contained solution to the original question in the requested format."
        hint=tokenizer.encode(note,add_special_tokens=False)
        prompts.append(torch.tensor(p[:ix]+hint+p[ix:],dtype=b["prompts"].dtype))
        extra+=len(hint)
    width=max(map(len,prompts))
    pp=b["prompts"].new_full((len(src),width),pad)
    pm=attn.new_zeros((len(src),width))
    for i,p in enumerate(prompts):
        pp[i,-len(p):]=p
        pm[i,-len(p):]=1
    mask=torch.cat((pm,attn[:,prefix_w:]),dim=-1)
    pos=(mask.long().cumsum(-1)-1).masked_fill(~mask.bool(),1)
    if b["position_ids"].ndim==3:
        pos=pos[:,None,:].expand(-1,b["position_ids"].shape[1],-1).contiguous()
    tensors=dict(prompts=pp,responses=responses,input_ids=torch.cat((pp,responses),dim=-1),attention_mask=mask,
                 position_ids=pos,response_mask=b["response_mask"])
    meta={"global_token_num":mask.sum(-1).tolist(),"temperature":src.meta_info["temperature"]}
    if "temperature" in b.keys(): tensors["temperature"]=b["temperature"]
    guided=DataProto.from_dict(tensors=tensors,meta_info=meta)
    return guided, {"peer_credit/uses_verified_peer":n_peer/len(src),
                    "peer_credit/added_prompt_tokens":extra/len(src)}


def score_feedback(trainer,batch):
    pl=trainer.config.actor_rollout_ref.actor.policy_loss
    if not pl.get("peer_credit_strength",0.): return
    assert trainer.use_legacy_worker_impl == "disable"
    assert torch.equal(batch.batch["old_log_probs"],batch.batch["rollout_log_probs"])
    guided,stats=feedback_batch(batch,trainer.tokenizer,int(pl.peer_excerpt_tokens))
    td=left_right_2_no_padding(guided.to_tensordict())
    tu.assign_non_tensor(td,calculate_entropy=False,compute_loss=False)
    # No reference answers, prompts, or responses from outside this training batch.
    out=trainer.actor_rollout_wg.compute_log_prob(td)
    lp=no_padding_2_padding(tu.get(out,"log_probs"),td).detach().float()
    assert lp.shape==batch.batch["old_log_probs"].shape
    batch.batch["peer_log_probs"]=lp
    trainer.metrics.update(stats)
