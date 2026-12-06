# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import torch
import torch.nn.functional as F
from tensordict import TensorDict

from verl.trainer.ppo.core_algos import agg_loss, compute_value_loss, get_policy_loss_fn, kl_penalty
from verl.utils import tensordict_utils as tu
from verl.utils.dataset.dataset_utils import DatasetPadMode
from verl.utils.metric import AggregationType, Metric
from verl.utils.torch_functional import masked_mean, masked_sum
from verl.workers.config import ActorConfig, CriticConfig
from verl.workers.utils.padding import no_padding_2_padding


def sft_loss(config: ActorConfig, model_output, data: TensorDict, dp_group=None):
    pad_mode = tu.get_non_tensor_data(data=data, key="pad_mode", default=DatasetPadMode.NO_PADDING)
    dp_size = data["dp_size"]
    batch_num_tokens = data["batch_num_tokens"]

    log_prob = model_output["log_probs"]

    if pad_mode == DatasetPadMode.NO_PADDING:
        # log_prob and loss mask are nested tensors of shape [bsz, j1]
        # for each sample, loss mask shape is [1, prompt_length + response_length]
        loss_mask = data["loss_mask"]

        log_prob_flatten = log_prob.values()
        loss_mask_flatten = loss_mask.values()

        # left-shift the loss mask by one token to align with log_prob
        loss_mask_flatten = torch.roll(loss_mask_flatten, shifts=-1, dims=0)

        # NOTE: loss is averaged over all tokens in the batch across all data parallel groups,
        # For FSDP backend, the loss is directly used for backward; while for Megatron backend,
        # the loss should be scaled by `num_microbatches` for pp schedule.
        loss = -masked_sum(log_prob_flatten, loss_mask_flatten) / batch_num_tokens * dp_size
    else:
        response_mask = data["response_mask"].to(bool)
        loss = -masked_sum(log_prob, response_mask) / batch_num_tokens * dp_size

    return loss, {}


def _slice_response_from_unpad_output(tensor: torch.Tensor, data: TensorDict) -> torch.Tensor:
    """Slice response from unpad model output.

    Args:
        tensor: model output tensor of shape [bsz, 1]
        data: TensorDict with "prompt_ids", "response_ids", "attention_mask"

    Returns:
        tensor: sliced response tensor of shape [bsz, max_response_len]
    """
    values = tensor.values() if tensor.is_nested else tensor
    prompt_ids = data["prompts"]
    response_ids = data["responses"]
    attention_mask = data["attention_mask"]

    if prompt_ids.is_nested:
        prompt_lens = prompt_ids.offsets().diff()
        response_lens = response_ids.offsets().diff()
        max_response_len = response_ids.offsets().max().item()
    else:
        assert not attention_mask.is_nested
        prompt_lens = attention_mask[:, : prompt_ids.shape[1]].sum(dim=1)
        response_lens = attention_mask[:, prompt_ids.shape[1] :].sum(dim=1)
        max_response_len = response_ids.shape[1]

    sequence_lens = prompt_lens + response_lens
    sequence_offsets = sequence_lens.cumsum(dim=0)
    assert sequence_offsets[-1].item() == values.shape[0]

    response_list = []
    for resp_len, seq_offset in zip(response_lens, sequence_offsets, strict=True):
        pad_size = max_response_len - resp_len
        # left-shift model output by one token for log_probs/values
        response_list.append(F.pad(values[seq_offset - resp_len - 1 : seq_offset - 1], (0, pad_size)))

    output = torch.stack(response_list, dim=0)
    return output


def ppo_loss(config: ActorConfig, model_output, data: TensorDict, dp_group=None):
    """Computes ppo loss from model output (log_prob, entropy, values, etc. ) and old_log_probs from data."""
    log_prob = no_padding_2_padding(model_output["log_probs"], data)
    entropy = model_output.get("entropy", None)
    if entropy is not None:
        entropy = no_padding_2_padding(entropy, data)

    # global batch info for loss aggregation
    config.global_batch_info["dp_size"] = data["dp_size"]
    config.global_batch_info["batch_num_tokens"] = data["batch_num_tokens"]
    config.global_batch_info["global_batch_size"] = data["global_batch_size"]
    config.global_batch_info["loss_scale_factor"] = config.loss_scale_factor

    # assumes that if any of the global batch info is set, the policy_loss_fn will
    # normalize using dp_size/global_bsz/global_token; in this case, metric aggregation should be SUM
    # to reflect the mean loss over the global batch
    if (
        data["dp_size"] > 1
        or data["batch_num_tokens"] is not None
        or data["global_batch_size"] is not None
        or config.loss_scale_factor is not None
    ):
        metric_aggregation = AggregationType.SUM
    else:
        metric_aggregation = AggregationType.MEAN

    metrics = {}

    response_mask = data["response_mask"].to(bool)
    # compute policy loss
    old_log_prob = data["old_log_probs"]
    advantages = data["advantages"]
    fork_strength = float(config.policy_loss.get("reference_fork_weight",0.))
    if fork_strength:
        from verl.trainer.ppo.reasoning_forks import decision_weights
        w = decision_weights(data["ref_entropy"],response_mask,fork_strength)
        advantages = advantages * w.to(advantages.dtype)
        n=response_mask.sum().clamp_min(1)
        metrics["forks/mean_frozen_entropy"] = Metric(
            value=(data["ref_entropy"]*response_mask).sum()/n, aggregation=AggregationType.MEAN)
        metrics["forks/above_1p25"] = Metric(
            value=((w>1.25)&response_mask).sum()/n, aggregation=AggregationType.MEAN)
    strength = float(config.policy_loss.get("peer_credit_strength",0.))
    if strength > 0.:
        # The current actor was shown a successful peer's work in an extra,
        # gradient-free pass. Its preference between sampled actions with and
        # without that information supplies local credit on the original prompt.
        with torch.no_grad():
            m = response_mask.float()
            d = (data["peer_log_probs"].float() - log_prob.detach().float()).clamp(-3.,3.) * m
            center = d.sum(-1,keepdim=True) / m.sum(-1,keepdim=True).clamp_min(1.)
            direct = (d - center) * m
            # Immediate evidence plus a bounded look-ahead to nearby decisions.
            prefix = F.pad(direct.cumsum(-1), (1,0))
            right = F.pad(prefix[:,1:], (0,6), mode="replicate")[:,6:]
            evidence = direct + 0.20*(right - prefix[:,1:])
            bonus = strength * torch.tanh(1.5 * evidence)
            advantages = advantages + bonus.to(advantages.dtype) * m
            count = m.sum().clamp_min(1.)
            metrics["peer_credit/mean_abs_log_change"] = Metric(value=d.abs().sum()/count, aggregation=AggregationType.MEAN)
            metrics["peer_credit/mean_abs_token_bonus"] = Metric(value=(bonus.abs()*m).sum()/count, aggregation=AggregationType.MEAN)
    rollout_is_weights = data.get("rollout_is_weights", None)

    loss_agg_mode = config.loss_agg_mode

    loss_mode = config.policy_loss.get("loss_mode", "vanilla")

    policy_loss_fn = get_policy_loss_fn(loss_mode)
    pg_loss, pg_metrics = policy_loss_fn(
        old_log_prob=old_log_prob,
        log_prob=log_prob,
        advantages=advantages,
        response_mask=response_mask,
        loss_agg_mode=loss_agg_mode,
        config=config,
        rollout_is_weights=rollout_is_weights,
    )

    # AggregationType.MEAN for pg metrics: assumes policy_loss_fn normalizes by local_bsz/local_tokens
    # Ex: in compute_policy_loss_vanilla, pg_metrics are pg_clipfrac, ppo_kl, pg_clipfrac_lower
    pg_metrics = Metric.from_dict(pg_metrics, aggregation=AggregationType.MEAN)

    metrics.update(pg_metrics)
    metrics["actor/pg_loss"] = Metric(value=pg_loss, aggregation=metric_aggregation)
    policy_loss = pg_loss
    finish_weight = float(config.policy_loss.get("finish_decision_weight", 0.))
    if finish_weight:
        from verl.trainer.ppo.finish_decision import decision_loss_matrix
        close = int(tu.get_non_tensor_data(data, "finish_token_id", default=-1))
        assert close >= 0 and loss_agg_mode == "seq-mean-token-mean"
        stop_lp = no_padding_2_padding(model_output["finish_log_prob"], data)
        tags = data["finish_targets"]
        action_closed = data["responses"] == close
        gate_matrix = decision_loss_matrix(log_prob, old_log_prob, stop_lp, tags, action_closed,
                                           response_mask, float(config.policy_loss.is_cap))
        gate_loss = agg_loss(gate_matrix, response_mask, loss_agg_mode, **config.global_batch_info)
        policy_loss = policy_loss + finish_weight * gate_loss
        active = (tags != 0) & response_mask
        metrics["finish/loss"] = Metric(value=gate_loss.detach(), aggregation=metric_aggregation)
        metrics["finish/p_close"] = Metric(
            value=(stop_lp.detach().float().clamp_max(0.).exp()*active).sum()/active.sum().clamp_min(1),
            aggregation=AggregationType.MEAN)

    # offpol: sampler-vs-trainer ratio statistics, logged whatever the loss. With one optimizer
    # step per update, log_prob here is the current policy, so r = pi_current / pi_rollout (staleness + engine
    # mismatch). The ratio_frac_* metrics are the shares of tokens beyond fixed ratio thresholds.
    rollout_lp = data.get("rollout_log_probs", None)
    if rollout_lp is not None:
        # Every rank must emit the same metric keys for every micro-batch (dp aggregation requires equal counts), so
        # metrics are always written, with neutral values when a micro-batch is fully masked (e.g. by rejection).
        with torch.no_grad():
            mask = response_mask
            lr = torch.clamp(log_prob.detach().float() - rollout_lp.float(), -20.0, 20.0)
            r = torch.exp(lr)
            n = mask.sum().clamp(min=1)
            any_tok = bool(mask.any())
            metrics["offpol/ratio_max"] = Metric(value=r[mask].max() if any_tok else torch.zeros((), device=r.device),
                                                 aggregation=AggregationType.MAX)
            metrics["offpol/ratio_min"] = Metric(value=r[mask].min() if any_tok else torch.ones((), device=r.device),
                                                 aggregation=AggregationType.MIN)
            for name, sel in (("gt2", r > 2.0), ("lt0.5", r < 0.5), ("gt1.28", r > 1.28), ("lt0.8", r < 0.8),
                              ("gt5", r > 5.0)):
                metrics[f"offpol/ratio_frac_{name}"] = Metric(value=(sel & mask).sum() / n, aggregation=AggregationType.MEAN)
            metrics["offpol/abs_log_ratio_mean"] = Metric(value=(lr.abs() * mask).sum() / n, aggregation=AggregationType.MEAN)
            metrics["offpol/k3_current_vs_rollout"] = Metric(value=((r - 1 - lr) * mask).sum() / n, aggregation=AggregationType.MEAN)
            m = mask.float()
            lengths = m.sum(-1)
            valid = lengths > 0
            any_seq = bool(valid.any())
            geo = torch.exp((lr * m).sum(-1)[valid] / lengths[valid]) if any_seq else None
            for lo, hi in ((0.99, 1.01), (0.999, 1.001)):
                frac = ((geo < lo) | (geo > hi)).float().mean() if any_seq else torch.zeros((), device=r.device)
                metrics[f"offpol/seq_geo_frac_outside_{lo}_{hi}"] = Metric(value=frac, aggregation=AggregationType.MEAN)
            metrics["offpol/seq_geo_max_abs_dev"] = Metric(value=(geo - 1).abs().max() if any_seq else torch.zeros((), device=r.device),
                                                           aggregation=AggregationType.MAX)

    # add entropy loss
    if entropy is not None:
        entropy_loss = agg_loss(
            loss_mat=entropy, loss_mask=response_mask, loss_agg_mode=loss_agg_mode, **config.global_batch_info
        )
        entropy_coeff = config.entropy_coeff
        policy_loss -= entropy_coeff * entropy_loss
        metrics["actor/entropy_loss"] = Metric(value=entropy_loss, aggregation=metric_aggregation)

    # add kl loss
    if config.use_kl_loss:
        ref_log_prob = data["ref_log_prob"]
        # compute kl loss
        kld = kl_penalty(logprob=log_prob, ref_logprob=ref_log_prob, kl_penalty=config.kl_loss_type)
        if fork_strength:
            from verl.trainer.ppo.reasoning_forks import reference_multiplier
            assert config.kl_loss_type=="mse"
            gain=reference_multiplier(kld,response_mask,float(config.policy_loss.reference_drift_target))
            strength = float(config.policy_loss.get("reference_alternative_weight", 0.))
            if strength:
                from verl.trainer.ppo.reasoning_forks import categorical_trust
                actor_other = no_padding_2_padding(model_output["alternative_log_prob"], data)
                triad, mass = categorical_trust(ref_log_prob, data["alternative_log_prob"], log_prob, actor_other)
                mask = response_mask.float()
                for name, val in (("reference_pair_mass", mass), ("js4", triad), ("sample_k2", kld)):
                    metrics[f"choices/{name}"] = Metric(value=(val.detach()*mask).sum()/mask.sum().clamp_min(1.),
                                                         aggregation=AggregationType.MEAN)
                kld = .5 * kld + strength * triad
            kld=kld*gain
            metrics["forks/effective_base_coef"] = Metric(
                value=(gain*config.kl_loss_coef).mean(), aggregation=AggregationType.MEAN)
        kl_loss = agg_loss(
            loss_mat=kld, loss_mask=response_mask, loss_agg_mode=config.loss_agg_mode, **config.global_batch_info
        )

        policy_loss += kl_loss * config.kl_loss_coef
        metrics["kl_loss"] = Metric(value=kl_loss, aggregation=metric_aggregation)
        metrics["kl_coef"] = config.kl_loss_coef

    return policy_loss, metrics


def value_loss(config: CriticConfig, model_output, data: TensorDict, dp_group=None):
    """value loss

    Args:
        config: CriticConfig
        model_output: model output from the model
        data: the input to the model
        dp_group: data paralle group

    Returns:
        value loss
    """
    vpreds = _slice_response_from_unpad_output(model_output["values"], data)  # (bsz, response_length)

    values = data["values"]
    returns = data["returns"]
    response_mask = data["response_mask"].to(bool)

    vf_loss, vf_clipfrac = compute_value_loss(
        vpreds=vpreds,
        values=values,
        returns=returns,
        response_mask=response_mask,
        cliprange_value=config.cliprange_value,
        loss_agg_mode=config.loss_agg_mode,
    )

    metrics = {}

    metrics.update(
        {
            "critic/vf_loss": vf_loss.detach().item(),
            "critic/vf_clipfrac": vf_clipfrac.detach().item(),
            "critic/vpred_mean": masked_mean(vpreds, response_mask).detach().item(),
        }
    )

    return vf_loss, metrics
