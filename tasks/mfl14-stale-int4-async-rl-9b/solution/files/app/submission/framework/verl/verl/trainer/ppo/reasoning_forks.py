"""Frozen-policy state uncertainty and a local bound on drift from that policy."""
import torch


@torch.no_grad()
def decision_weights(entropy,mask,strength):
    # This uncertainty describes a state before the action, independently of
    # which next token the stale INT4 behavior policy happened to sample.
    h = entropy.float().clamp(0.,12.)
    m = mask.float()
    raw = .42 + 1.58 * h / (h + .65)
    raw = raw * m.sum(-1,keepdim=True) / (raw*m).sum(-1,keepdim=True).clamp_min(1e-8)
    raw = torch.where(mask.bool(),raw,1.)
    return 1. + strength * (raw - 1.)


@torch.no_grad()
def reference_multiplier(sample_k2,mask,target):
    m=mask.float()
    mean=(m*sample_k2.detach().float()).sum(-1,keepdim=True)/m.sum(-1,keepdim=True).clamp_min(1.)
    # Penalize more heavily only on replies with substantial model drift.
    return 1. + 2.2 * torch.tanh((mean-target).clamp_min(0.)/.065)


@torch.no_grad()
def strongest_alternative(logits, sampled):
    """Highest-probability reference action other than the observed action."""
    top = torch.topk(logits, k=2, dim=-1, sorted=True).indices
    return torch.where(top[:, 0] == sampled, top[:, 1], top[:, 0])


def alternative_logprob(logits, sampled_logprob, sampled, alternative):
    # Both probabilities share the same exact vocabulary normalizer. Gather
    # two logits in one operation; no second dense log-softmax is necessary.
    chosen = logits.gather(1, torch.stack((sampled.long(), alternative.long()), -1)).float()
    return sampled_logprob.float() + (chosen[:, 1] - chosen[:, 0])


def alternative_and_finish_logprobs(logits, sampled_lp, sampled, alternative, close):
    # A single gather, including in its backward pass. All three columns
    # share the exact same vocabulary log normalizer.
    columns = logits.gather(1, torch.stack((sampled.long(), alternative.long(),
                                            torch.full_like(sampled, close).long()), -1)).float()
    return (sampled_lp.float() + (columns[:, 1] - columns[:, 0]),
            sampled_lp.float() + (columns[:, 2] - columns[:, 0]))


def coarse_probabilities(sampled_lp, other_lp):
    known = torch.stack((sampled_lp.float(), other_lp.float()), dim=-1).clamp_max(0.).exp()
    rest = (1. - known.sum(-1, keepdim=True)).clamp_min(0.)
    # Log normalizers are evaluated in finite precision. Smooth the three
    # bins equally and normalize, including when the tail rounds to zero.
    probs = torch.cat((known, rest), dim=-1) + 2.e-6
    return probs / probs.sum(-1, keepdim=True)


def categorical_trust(ref_sample, ref_other, actor_sample, actor_other):
    """Four times Jensen-Shannon divergence on two actions and their complement.

    The factor gives the local quadratic scale of KL. This penalty is bounded
    even when two policies disagree profoundly about a response.
    """
    p = coarse_probabilities(ref_sample.detach(), ref_other.detach())
    q = coarse_probabilities(actor_sample, actor_other)
    midpoint_log = ((p + q) * .5).log()
    cost = 2. * (p * (p.log() - midpoint_log) + q * (q.log() - midpoint_log)).sum(-1)
    return cost, 1. - p[..., 2]
