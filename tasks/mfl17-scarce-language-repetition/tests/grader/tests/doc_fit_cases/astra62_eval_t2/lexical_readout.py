"""Average fixed token-frequency corrections using observations in the input prefix.

The prefix supplies the observed and expected counts of each token. Under
the alternative hypothesis, its rate multiplier has a Gamma(0.4, 0.4)
prior. The point mass at a multiplier of one shrinks ordinary fluctuations.
"""
import math
import torch
import torch.nn.functional as F


PRIOR = (0.40, 0.29, 0.22, 0.09)
POWERS = (0.0, 0.25, 0.5, 1.0)


def statistics_cpu(prob, ids, concentration):
    _, length, vocab = prob.shape
    n = torch.arange(length+1,device=ids.device,dtype=torch.float64)
    gamma = (torch.lgamma(n+concentration)-math.lgamma(concentration)-n*math.log(concentration)).float()
    chunks = []
    norms = []
    for start in range(0, vocab, 256):
        p = prob[..., start:start+256]
        v = torch.arange(start, start+p.size(-1), device=ids.device)
        hits = ids[:, 1:, None] == v
        counts = F.pad(hits.cumsum(1, dtype=torch.int32), (0, 0, 1, 0))
        expected = F.pad(p[:, :-1].cumsum(1), (0, 0, 1, 0))
        alternative = (counts + concentration) / (expected + concentration)
        log_bayes = gamma[counts.long()] + expected - (counts+concentration)*torch.log1p(expected/concentration)
        active = (log_bayes + math.log(.3/.7)).sigmoid()
        r = 1 + active*(alternative-1)
        chunks.append(r)
        norms.append(torch.stack([(p * r.pow(s)).sum(-1) for s in POWERS[1:]], -1))
    return torch.cat(chunks, dim=-1), torch.stack(norms).sum(0)


def components(prob, idx, concentration=0.4):
    if prob.is_cuda:
        from lexical_kernels import statistics
    else:
        statistics = statistics_cpu
    ratio, norms = statistics(prob, idx, concentration)
    norms = F.pad(norms, (1, 0), value=1.0)
    seen = ratio[:, :-1].gather(-1, idx[:, 1:, None])
    strength = prob.new_tensor(POWERS)
    gain = seen.log() * strength - norms[:, :-1].log()
    cumulative = F.pad(gain.cumsum(dim=1), (0, 0, 1, 0))
    posterior = (cumulative + prob.new_tensor(PRIOR).log()).softmax(-1)
    return ratio, norms, posterior


def adjust(logits, idx, concentration=0.4):
    prob = logits.softmax(-1).contiguous()
    ratio, norms, posterior = components(prob, idx, concentration)
    coeff = posterior / norms
    if prob.is_cuda:
        from lexical_kernels import apply
        return apply(prob, ratio, coeff)
    result = torch.empty_like(prob)
    for start in range(0, ratio.size(-1), 256):
        r = ratio[..., start:start+256]
        factor = sum(coeff[..., i, None] * r.pow(s) for i, s in enumerate(POWERS))
        result[..., start:start+256] = prob[..., start:start+256].clamp_min(1e-38).log() + factor.log()
    return result


def mixture_log_odds(base_observed, contextual_observed):
    """Posterior odds from token observations preceding each prediction."""
    evidence = (contextual_observed-base_observed).cumsum(dim=1)
    return F.pad(evidence,(1,0)) + math.log(0.35/0.65)


def blend_predictions(base, contextual, idx):
    observed = idx[:,1:,None]
    base_observed = base[:,:-1].gather(-1,observed).squeeze(-1)
    contextual_observed = contextual[:,:-1].gather(-1,observed).squeeze(-1)
    odds = mixture_log_odds(base_observed,contextual_observed)
    log_weights = torch.stack((F.logsigmoid(-odds),F.logsigmoid(odds)),dim=-1)
    if base.is_cuda:
        from lexical_kernels import blend
        return blend(base,contextual,log_weights)
    out = torch.empty_like(base)
    for start in range(0,base.size(-1),256):
        stop = start+256
        out[...,start:stop] = torch.logaddexp(base[...,start:stop]+log_weights[...,0,None],
                                               contextual[...,start:stop]+log_weights[...,1,None])
    return out
