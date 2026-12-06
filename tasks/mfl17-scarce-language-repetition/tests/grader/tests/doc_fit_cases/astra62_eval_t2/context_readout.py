"""A causal, stateless readout for an individual token sequence.

Each component uses the decoder's logits at a fixed temperature and an optional
cache of earlier continuations in the same row. Evidence through x[t] selects
component probabilities for predicting x[t+1]. All model weights stay fixed.
"""
import math
import torch
import torch.nn.functional as F

TEMPERATURE_INVERSES = (0.86, 0.94, 1.0, 1.08, 1.18)
TEMPERATURE_PRIOR = (0.06, 0.17, 0.44, 0.24, 0.09)
CACHE_SCALES = (0.0, 0.55, 1.5)
CACHE_PRIOR = (0.48, 0.34, 0.18)
MATCH_MASS = (0.034, 0.05, 0.09, 0.16, 0.25, 0.35, 0.46, 0.55, 0.62)


def vocabulary_normalizers(logits):
    if logits.is_cuda:
        from context_kernels import normalizers
        return normalizers(logits)
    flat = logits.reshape(-1, logits.size(-1))
    output = []
    for part in flat.split(256):
        output.append(torch.stack([torch.logsumexp(part * beta, dim=-1) for beta in TEMPERATURE_INVERSES], dim=-1))
    return torch.cat(output).reshape(*logits.shape[:2], len(TEMPERATURE_INVERSES))


def continuations(idx, hidden, logits):
    n = idx.shape[1]
    pos = torch.arange(n, device=idx.device)
    lag = pos[:, None] - pos[None, :]
    past = lag > 0
    successors = F.pad(idx[:, 1:], (0, 1))
    continuation_id = successors[:, None, :].expand(-1, n, -1)
    candidate_logit = logits.gather(-1, continuation_id)
    # Ordinary decoder logits are softcapped at +/-15. The tokenizer assigns
    # -48 to continuations that cannot occur at this prefix in encoded text.
    available = past & (candidate_logit > -35.0)
    has_history = available.any(dim=-1)

    # Number of equal trailing tokens at every pair of prefix ends, capped at eight.
    equal = idx[:, :, None] == idx[:, None, :]
    active = equal
    matches = equal.to(torch.uint8)
    for _ in range(1, min(n, len(MATCH_MASS)-1)):
        active = F.pad(active[:, :-1, :-1], (1, 0, 1, 0)) & equal
        matches.add_(active)
    matches.masked_fill_(~available, 0)
    longest = matches.amax(dim=-1).long()

    # The key at position j stores x[j+1], available for a query at t only if j<t.
    direction = F.normalize(hidden.float(), dim=-1).to(hidden.dtype)
    scores = torch.bmm(direction, direction.transpose(1, 2)).float() * 29.0
    m = matches.float()
    scores += 0.40*m + 0.85*(m-1.0).clamp_min_(0)
    scores -= 0.27 * torch.log1p(lag.clamp_min(0).float() / 24.0)
    # A previously observed continuation also has to fit the present decoder
    # context. Its model probability enters the cache as a fractional power.
    scores += 0.35 * candidate_logit
    best_suffix = (matches == longest.unsqueeze(-1)) & (longest >= 2).unsqueeze(-1)
    scores += 1.15 * best_suffix
    scores.masked_fill_(~available, -torch.inf)
    scores[:, :, 0] = torch.where(has_history, scores[:, :, 0], 0.0)
    cache = scores.softmax(dim=-1)
    warmup = torch.where(longest >= 2, 4.0, 24.0)
    mass = scores.new_tensor(MATCH_MASS)[longest] * (pos / (pos + warmup))
    return cache, successors, mass * has_history


def component_weights(logits, idx, logz, cache, successors, mass, *, temperatures=True, caching=True):
    """Return the marginal weight on each temperature and the in-context cache."""
    beta = logits.new_tensor(TEMPERATURE_INVERSES)
    strength = logits.new_tensor(CACHE_SCALES)
    prior_t = logits.new_tensor(TEMPERATURE_PRIOR if temperatures else (0, 0, 1, 0, 0))
    prior_c = logits.new_tensor(CACHE_PRIOR if caching else (1, 0, 0))
    log_prior = (prior_t[:, None] * prior_c[None, :]).log()
    lam = (mass.unsqueeze(-1) * strength).clamp_max_(0.86)

    target = idx[:, 1:]
    seen_logit = logits[:, :-1].gather(-1, target.unsqueeze(-1))
    base_observed = seen_logit * beta - logz[:, :-1]
    match = successors[:, None, :] == target[:, :, None]
    cache_observed = (cache[:, :-1] * match).sum(dim=-1)
    w = lam[:, :-1]
    obs = torch.logaddexp(base_observed.unsqueeze(-1) + torch.log1p(-w).unsqueeze(-2),
                          (cache_observed.unsqueeze(-1) * w).log().unsqueeze(-2))
    # Each match-strength band has a separate cache-strength prior. Jointly
    # marginalize the three cache strengths while sharing one temperature.
    # All cumulative sums stop at the observation of the current input token.
    band = (mass >= 0.075).long() + (mass >= 0.21).long()
    cache_gain = obs - base_observed.unsqueeze(-1)
    temp_gain = base_observed - base_observed[:, :, 2, None]
    def pool_evidence(mask):
        temp_evidence = F.pad((temp_gain*mask[...,None]).cumsum(dim=1), (0, 0, 1, 0))
        local = logits.new_zeros((*mass.shape, len(TEMPERATURE_INVERSES), len(CACHE_SCALES)))
        for g in range(3):
            chosen = mask & (band[:, :-1] == g)
            gain = cache_gain * chosen[:, :, None, None]
            c = F.pad(gain.cumsum(dim=1), (0, 0, 0, 0, 1, 0))
            marginal = torch.logsumexp(c + prior_c.log(), dim=-1)
            temp_evidence += marginal
            local += (c - marginal.unsqueeze(-1)) * (band == g)[:, :, None, None]
        log_joint = temp_evidence.unsqueeze(-1) + local + log_prior
        posterior = log_joint.flatten(2).softmax(-1).reshape(log_joint.shape)
        wt = (posterior * (1-lam).unsqueeze(-2)).sum(dim=-1)
        wc = (posterior * lam.unsqueeze(-2)).sum(dim=(-1, -2))
        log_marginal = torch.logsumexp(temp_evidence+prior_t.log(),dim=-1)
        return wt,wc,log_marginal

    # A second hypothesis has one calibration for each range of next-token
    # confidence. Both hypotheses receive only observations inside this prefix.
    log_peak = logits.amax(-1)-logz[:,:,2]
    level = (log_peak >= math.log(0.15)).long() + (log_peak >= math.log(0.55)).long()
    wt,wc,shared_evidence = pool_evidence(torch.ones_like(target,dtype=torch.bool))
    local_t = torch.zeros_like(wt)
    local_c = torch.zeros_like(wc)
    split_evidence = torch.zeros_like(wc)
    for k in range(3):
        when = level==k
        tw,cw,ev = pool_evidence(when[:,:-1])
        local_t += tw*when.unsqueeze(-1)
        local_c += cw*when
        split_evidence += ev
    choose_split = (split_evidence - shared_evidence + math.log(0.35/0.65)).sigmoid()
    return wt.lerp(local_t,choose_split.unsqueeze(-1)), wc.lerp(local_c,choose_split)


def decoder_probabilities(logits, logz, weight):
    log_coeff = weight.log() - logz
    if logits.is_cuda:
        from context_kernels import decoder_probs
        return decoder_probs(logits, log_coeff)
    result = torch.empty_like(logits)
    prob = result.flatten(0, 1)
    flat = logits.flatten(0, 1)
    coeff = log_coeff.flatten(0, 1)
    for start in range(0, len(flat), 256):
        end = min(len(flat), start+256)
        z = flat[start:end]
        summed = torch.zeros_like(z)
        for k, beta in enumerate(TEMPERATURE_INVERSES):
            summed += (beta * z + coeff[start:end, k, None]).exp()
        prob[start:end] = summed
    return result


def add_continuations(probabilities, cache, successors, mass):
    if probabilities.is_cuda:
        from context_kernels import add_cache
        return add_cache(probabilities,cache,successors,mass)
    index = successors.unsqueeze(1).expand_as(cache)
    probabilities.scatter_add_(-1,index,cache*mass.unsqueeze(-1))
    return probabilities


def readout(logits, hidden, idx, *, temperatures=True, caching=True):
    logz = vocabulary_normalizers(logits)
    cache, successors, mass = continuations(idx, hidden, logits)
    weight_t, weight_c = component_weights(logits, idx, logz, cache, successors, mass,
                                           temperatures=temperatures, caching=caching)
    probabilities = decoder_probabilities(logits, logz, weight_t)
    add_continuations(probabilities,cache,successors,weight_c)
    return probabilities.log_()
