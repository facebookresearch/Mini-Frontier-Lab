"""A causal mixture of temperatures and within-document continuation distributions.

The latent component is drawn once per document. Its posterior at position t uses only
tokens through t. Every component uses the same trained transformer.
"""
import torch
import torch.nn.functional as F

TEMPERATURES = (.76, .88, .95, 1., 1.09, 1.24)
TEMP_PRIOR = (.035, .105, .16, .47, .16, .07)
# (n-gram strength, nearest-neighbour strength, prior).
CACHE = [(0., 0., .31), (.55, 0., .15), (1., 0., .12),
         (0., .14, .10), (.55, .09, .19), (1., .21, .13)]
# The indices correspond to no match and to suffixes of 1, 2, 3, 4, 6, 8, 12, 16, 32 tokens.
SUFFIX_WEIGHT = (0., .045, .135, .265, .405, .565, .70, .81, .875, .93)


def _ids_at_positions(idx, positions):
    return idx.gather(1, positions.flatten(1)).view_as(positions)


def _suffix_cache(idx, allowed, distance, bos):
    """Most recent continuations of the longest matching token suffix, with exact comparisons."""
    batch, time = idx.shape
    equal = (idx[:, :, None] == idx[:, None, :]) & (idx[:, :, None] != bos)
    levels = equal.to(torch.uint8)
    matches = {1: equal}
    for level, (n, offset) in enumerate(((2, 1), (3, 2), (4, 2), (6, 4),
                                          (8, 4), (12, 8), (16, 8), (32, 16)), start=2):
        if n > time:
            break
        suffix = matches[offset]
        preceding = matches[n-offset]
        full = torch.zeros_like(equal)
        full[:, offset:, offset:] = suffix[:, offset:, offset:] & preceding[:, :-offset, :-offset]
        levels.masked_fill_(full, level)
        if n in (2, 4, 8, 16):
            matches[n] = full
    pos = torch.arange(time, device=idx.device, dtype=torch.int32)
    rank = levels.int() * (time+1) + pos
    rank.masked_fill_(~allowed | (levels == 0), -1)
    values, previous = rank.topk(min(8, time), dim=-1)
    best = (values[..., 0] // (time+1)).clamp_min(0).long()
    keep = (values >= 0) & (values // (time+1) == best.unsqueeze(-1))
    lag = (pos.view(1, time, 1) - previous).clamp_min(0)
    mass = (1 + lag.float()/256.).pow(-.35) * keep
    mass = mass / mass.sum(-1, keepdim=True).clamp_min(1.e-12)
    ids = _ids_at_positions(idx, torch.where(keep, (previous+1).clamp_max(time-1), 0))
    strength = torch.tensor(SUFFIX_WEIGHT, device=idx.device)[best]
    return ids, mass, strength


def _neural_cache(idx, hidden, allowed, distance):
    """Previous next-token contexts ranked by cosine similarity of final hidden states."""
    _, time = idx.shape
    keys = F.normalize(hidden.float(), dim=-1)
    if hidden.is_cuda:
        keys = keys.to(torch.bfloat16)
    sim = torch.bmm(keys, keys.transpose(1, 2)).float()
    # The small recency term also resolves ties in the reduced-precision dot products.
    sim -= .014 * torch.log1p(distance.clamp_min(0).float()/128.)
    sim.masked_fill_(~allowed, -3.)
    values, previous = sim.topk(min(32, time), dim=-1)
    keep = values > -2.
    best = values[..., :1]
    mass = (36.*(values-best)).exp() * keep
    mass = mass / mass.sum(-1, keepdim=True).clamp_min(1.e-12)
    ids = _ids_at_positions(idx, torch.where(keep, (previous+1).clamp_max(time-1), 0))
    strength = (.16 + .84*((best.squeeze(-1)-.18)/.55).clamp(0., 1.)) * keep[..., 0]
    return ids, mass, strength


def _log_partitions(logits, inv_temp):
    if logits.is_cuda:
        from context_kernels import log_partitions
        return log_partitions(logits, TEMPERATURES)
    flat = logits.flatten(0, 1)
    rows = [torch.stack([torch.logsumexp(block*value, -1) for value in inv_temp], -1)
            for block in flat.split(128)]
    return torch.cat(rows).view(*logits.shape[:2], -1)


def _softmax_mixture(logits, logz, coeff, inv_temp):
    if logits.is_cuda:
        from context_kernels import softmax_mixture
        return softmax_mixture(logits, logz, coeff, TEMPERATURES)
    flat = logits.flatten(0, 1)
    out = torch.empty_like(flat)
    for start in range(0, flat.shape[0], 128):
        sl = slice(start, start+128)
        z, a = logz.flatten(0, 1)[sl], coeff.flatten(0, 1)[sl]
        result = torch.zeros_like(flat[sl])
        for i, value in enumerate(inv_temp):
            result += (flat[sl]*value - z[:, i, None]).exp() * a[:, i, None]
        out[sl] = result
    return out.view_as(logits)


def _predict(logits, hidden, idx, bos):
    batch, time = idx.shape
    pos = torch.arange(time, device=idx.device)
    distance = pos[:, None] - pos[None, :]
    doc = (idx == bos).cumsum(1)
    allowed = (distance > 0) & (doc[:, :, None] == doc[:, None, :])
    ng_ids, ng_mass, ng_strength = _suffix_cache(idx, allowed, distance, bos)
    nn_ids, nn_mass, nn_strength = _neural_cache(idx, hidden, allowed, distance)
    cache = logits.new_tensor(CACHE)
    ng_mix = ng_strength.unsqueeze(-1) * cache[:, 0]
    nn_mix = (1.-ng_mix) * nn_strength.unsqueeze(-1) * cache[:, 1]
    base_mix = 1. - ng_mix - nn_mix

    inv = logits.new_tensor(TEMPERATURES).reciprocal()
    logz = _log_partitions(logits, inv)
    # The final dummy observation has no successor to condition. Its likelihood is discarded.
    observed = torch.cat((idx[:, 1:], idx[:, -1:]), dim=1)
    observed_logits = logits.gather(-1, observed.unsqueeze(-1))
    logp = observed_logits*inv - logz
    ng_obs = (ng_mass * (ng_ids == observed.unsqueeze(-1))).sum(-1)
    nn_obs = (nn_mass * (nn_ids == observed.unsqueeze(-1))).sum(-1)
    cache_obs = ng_obs.unsqueeze(-1)*ng_mix + nn_obs.unsqueeze(-1)*nn_mix
    likelihood = (logp.exp().unsqueeze(-1)*base_mix.unsqueeze(-2) + cache_obs.unsqueeze(-2))
    # Ratios against a shared component avoid accumulating large common negative log-likelihoods.
    evidence = likelihood.clamp_min(1.e-33).log() - logp[:, :, 3, None, None]
    evidence = evidence.flatten(2)
    prefix = torch.cat((torch.zeros_like(evidence[:, :1]), evidence[:, :-1].cumsum(1)), dim=1)
    start = torch.where(idx == bos, pos, 0).cummax(1).values
    prefix = prefix - prefix.gather(1, start.unsqueeze(-1).expand_as(prefix))
    prior = logits.new_tensor(TEMP_PRIOR)[:, None] * cache[None, :, 2]
    # Reserve three quarters of the document prior for the unmodified transformer.
    prior = .25 * prior
    prior[3, 0] += .75
    # The useful temperature and tendency to repeat can change within a web page.
    # Compare a document-wide posterior with posteriors based on recent tokens.
    logprior = prior.flatten().log()
    histories = [prefix]
    for window in (48, 192, 768):
        earlier = torch.maximum(start, pos-window)
        histories.append(prefix - prefix.gather(1, earlier.unsqueeze(-1).expand_as(prefix)))
    states = (torch.stack(histories, dim=2)+logprior).softmax(-1)
    realized = (states*likelihood.flatten(2).unsqueeze(2)).sum(-1).clamp_min(1.e-33).log()
    realized -= realized[:, :, :1].clone()
    cumulative = torch.cat([torch.zeros_like(realized[:, :1]), realized[:, :-1].cumsum(1)], 1)
    cumulative = cumulative - cumulative.gather(1, start.unsqueeze(-1).expand_as(cumulative))
    weights = (cumulative + logits.new_tensor([.53,.14,.18,.15]).log()).softmax(-1)
    posterior = (states*weights.unsqueeze(-1)).sum(2).view(batch, time, len(TEMPERATURES), len(CACHE))
    coeff = (posterior * base_mix.unsqueeze(-2)).sum(-1)
    style = posterior.sum(-2)
    ng_coeff = (style * ng_mix).sum(-1, keepdim=True)
    nn_coeff = (style * nn_mix).sum(-1, keepdim=True)
    result = _softmax_mixture(logits, logz, coeff, inv)
    result.scatter_add_(-1, ng_ids, ng_mass*ng_coeff)
    result.scatter_add_(-1, nn_ids, nn_mass*nn_coeff)
    from document_vocabulary import predict as predict_vocabulary
    return predict_vocabulary(result, idx, bos)


def predict(logits, hidden, idx, bos):
    batch, time = idx.shape
    rows = max(1, 16_777_216 // (time*time))
    if batch <= rows:
        return _predict(logits.contiguous(), hidden, idx, bos)
    result = torch.empty_like(logits)
    for start in range(0, batch, rows):
        sl = slice(start, start+rows)
        result[sl] = _predict(logits[sl].contiguous(), hidden[sl], idx[sl], bos)
    return result
