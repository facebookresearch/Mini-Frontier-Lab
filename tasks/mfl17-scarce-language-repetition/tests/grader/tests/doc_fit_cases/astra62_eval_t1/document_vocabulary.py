"""Document-local vocabulary correction for an autoregressive probability distribution.

For each token type, compare its observed count with the sum of its predicted
probabilities. Both sums span only predictions whose successor is already known.
Mix two strengths of this correction with the base model using prefix likelihoods.
"""
import torch

PRIOR = (.68, .12, .20)
SMOOTH = (.75, 5.)


def _cpu(prob, ids):
    batch, time, vocab = prob.shape
    expected = prob.new_zeros((batch, vocab))
    count = torch.zeros_like(expected)
    log_weight = prob.new_tensor(PRIOR).log().expand(batch, 3).clone()
    out = torch.empty_like(prob)
    for t in range(time):
        p = prob[:, t]
        odds = [((count+a)/(expected+a)).clamp(.15, 8.) for a in SMOOTH]
        normalizers = [(p*f).sum(-1, keepdim=True) for f in odds]
        w = log_weight.softmax(-1)
        out[:, t] = (p*(w[:, :1] + w[:, 1:2]*odds[0]/normalizers[0]
                        + w[:, 2:]*odds[1]/normalizers[1])).clamp_min(1.e-33).log()
        if t+1 < time:
            y = ids[:, t+1:t+2]
            for k, (f, z) in enumerate(zip(odds, normalizers), 1):
                log_weight[:, k:k+1] += (f.gather(1, y)/z).log()
            expected += p
            count.scatter_add_(1, y, torch.ones_like(y, dtype=count.dtype))
    return out


def _segment(prob, ids):
    if prob.is_cuda:
        from vocabulary_kernels import correct
        return correct(prob, ids, PRIOR, SMOOTH)
    return _cpu(prob, ids)


def predict(prob, ids, bos):
    prob, ids = prob.contiguous(), ids.contiguous()
    if ids.shape[1] <= 1:
        return prob.clamp_min(1.e-33).log()
    if not (ids[:, 1:] == bos).any():
        return _segment(prob, ids)
    out = torch.empty_like(prob)
    for row in range(ids.size(0)):
        bounds = [0, *((ids[row, 1:] == bos).nonzero().flatten()+1).tolist(), ids.shape[1]]
        for begin, end in zip(bounds, bounds[1:]):
            out[row:row+1, begin:end] = _segment(prob[row:row+1, begin:end], ids[row:row+1, begin:end])
    return out
