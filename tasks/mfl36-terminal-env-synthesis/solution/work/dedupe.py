import re, math, numpy as np
from collections import Counter
STOP = set("""a an the and or of to in for with on by from into that this is are be as at it its their must you your
will each all any not no if then than when which where while should may can only also more most other such these those
file files output input line lines value values field fields task tests test using use used given following example""".split())
def toks(s):
    return [w for w in re.findall(r"[a-z][a-z0-9_]+", s.lower()) if w not in STOP and len(w) > 2]
def tfidf_matrix(texts):
    docs = [Counter(toks(t)) for t in texts]
    df = Counter(w for d in docs for w in d)
    n = len(docs)
    vocab = {w: i for i, w in enumerate(w for w, c in df.items() if c >= 2)}
    M = np.zeros((n, len(vocab)), dtype=np.float32)
    for i, d in enumerate(docs):
        for w, c in d.items():
            j = vocab.get(w)
            if j is not None:
                M[i, j] = (1 + math.log(c)) * math.log(n / df[w])
    M /= np.linalg.norm(M, axis=1, keepdims=True) + 1e-9
    return M
def similar_pairs(texts, thr=0.5):
    M = tfidf_matrix(texts)
    S = M @ M.T
    np.fill_diagonal(S, 0)
    pairs = [(i, j, float(S[i, j])) for i in range(len(texts)) for j in range(i + 1, len(texts)) if S[i, j] >= thr]
    return sorted(pairs, key=lambda x: -x[2]), S
