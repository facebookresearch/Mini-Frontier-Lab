"""Question-only near-duplicate screen for the supplied development panels."""
import math
import re
from collections import Counter

import numpy as np
from scipy.sparse import csr_matrix


def features(text):
    # Preserve Chinese characters and math tokens when TeX delimiters vary.
    words = re.findall(r"[a-z]+|\d+|[\u3400-\u9fff]|[+*/^=<>-]",text.lower())
    return Counter(words) + Counter(a+"__"+b for a,b in zip(words,words[1:]))


def excluded_neighbors(train, dev, aime):
    texts = train+dev+aime
    docs = [features(text) for text in texts]
    df = Counter()
    for doc in docs:
        df.update(doc.keys())
    vocab = {k:j for j,k in enumerate(df)}
    starts,ids,values = [0],[],[]
    for doc in docs:
        scores = [(1+math.log(f))*math.log(1+len(docs)/df[k]) for k,f in doc.items()]
        norm = max(np.linalg.norm(scores),1e-30)
        ids.extend(vocab[k] for k in doc)
        values.extend(s/norm for s in scores)
        starts.append(len(ids))
    matrix = csr_matrix((np.asarray(values,dtype=np.float32),ids,starts),shape=(len(docs),len(vocab)))
    n = len(train)
    similarities = (matrix[n:]@matrix[:n].T).toarray()
    bad_dev = similarities[:len(dev)].max(axis=0)>=0.58
    bad_aime = similarities[len(dev):].max(axis=0)>=0.45
    return set(map(int,np.flatnonzero(bad_dev|bad_aime)))
