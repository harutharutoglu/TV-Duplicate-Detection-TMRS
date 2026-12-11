import numpy as np
from itertools import combinations
from collections import defaultdict


def minhash(token_sets, num_hashes=600, seed=42):
    vocab = {t: i for i, t in enumerate(sorted(set().union(*token_sets)))}
    prime = 2_147_483_647
    rng = np.random.default_rng(seed)
    a = rng.integers(1, prime, num_hashes)
    b = rng.integers(0, prime, num_hashes)

    sig = np.empty((num_hashes, len(token_sets)), dtype=np.int64)
    for j, toks in enumerate(token_sets):
        ids = np.array([vocab[t] for t in toks])
        sig[:, j] = ((np.outer(a, ids) + b[:, None]) % prime).min(axis=1)
    return sig

def lsh(sig, r):
    candidates = set()
    for band in range(sig.shape[0] // r):
        buckets = defaultdict(list)
        for j in range(sig.shape[1]):
            buckets[tuple(sig[band*r:(band+1)*r, j])].append(j)
        for ids in buckets.values():
            candidates.update(combinations(ids, 2))
    return candidates

def lsh_subset(sig, idx, r):
    """Run LSH on only the products in idx; return pairs in original indices."""
    local = lsh(sig[:, idx], r)
    return {(idx[a], idx[b]) for a, b in local}
