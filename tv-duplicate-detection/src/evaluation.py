import numpy as np
import pandas as pd

from src.lsh import lsh_subset
from src.classifier import score_candidates


def evaluate(candidates, true_pairs, n):
    found = len(candidates & true_pairs)
    pq = found / len(candidates) if candidates else 0
    pc = found / len(true_pairs) if true_pairs else 0
    f1_star = 2 * pq * pc / (pq + pc) if pq + pc else 0
    fraction = len(candidates) / (n * (n - 1) / 2)
    return {"PQ": pq, "PC": pc, "F1*": f1_star, "fraction": fraction}


def f1_score(predicted, true_pairs):
    tp = len(predicted & true_pairs)
    return 2 * tp / (len(predicted) + len(true_pairs)) if true_pairs else 0


def best_threshold(scores, truth, grid):
    best = (-1, grid[0])
    for th in grid:
        pred = {p for p, s in scores.items() if s >= th}
        best = max(best, (f1_score(pred, truth), th))
    return best[1]


def draw_split(n, rng, pairs_arr, full_density, stratify=True, tol=0.10, max_tries=500):
    """One bootstrap draw. With stratify=True, redraw until BOTH the train and the test split
    have a true-pair density (true pairs / possible pairs) within tol of the full data's."""
    for _ in range(max_tries):
        train = np.unique(rng.integers(0, n, size=n))
        in_tr = np.zeros(n, bool); in_tr[train] = True
        test = np.flatnonzero(~in_tr)
        if not stratify:
            return train, test
        d_tr = (in_tr[pairs_arr[:, 0]] & in_tr[pairs_arr[:, 1]]).sum() / (len(train) * (len(train) - 1) / 2)
        in_te = ~in_tr
        d_te = (in_te[pairs_arr[:, 0]] & in_te[pairs_arr[:, 1]]).sum() / (len(test) * (len(test) - 1) / 2)
        if abs(d_tr / full_density - 1) <= tol and abs(d_te / full_density - 1) <= tol:
            return train, test
    return train, test                                  # fall back to the last draw

def bootstrap(products, true_pairs, reps, sig, r_values, n_boot=5, seed=0,
              grid=np.arange(0.30, 0.96, 0.01), stratify=True, tol=0.10):
    n = len(products)
    rng = np.random.default_rng(seed)
    pairs_arr = np.array(sorted(true_pairs))
    full_density = len(true_pairs) / (n * (n - 1) / 2)
    rows = []
    for b in range(n_boot):
        train, test = draw_split(n, rng, pairs_arr, full_density, stratify, tol)
        train_set, test_set = set(train.tolist()), set(test.tolist())
        tr_true = {p for p in true_pairs if p[0] in train_set and p[1] in train_set}
        te_true = {p for p in true_pairs if p[0] in test_set and p[1] in test_set}
        for r in r_values:
            tr_cands = lsh_subset(sig, train, r)
            tr_scores = score_candidates(tr_cands, reps)
            th = best_threshold(tr_scores, tr_true, grid)            # tuned on TRAIN only
            te_cands = lsh_subset(sig, test, r)
            te_scores = score_candidates(te_cands, reps)
            row = {"boot": b, "r": r, "threshold": th,
                   "n_train_pairs": len(tr_true), "n_test_pairs": len(te_true)}
            for tag, cands, scores, truth, size in (
                    ("train", tr_cands, tr_scores, tr_true, len(train)),
                    ("test",  te_cands, te_scores, te_true, len(test))):
                m = evaluate(cands, truth, size)
                pred = {p for p, s in scores.items() if s >= th}
                tp = len(pred & truth)
                row.update({f"{tag}_{k}": v for k, v in m.items()})   # PQ, PC, F1*, fraction
                row[f"{tag}_precision"] = tp / len(pred) if pred else 0
                row[f"{tag}_recall"] = tp / len(truth) if truth else 0
                row[f"{tag}_F1"] = f1_score(pred, truth)
            rows.append(row)
    return pd.DataFrame(rows)
