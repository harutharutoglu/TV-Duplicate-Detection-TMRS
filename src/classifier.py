# `products` is needed by is_duplicate. run_experiments.py sets it once with:
#     from src import classifier
#     classifier.products = products
products = []

# ---- classifier: hard rules first, then Jaccard threshold
def jaccard(s, t): return len(s & t) / len(s | t)

def is_duplicate(i, j, reps, threshold, use_rules=True):
    a, b = products[i], products[j]
    if use_rules:
        if a["shop"] == b["shop"]: return False
        x, y = a["attr"], b["attr"]
        if x["brand"] and y["brand"] and x["brand"] != y["brand"]: return False
        if x["size"] and y["size"] and abs(x["size"] - y["size"]) > 1.5: return False
        if x["res"] and y["res"] and x["res"] != y["res"]: return False
        if x["type"] and y["type"] and x["type"] != y["type"]: return False
    return jaccard(reps[i], reps[j]) >= threshold

def predict(candidates, reps, threshold, use_rules=True):
    return {(i, j) for i, j in candidates if is_duplicate(i, j, reps, threshold, use_rules)}


def score_candidates(cands, reps):
    """Jaccard score for every candidate that passes the rules."""
    return {(i, j): jaccard(reps[i], reps[j])
            for i, j in cands if is_duplicate(i, j, reps, 0.0)}
