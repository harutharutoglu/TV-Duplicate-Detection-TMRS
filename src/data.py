import json
import re
from itertools import combinations
from collections import defaultdict


def clean_key(k):
    return k.strip().rstrip(":").strip().lower()


def load_products(path="data/TVs-all-merged.json"):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    products = [p for group in data.values() for p in group]
    print("The total number of products in the dataset is: " + str(len(products)))  # 1624

    for p in products:
        p["featuresMap"] = {clean_key(k): v for k, v in p["featuresMap"].items()}
    return products



def clean(s):
    s = s.lower()
    # normalise the different quote characters and the HTML entity to "
    s = s.replace("“", '"').replace("”", '"').replace("″", '"').replace("&#34;", '"')
    # inch variants -> 'inch' (also removes spaces and hyphens in front of the unit)
    s = re.sub(r'[\s-]*(?:inches\b|inch\b|(?<![a-z])in\.|")', 'inch', s)
    # hertz variants -> 'hz'
    s = re.sub(r'[\s-]*(?:hertz\b|hz\b)', 'hz', s)
    # remove shop names that appear in titles
    for w in ("newegg.com", "thenerds.net", "best buy", "amazon.com"):
        s = s.replace(w, " ")
    return " ".join(s.split())


def load_true_pairs(products):
    # NOTE: this is the ONLY place where the modelID field is read. It is used
    # to build the gold labels (training and evaluation), never as a feature.
    groups = defaultdict(list)
    for i, p in enumerate(products):
        groups[p["modelID"]].append(i)

    true_pairs = {pair for ids in groups.values() for pair in combinations(ids, 2)}
    print("The number of true pairs of duplicates in the dataset is: " + str(len(true_pairs)))  # should be 399
    return true_pairs

