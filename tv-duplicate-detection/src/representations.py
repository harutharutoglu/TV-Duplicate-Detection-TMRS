import re

from src.data import clean

# ---- representation
STOP = {"hdtv", "tv", "class", "diag", "series", "with", "the", "and", "smart"}
def ngrams(w, k=3):
    return {w[i:i+k] for i in range(len(w) - k + 1)} if len(w) >= k else {w}

UNIT = re.compile(r"^\d+(\.\d+)?(inch|hz|p|i|k|d|w|v)$")

def representation(p, k=3):
    toks = {f"{key}:{v}" for key, v in p["attr"].items()
            if key in ("brand", "size", "hz", "res") and v is not None}
    for w in re.findall(r"[a-z0-9]+", clean(p["title"])):
        if w in STOP: continue
        if (re.search(r"\d", w) and re.search(r"[a-z]", w)
                and not UNIT.match(w) and len(w) >= 4):
            toks |= ngrams(w, k)
    return toks


#baselines
MW_TITLE = re.compile(r"[a-zA-Z0-9]*(?:(?:[0-9]+[^0-9, ]+)|(?:[^0-9, ]+[0-9]+))[a-zA-Z0-9]*")
MW_VALUE_NUM = re.compile(r"^\d+(?:\.\d+)?[a-zA-Z]*$")      # '41.7', '20.8lbs'

def title_model_words(text):
    """Tokens that mix digits and non-digits, e.g. '120hz', '32sl410u' (paper's regex)."""
    return {m.group(0) for tok in text.split() for m in MW_TITLE.finditer(tok)}

# ---- Baseline 1: MSMP [6] -- model words of the title only
def msmp_representation(p):
    return title_model_words(p["title"].lower())

# ---- Baseline 2: MSMP+ [7] -- cleaned titles + values + title words found in values
def value_model_words(p):
    """Numeric-looking values with the unit removed: '20.8 lbs' -> '20.8'."""
    out = set()
    for v in p["featuresMap"].values():
        for tok in clean(str(v)).split():
            if MW_VALUE_NUM.match(tok):
                out.add(re.match(r"\d+(?:\.\d+)?", tok).group(0))
    return out

def build_msmp_plus(products):
    title_mws = [title_model_words(clean(p["title"])) for p in products]
    vocab_title = set().union(*title_mws)
    reps = []
    for p, tmw in zip(products, title_mws):
        vals = {t for v in p["featuresMap"].values() for t in clean(str(v)).split()}
        reps.append(tmw | value_model_words(p) | (vals & vocab_title))
    return reps


# ---------- stronger baselines: same cleaning as our method ----------
def title_mw_clean(p):
    """Title model words after the same cleaning as our method."""
    toks = [t.strip(".") for t in re.findall(r"[a-z0-9.]+", clean(p["title"]))]
    mws = {t for t in toks if MW_TITLE.fullmatch(t) and re.search(r"\d", t) and re.search(r"[a-z]", t)}
    return {t for t in mws if not re.fullmatch(r"\d{4,}inch", t)}   # Best Buy's mangled fraction sizes

def msmp_clean_representation(p):
    """MSMP [6] + our cleaning."""
    return title_mw_clean(p) or {"∅"}                                # MinHash needs a non-empty set

def build_msmp_plus_clean(products):
    """MSMP+ [7] + our cleaning. Value model words: DECIMAL numbers only (as the paper's text says),
    unit removed, and long ID-like numbers (UPC etc.) skipped."""
    title_mws = [title_mw_clean(p) for p in products]
    vocab_title = set().union(*title_mws)
    reps = []
    for p, tmw in zip(products, title_mws):
        vals_tokens, vals_num = set(), set()
        for v in p["featuresMap"].values():
            for tok in clean(str(v)).split():
                tok = tok.strip(".")
                vals_tokens.add(tok)
                m = re.fullmatch(r"(\d+\.\d+)[a-z]*", tok)           # decimals only
                if m: vals_num.add(m.group(1))
        reps.append((tmw | vals_num | (vals_tokens & vocab_title)) or {"∅"})
    return reps
