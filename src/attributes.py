import re

from src.data import clean

BRANDS = set()
def norm_brand(b): return re.sub(r"[^a-z0-9]", "", b.lower())


def build_brands(products):
    for p in products:
        b = p["featuresMap"].get("brand") or p["featuresMap"].get("brand name")
        if b: BRANDS.add(norm_brand(b))
    BRANDS.discard("")

def first_number(s, pattern):
    m = re.search(pattern, s)
    return m.group(1) if m else None

def get_brand(p):
    f = p["featuresMap"]
    b = f.get("brand") or f.get("brand name")
    if b: return norm_brand(b)
    for w in re.findall(r"[a-z0-9]+", p["title"].lower()):   # fall back to the title
        if w in BRANDS: return w
    return None

def get_size(p):
    t = clean(p["title"]).replace("inch", " inch")
    m = re.search(r'(\d{2,3}(?:\.\d)?)\s*(?:inch|")', t)
    if m: return float(m.group(1))
    for k in ("screen size class", "screen size", "screen size (measured diagonally)"):
        v = p["featuresMap"].get(k)
        if v and (x := first_number(v, r"(\d{2,3}(?:\.\d)?)")): return float(x)
    return None

def get_hz(p):
    x = first_number(p["title"].lower(), r"\b(\d{2,3})\s*hz")
    if x: return int(x)
    for k in ("screen refresh rate", "refresh rate"):
        v = p["featuresMap"].get(k)
        if v and (x := first_number(v, r"(\d{2,3})")): return int(x)
    return None

def get_res(p):
    x = first_number(p["title"].lower(), r"\b(2160|1080|720|480)\s*[pi]\b")
    if x: return x
    v = p["featuresMap"].get("vertical resolution")
    return first_number(v, r"(2160|1080|720|480)") if v else None

def get_type(p):
    t = clean(p["title"]) + " " + p["featuresMap"].get("tv type", "").lower()
    for k in ("plasma", "led", "lcd"):
        if re.search(r"\b" + k, t): return k
    return None


def add_attributes(products):
    build_brands(products)
    for p in products:
        p["attr"] = {"brand": get_brand(p), "size": get_size(p), "hz": get_hz(p),
                     "res": get_res(p), "type": get_type(p)}
