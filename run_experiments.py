import sys

from src import classifier
from src.data import load_products, load_true_pairs
from src.attributes import add_attributes
from src.representations import (representation, msmp_representation, build_msmp_plus,
                                 msmp_clean_representation, build_msmp_plus_clean)
from src.lsh import minhash
from src.evaluation import bootstrap, compare_auc, auc_table
from src.plotting import STYLE, plot_results, summary_table

R = [2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 30]
N_BOOT = 20
SEED = 0

if __name__ == "__main__":
    data_path = sys.argv[1] if len(sys.argv) > 1 else "data/TVs-all-merged.json"
    products = load_products(data_path)
    add_attributes(products)
    true_pairs = load_true_pairs(products)
    classifier.products = products          # is_duplicate reads this list

    lsh_reps = {
        "ours":          [representation(p) for p in products],
        "MSMP":          [msmp_representation(p) for p in products],        # as published
        "MSMP (clean)":  [msmp_clean_representation(p) for p in products],
        "MSMP+":         build_msmp_plus(products),                         # as published
        "MSMP+ (clean)": build_msmp_plus_clean(products),
    }
    score_reps = lsh_reps["ours"]          # one common scorer (same Jaccard + rules) for every method

    STYLE.update({
        "MSMP":          dict(color="#f47230", marker="s", ls="--", lw=1.4, alpha=0.55, label="MSMP (as published)"),
        "MSMP (clean)":  dict(color="#f47230", marker="s", ls="-",  lw=2.0, label="MSMP (this paper's cleaning)"),
        "MSMP+":         dict(color="#00b894", marker="^", ls=":",  lw=1.4, alpha=0.55, label="MSMP+ (as published)"),
        "MSMP+ (clean)": dict(color="#00b894", marker="^", ls="-.", lw=2.0, label="MSMP+ (this paper's cleaning)"),
    })
    STYLE["ours"]["label"] = "Attribute + n-gram (proposed)"
    DISPLAY = {"ours": "Attribute + n-gram (proposed)"}

    
    results5 = {name: bootstrap(products, true_pairs, score_reps, minhash(reps),
                                r_values=R, n_boot=N_BOOT, seed=SEED)
                for name, reps in lsh_reps.items()}
    plot_results(results5, out="lsh_results_five")
    print(summary_table(results5).to_string(index=False))

    

def show(df, cols=("method", "vs")):
    df = df.copy()
    for c in cols:
        if c in df.columns:
            df[c] = df[c].replace(DISPLAY)
    return df.to_string(index=False)

print(show(summary_table(results5)))
print(show(auc_table(results5)))
print(show(compare_auc(results5, reference="ours")))
