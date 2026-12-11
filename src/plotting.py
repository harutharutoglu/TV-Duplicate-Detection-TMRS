import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

STYLE = {   # colour + marker + linestyle, so it also reads in greyscale
    "ours":  dict(color="#257de0", marker="o", ls="-",  lw=2.0, label="Proposed (attributes + model-word n-grams)"),
    "MSMP":  dict(color="#f47230", marker="s", ls="--", lw=2.0, label="MSMP (title model words)"),
    "MSMP+": dict(color="#00b894", marker="^", ls=":",  lw=2.0, label="MSMP+ (title + value model words)"),
}
INK, MUTED, GRID = "#191919", "#666666", "#efefef"

def summarise(df, metric):
    g = df.groupby("r")
    return g["test_fraction"].mean(), g[metric].mean(), g[metric].std().fillna(0)

def plot_results(results, out="lsh_results", prefix="test"):
    panels = [("PC",  f"{prefix}_PC",  "Pair completeness (PC)"),
              ("PQ",  f"{prefix}_PQ",  "Pair quality (PQ)"),
              ("F1*", f"{prefix}_F1*", "F1*-measure"),
              ("F1",  f"{prefix}_F1",  "F1-measure")]
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.4), constrained_layout=True)
    for ax, (_, col, ylabel) in zip(axes.ravel(), panels):
        for name, df in results.items():
            frac, mean, sd = summarise(df, col)
            s = STYLE[name]
            ax.plot(frac, mean, markersize=5.5, markeredgecolor="white", markeredgewidth=0.8, **s)
            ax.fill_between(frac, (mean - sd).clip(lower=0), mean + sd,
                            color=s["color"], alpha=0.12, lw=0)       # ±1 SD over bootstraps
        ax.set_xscale("log")
        ax.set_ylim(0, 1)
        ax.set_xlabel("Fraction of comparisons", color=INK)
        ax.set_ylabel(ylabel, color=INK)
        ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"): ax.spines[sp].set_color("#c8c8c8")
        ax.tick_params(colors=MUTED)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=3, frameon=False, labelcolor=INK)
    fig.savefig(f"{out}.png", dpi=200); fig.savefig(f"{out}.pdf")
    return fig

def summary_table(results, targets=(0.001, 0.003, 0.01, 0.03)):
    """PC / PQ / F1* / F1 of each method, interpolated at fixed fractions of comparisons."""
    import numpy as np
    rows = []
    for name, df in results.items():
        g = df.groupby("r").mean(numeric_only=True).sort_values("test_fraction")
        for t in targets:
            rows.append({"method": name, "fraction": t,
                         **{k: float(np.interp(t, g["test_fraction"], g[f"test_{k}"]))
                            for k in ("PC", "PQ", "F1*", "F1")}})
    return pd.DataFrame(rows).round(3)
