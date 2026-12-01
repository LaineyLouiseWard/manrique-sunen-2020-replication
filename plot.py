"""Draw Fig. 4a in the published layout (R base graphics look) from results/fig4a_<source>.csv.

results/fig4a_<source>.png           this reproduction
results/fig4a_vs_paper_<source>.png  the same, with the values read off the published figure as circles
"""
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

from download import CFG, ROOT

RED = "#FF0000"
SRC = CFG["reference"]["source"]
REF_LABEL = {"era-interim": "ERA\u2212I", "era5": "ERA5"}[SRC]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
# The paper's figure uses R's default Helvetica; take the first Helvetica-like font installed.
HELVETICA = ["Helvetica", "Nimbus Sans", "Arial", "Liberation Sans", "DejaVu Sans"]
FONT = next(f for f in HELVETICA if f in {x.name for x in font_manager.fontManager.ttflist})
plt.rcParams.update({"font.family": FONT, "mathtext.default": "regular",
                     "font.size": 9, "axes.linewidth": 0.8, "xtick.major.width": 0.8,
                     "ytick.major.width": 0.8, "xtick.direction": "out", "ytick.direction": "out"})


def load():
    with open(ROOT / CFG["paths"]["results"] / f"fig4a_{SRC}.csv") as fh:
        rows = list(csv.DictReader(fh))
    get = lambda col, s: np.array([float(r[col]) for r in rows if int(r["setup"]) == s])
    return {k: (get(k, 5), get(k, 7)) for k in
            ("fair_rpss", "paper_fair_rpss", "fair_rps", "paper_fair_rps", "clim_rps")}


def r_points(ax, x, y, ls, f=0.22):
    """R type = "b" with pch = "R": the letter at each point, line segments in the gaps (f = gap fraction)."""
    for x0, x1, y0, y1 in zip(x[:-1], x[1:], y[:-1], y[1:]):
        ax.plot([x0 + f * (x1 - x0), x1 - f * (x1 - x0)], [y0 + f * (y1 - y0), y1 - f * (y1 - y0)],
                color=RED, lw=0.8, ls=ls)
    for xi, yi in zip(x, y):
        ax.text(xi, yi, "R", color=RED, ha="center", va="center", fontsize=8)


def draw(v, with_paper, path, legend=True, rps=True):
    x = np.arange(1, 13)
    fig, ax = plt.subplots(figsize=(7.2, 2.7))
    fig.subplots_adjust(left=0.1, right=0.88, top=0.93, bottom=0.12)
    ax.set_ylim(-0.04, 1.04)
    ax.set_xlim(0.56, 12.44)
    ax.set_yticks(np.arange(0, 1.01, 0.2), [f"{t:.1f}" for t in np.arange(0, 1.01, 0.2)], rotation=90, va="center")
    ax.set_xticks(x, MONTHS)
    for side in ("left", "top", "bottom"):            # full box, as in the published figure
        ax.spines[side].set_visible(True)
    ax.spines["right"].set_visible(False)             # the red right-hand axis is drawn by the twin axes
    ax.set_ylabel("Fair RPSS", fontsize=12, fontweight="bold")
    l5, = ax.plot(x, v["fair_rpss"][0], color="k", lw=1.1)
    l7, = ax.plot(x, v["fair_rpss"][1], color="k", lw=1.5, ls=(0, (0.6, 3.2)), dash_capstyle="round")
    # legend text as printed in the paper, which shows its hyphens as minus signs
    handles = [(l5, "ECMWF−Ext−ENS monthly clim"), (l7, "ECMWF−Ext−ENS monthly clim running window")]
    if with_paper:
        p, = ax.plot(x, v["paper_fair_rpss"][0], "o", mfc="none", mec="0.45", ms=4.5)
        ax.plot(x, v["paper_fair_rpss"][1], "o", mfc="none", mec="0.45", ms=4.5)
        handles.append((p, "Published values (read off the figure)"))
    if legend:
        ax.legend(*zip(*handles), loc="upper left", bbox_to_anchor=(0.0, 1.02), frameon=False, fontsize=7.5,
                  handlelength=2.6)

    ax.text(-0.02, 1.05, "a)", transform=ax.transAxes, fontsize=9)
    if not rps:                                       # the two fair RPSS lines only, in a closed box
        ax.spines["right"].set_visible(True)
        fig.savefig(path, dpi=200)
        plt.close(fig)
        return

    ar = ax.twinx()
    ar.set_ylim(-0.026, 0.676)
    for side in ("top", "left", "bottom"):
        ar.spines[side].set_visible(False)
    ar.spines["right"].set_visible(True)
    ar.spines["right"].set_color(RED)
    ar.tick_params(axis="y", colors=RED)
    ar.set_yticks(np.arange(0, 0.61, 0.2), [f"{t:.1f}" for t in np.arange(0, 0.61, 0.2)], rotation=90, va="center")
    ar.set_ylabel("Fair RPS", fontsize=12, fontweight="bold", color=RED)
    r5, = ar.plot(x, v["fair_rps"][0], color=RED, lw=0.8)
    r7, = ar.plot(x, v["fair_rps"][1], color=RED, lw=1.2, ls=(0, (1, 2.5)))
    r_points(ar, x, v["clim_rps"][0], "-")
    r_points(ar, x, v["clim_rps"][1], (0, (1, 2.5)))
    if with_paper:
        ar.plot(x, v["paper_fair_rps"][0], "o", mfc="none", mec=(1, 0.55, 0.55), ms=4.5)
        ar.plot(x, v["paper_fair_rps"][1], "o", mfc="none", mec=(1, 0.55, 0.55), ms=4.5)
    rc5, = ar.plot([], [], color=RED, lw=0.8, marker="$R$", ms=4.5, mew=0.3)
    rc7, = ar.plot([], [], color=RED, lw=0.8, ls=(0, (1, 2.5)), marker="$R$", ms=4.5, mew=0.3)
    if legend:
        leg = ar.legend([r5, r7, rc5, rc7], ["ECMWF−Ext−ENS monthly clim",
                                             "ECMWF−Ext−ENS monthly clim running window",
                                             f"Reference: {REF_LABEL} monthly clim",
                                             f"Reference: {REF_LABEL} monthly clim running window"],
                        loc="upper right", bbox_to_anchor=(1.0, 1.02), frameon=False, fontsize=7.5,
                        handlelength=2.6)
        for t in leg.get_texts():
            t.set_color(RED)
    fig.savefig(path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    v = load()
    out = ROOT / CFG["paths"]["results"]
    draw(v, False, out / f"fig4a_{SRC}.png")
    draw(v, True, out / f"fig4a_vs_paper_{SRC}.png")
    print(f"wrote {out / f'fig4a_{SRC}.png'} and {out / f'fig4a_vs_paper_{SRC}.png'}")
