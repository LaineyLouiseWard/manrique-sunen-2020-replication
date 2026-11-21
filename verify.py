"""Fig. 4a of Manrique-Suñén et al. (2020): fair RPSS and fair RPS for terciles of week-2 (days
12-18) 2 m temperature over 35-65N, 240-280E, for the starts of each month of 2016, with
setup 5 (monthly climatology) and setup 7 (monthly running-window climatology), raw forecasts.

Writes results/fig4a_<reference source>.csv, with the values read off the published figure alongside.
"""
import csv

import numpy as np

from download import CFG, ROOT
from scores import box_mean, month_scores


def run():
    src = CFG["reference"]["source"]
    d = np.load(ROOT / CFG["paths"]["data"] / f"week2_{src}.npz")
    starts = d["starts"].astype(object)
    year = CFG["forecast"]["year"]
    in_year = np.array([i for i, s in enumerate(starts) if s.year == year])
    year_index = in_year if CFG["climatology"]["year_end"] == "shift" else None
    weighted = CFG["box_mean"]["area_weighted"]
    with open(ROOT / CFG["paths"]["paper_values"]) as fh:
        paper = {int(r["month"]): r for r in csv.DictReader(fh)}
    rows = []
    for month in range(1, 13):
        target = np.array([i for i in in_year if starts[i].month == month])
        for setup in (5, 7):
            rps, clim = month_scores(d["forecast"], d["observed"], target, setup,
                                     CFG["climatology"]["half_window"], year_index)
            p = paper[month]
            rows.append({
                "month": month, "setup": setup, "pairs": len(target) * d["forecast"].shape[1],
                "fair_rpss": round(box_mean(1 - rps / clim, d["lat"], weighted), 3),
                "paper_fair_rpss": float(p[f"fair_rpss_setup{setup}"]),
                "fair_rps": round(box_mean(rps, d["lat"], weighted), 3),
                "paper_fair_rps": float(p[f"fair_rps_setup{setup}"]),
                "clim_rps": round(box_mean(clim, d["lat"], weighted), 3),
                "paper_clim_rps": float(p["rps_climatology"]),
            })
    out = ROOT / CFG["paths"]["results"] / f"fig4a_{src}.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for setup in (5, 7):
        diff = np.array([r["fair_rpss"] - r["paper_fair_rpss"] for r in rows if r["setup"] == setup])
        print(f"setup {setup}: fair RPSS minus paper, mean {diff.mean():+.3f}, "
              f"mean absolute {np.abs(diff).mean():.3f}, largest {diff[np.abs(diff).argmax()]:+.3f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    run()
