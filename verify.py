"""Fig. 4 of Manrique-Suñén et al. (2020) for week-2 (days 12-18) 2 m temperature over 35-65N, 240-280E, for the
starts of each month of 2016, with setup 5 (monthly climatology) and setup 7 (monthly running-window climatology),
raw forecasts: (a) fair RPSS and fair RPS for terciles; (b) fair CRPSS and fair CRPS.

Writes results/fig4a_<reference source>.csv and results/fig4b_<reference source>.csv, with the values read off the
published figure alongside.
"""
import csv

import numpy as np

from download import CFG, ROOT
from scores import box_mean, month_crps, month_scores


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
    with open(ROOT / CFG["paths"]["paper_values_4b"]) as fh:
        paper_b = {int(r["month"]): r for r in csv.DictReader(fh)}
    rows, rows_b = [], []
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
            crps, clim_crps = month_crps(d["forecast"], d["observed"], target, setup,
                                         CFG["climatology"]["half_window"], year_index)
            rows_b.append({
                "month": month, "setup": setup, "pairs": len(target) * d["forecast"].shape[1],
                "fair_crpss": round(box_mean(1 - crps / clim_crps, d["lat"], weighted), 3),
                "paper_fair_crpss": float(paper_b[month][f"fair_crpss_setup{setup}"]),
                "fair_crps": round(box_mean(crps, d["lat"], weighted), 3),
                "clim_crps": round(box_mean(clim_crps, d["lat"], weighted), 3),
            })
    for panel, rs, score in (("a", rows, "fair_rpss"), ("b", rows_b, "fair_crpss")):
        out = ROOT / CFG["paths"]["results"] / f"fig4{panel}_{src}.csv"
        out.parent.mkdir(exist_ok=True)
        with open(out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rs[0]))
            w.writeheader()
            w.writerows(rs)
        for setup in (5, 7):
            diff = np.array([r[score] - r[f"paper_{score}"] for r in rs if r["setup"] == setup])
            print(f"Fig. 4{panel}, setup {setup}: {score} minus paper, mean {diff.mean():+.3f}, "
                  f"mean absolute {np.abs(diff).mean():.3f}, largest {diff[np.abs(diff).argmax()]:+.3f}")
        print(f"wrote {out}")


if __name__ == "__main__":
    run()
