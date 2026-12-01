"""Fig. 4 of Manrique-Suñén et al. (2020) for week-2 (days 12-18) 2 m temperature over 35-65N, 240-280E, for the
starts of each month of 2016, with setup 5 (monthly climatology) and setup 7 (monthly running-window climatology),
raw forecasts: (a) fair RPSS and fair RPS for terciles; (b) fair CRPSS and fair CRPS. Also Fig. 2, panels 1 and 3,
over the same box: fair RPSS at each grid point for the 4 April start alone (setup 1) and for all April starts
(setup 3), both with a weekly climatology.

Writes results/fig4a_<reference source>.csv and results/fig4b_<reference source>.csv, with the values read off the
published figure alongside, and results/fig2_box_<reference source>.csv.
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
    fig2_box(d, starts, in_year, weighted)


def fig2_box(d, starts, in_year, weighted):
    """Fig. 2, panels 1 and 3, over the box: fair RPSS at each grid point."""
    april = np.array([i for i in in_year if starts[i].month == 4])
    april4 = np.array([i for i in april if starts[i].day == 4])
    maps = [1 - np.divide(*month_scores(d["forecast"], d["observed"], t, 3)) for t in (april4, april)]
    out = ROOT / CFG["paths"]["results"] / f"fig2_box_{CFG['reference']['source']}.csv"
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["lat", "lon", "fair_rpss_setup1", "fair_rpss_setup3"])
        for j, la in enumerate(d["lat"]):
            for i, lo in enumerate(d["lon"]):
                w.writerow([la, lo, round(maps[0][j, i], 3), round(maps[1][j, i], 3)])
    for k, m in zip((1, 3), maps):
        print(f"Fig. 2 panel {k} over the box: mean {box_mean(m, d['lat'], weighted):.3f}, "
              f"{m.min():.2f} to {m.max():.2f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    run()
