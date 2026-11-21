"""Download the forecasts and the reference for Fig. 4a of Manrique-Suñén et al. (2020).

Forecasts: ECMWF hindcasts from the S2S database, through the ECMWF Data Store (ECDS,
dataset "s2s-reforecasts"); key in ~/.cdsapirc. Reference: ERA-Interim 2 m temperature analyses
at 00/06/12/18 UTC from MARS; key in ~/.ecmwfapirc. Both on the 1.5 deg grid over the box.

Files already on disk are skipped, so a stopped run resumes when started again.
Usage: python download.py [--workers 3]
"""
import argparse
import datetime as dt
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).parent
CFG = tomllib.loads((ROOT / "config.toml").read_text())


def starts():
    """Every Monday and Thursday from first_start to last_start (ECMWF-Ext-ENS start days)."""
    f = CFG["forecast"]
    d, last = dt.date.fromisoformat(f["first_start"]), dt.date.fromisoformat(f["last_start"])
    out = []
    while d <= last:
        if d.weekday() in (0, 3):
            out.append(d)
        d += dt.timedelta(days=1)
    return out


def forecast_file(start):
    return ROOT / CFG["paths"]["data"] / f"s2_ecmf_2t_ens_{start:%Y%m%d}.grib"


def get_forecast(start, key):
    import cdsapi
    target = forecast_file(start)
    if target.exists():
        return
    f = CFG["forecast"]
    # The hindcasts made for the 29 Feb 2016 start run from 28 Feb of each earlier year.
    hday = "28" if (start.month, start.day) == (2, 29) else f"{start:%d}"
    req = {
        "origin": "ecmwf", "year": f"{start:%Y}", "month": f"{start:%m}", "day": f"{start:%d}",
        "time": "00:00", "hyear": [str(start.year - n) for n in range(f["hindcast_years"], 0, -1)],
        "hmonth": f"{start:%m}", "hday": hday, "level_type": "single_level",
        "variable": ["2_m_temperature"], "forecast_type": ["control_forecast", "perturbed_forecast"],
        "leadtime_hour": [f"{24 * (d - 1)}_{24 * d}" for d in range(f["first_day"], f["last_day"] + 1)],
        "area": CFG["region"]["download_area"], "data_format": "grib",
    }
    tmp = target.with_suffix(".part")
    cdsapi.Client(url="https://ecds.ecmwf.int/api", key=key, quiet=True).retrieve(
        "s2s-reforecasts", req).download(str(tmp))
    tmp.rename(target)


def get_reference():
    from ecmwfapi import ECMWFService
    first, last = CFG["reference"]["period"]
    target = ROOT / CFG["paths"]["data"] / f"ei_2t_6h_{first}_{last}.grib"
    if target.exists():
        return
    n, w, s, e = CFG["region"]["download_area"]
    g = CFG["region"]["grid"]
    req = {
        "class": "ei", "expver": "1", "stream": "oper", "type": "an", "levtype": "sfc",
        "param": "167.128", "date": f"{first}/to/{last}", "time": "00/06/12/18",
        "grid": f"{g}/{g}", "area": f"{n}/{w}/{s}/{e}",
    }
    tmp = target.with_suffix(".part")
    ECMWFService("mars").execute(req, str(tmp))
    tmp.rename(target)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    (ROOT / CFG["paths"]["data"]).mkdir(exist_ok=True)
    # ECDS takes the same personal access token as the CDS, but at its own address
    key = next(l.split(":", 1)[1].strip() for l in open(Path.home() / ".cdsapirc") if l.startswith("key:"))
    with ThreadPoolExecutor(args.workers + 1) as pool:
        jobs = [pool.submit(get_reference)] + [pool.submit(get_forecast, s, key) for s in starts()]
        for j in jobs:
            j.result()
    print(f"{len(starts())} forecast starts and the reference are on disk")
