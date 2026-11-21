"""Download the forecasts and the reference for Fig. 4a of Manrique-Suñén et al. (2020).

Forecasts: ECMWF hindcasts from the S2S database, through the ECMWF Data Store (ECDS,
dataset "s2s-reforecasts"); key in ~/.cdsapirc. Reference: 2 m temperature at 00/06/12/18 UTC from
ERA-Interim (MARS, key in ~/.ecmwfapirc) or ERA5 (Climate Data Store, key in ~/.cdsapirc), as set in
config.toml. Both on the 1.5 deg grid over the box.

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


def reference_file():
    return ROOT / CFG["paths"]["data"] / f"{CFG['reference']['source']}_2t_6h.grib"


def get_reference():
    target = reference_file()
    if target.exists():
        return
    first, last = CFG["reference"]["period"]
    area, g = CFG["region"]["download_area"], CFG["region"]["grid"]
    tmp = target.with_suffix(".part")
    if CFG["reference"]["source"] == "era5":
        import cdsapi
        req = {  # whole years: the store takes lists of years, months and days, not a date range
            "product_type": ["reanalysis"], "variable": ["2m_temperature"],
            "year": [str(y) for y in range(int(first[:4]), int(last[:4]) + 1)],
            "month": [f"{m:02d}" for m in range(1, 13)], "day": [f"{d:02d}" for d in range(1, 32)],
            "time": ["00:00", "06:00", "12:00", "18:00"], "area": area, "grid": [g, g], "data_format": "grib",
        }
        cdsapi.Client().retrieve("reanalysis-era5-single-levels", req).download(str(tmp))
    else:
        from ecmwfapi import ECMWFService
        req = {
            "class": "ei", "expver": "1", "stream": "oper", "type": "an", "levtype": "sfc",
            "param": "167.128", "date": f"{first}/to/{last}", "time": "00/06/12/18",
            "grid": f"{g}/{g}", "area": "/".join(str(x) for x in area),
        }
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
