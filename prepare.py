"""Turn the downloaded GRIB files into week-2 means over the Fig. 4a box.

Writes data/week2.npz with
  starts   (S,)                start dates
  hdates   (S, Y)              hindcast start dates
  forecast (S, Y, M, lat, lon) week-2 mean 2 m temperature of each member (K)
  observed (S, Y, lat, lon)    ERA-Interim mean over the same 7 days (K)
  lat, lon                     box grid points
Week 2 is days 12-18: the mean of the seven daily means with step ranges 264-288 h ... 408-432 h.
ERA-Interim daily means are the mean of the 00/06/12/18 UTC analyses.
"""
import datetime as dt
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from eccodes import codes_get, codes_get_values, codes_grib_new_from_file, codes_release

from download import CFG, ROOT, forecast_file, starts


def messages(path, keys):
    """Yield (key values, 2-D field, lat, lon) for every message in a regular lat-lon GRIB file."""
    with open(path, "rb") as fh:
        while (h := codes_grib_new_from_file(fh)) is not None:
            nj, ni = codes_get(h, "Nj"), codes_get(h, "Ni")
            assert codes_get(h, "gridType") == "regular_ll" and codes_get(h, "jScansPositively") == 0
            lat = codes_get(h, "latitudeOfFirstGridPointInDegrees") - codes_get(h, "jDirectionIncrementInDegrees") * np.arange(nj)
            lon = (codes_get(h, "longitudeOfFirstGridPointInDegrees") + codes_get(h, "iDirectionIncrementInDegrees") * np.arange(ni)) % 360
            yield [codes_get(h, k) for k in keys], codes_get_values(h).reshape(nj, ni), lat, lon
            codes_release(h)


def box(lat, lon):
    r = CFG["region"]
    return ((lat >= r["lat"][0]) & (lat <= r["lat"][1]), (lon >= r["lon"][0]) & (lon <= r["lon"][1]))


def read_forecast(start):
    f = CFG["forecast"]
    steps = {f"{24 * (d - 1)}-{24 * d}" for d in range(f["first_day"], f["last_day"] + 1)}
    total, seen = {}, {}
    for (hdate, number, step), field, lat, lon in messages(forecast_file(start), ["dataDate", "number", "stepRange"]):
        assert step in steps, (start, step)
        jb, ib = box(lat, lon)
        k = (hdate, number)
        total[k] = total.get(k, 0) + field[np.ix_(jb, ib)]
        seen.setdefault(k, set()).add(step)
    hdates = sorted({h for h, _ in total})
    numbers = sorted({n for _, n in total})
    assert len(hdates) == f["hindcast_years"] and numbers == list(range(f["members"])), (start, len(hdates), numbers)
    assert all(s == steps for s in seen.values()), start
    week = np.stack([[total[(h, n)] / len(steps) for n in numbers] for h in hdates])
    hd = [dt.datetime.strptime(str(h), "%Y%m%d").date() for h in hdates]
    return hd, week, lat[jb], lon[ib]


def read_reference():
    first, last = CFG["reference"]["period"]
    path = ROOT / CFG["paths"]["data"] / f"ei_2t_6h_{first}_{last}.grib"
    total, count = {}, {}
    for (date, _), field, lat, lon in messages(path, ["dataDate", "dataTime"]):
        jb, ib = box(lat, lon)
        total[date] = total.get(date, 0) + field[np.ix_(jb, ib)]
        count[date] = count.get(date, 0) + 1
    assert set(count.values()) == {4}, "every day needs 00/06/12/18 UTC"
    return {dt.datetime.strptime(str(d), "%Y%m%d").date(): total[d] / 4 for d in total}, lat[jb], lon[ib]


if __name__ == "__main__":
    s = starts()
    with ProcessPoolExecutor() as pool:
        fc = list(pool.map(read_forecast, s))
    daily, rlat, rlon = read_reference()
    f = CFG["forecast"]
    lat, lon = fc[0][2], fc[0][3]
    assert np.array_equal(lat, rlat) and np.array_equal(lon, rlon), "forecast and reference grids differ"
    hdates = np.array([x[0] for x in fc], dtype="datetime64[D]")
    observed = np.stack([[np.mean([daily[h + dt.timedelta(days=d - 1)] for d in range(f["first_day"], f["last_day"] + 1)], axis=0)
                          for h in x[0]] for x in fc])
    out = ROOT / CFG["paths"]["data"] / "week2.npz"
    np.savez(out, starts=np.array(s, dtype="datetime64[D]"), hdates=hdates,
             forecast=np.stack([x[1] for x in fc]), observed=observed, lat=lat, lon=lon)
    print(f"wrote {out}: {len(s)} starts, forecast {np.stack([x[1] for x in fc]).shape}, box {lat.size} x {lon.size} points")
