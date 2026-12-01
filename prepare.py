"""Turn the downloaded GRIB files into week-2 means over the Fig. 4a box.

Writes data/week2_<reference source>.npz with
  starts   (S,)                start dates
  hdates   (S, Y)              hindcast start dates
  forecast (S, Y, M, lat, lon) week-2 mean 2 m temperature of each member (K)
  observed (S, Y, lat, lon)    reference mean over the same 7 days (K)
  lat, lon                     box grid points
Week 2 is days 12-18: the mean of the seven daily means with step ranges 264-288 h ... 408-432 h.
Reference daily means are the mean of the 00/06/12/18 UTC fields.
"""
import datetime as dt
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from eccodes import codes_get, codes_get_values, codes_grib_new_from_file, codes_release

from download import CFG, ROOT, forecast_file, reference_file, starts

DAYS = range(CFG["forecast"]["first_day"], CFG["forecast"]["last_day"] + 1)


def read_grib(path, keys):
    """Every message of a regular lat-lon GRIB file, cut to the box: (keys per message, fields (N, lat, lon), lat, lon)."""
    meta, fields = [], []
    with open(path, "rb") as fh:
        while (h := codes_grib_new_from_file(fh)) is not None:
            if not fields:  # all messages in a file share one grid
                assert codes_get(h, "gridType") == "regular_ll" and codes_get(h, "jScansPositively") == 0
                lat = (codes_get(h, "latitudeOfFirstGridPointInDegrees")
                       - codes_get(h, "jDirectionIncrementInDegrees") * np.arange(codes_get(h, "Nj")))
                lon = (codes_get(h, "longitudeOfFirstGridPointInDegrees")
                       + codes_get(h, "iDirectionIncrementInDegrees") * np.arange(codes_get(h, "Ni"))) % 360
                r = CFG["region"]
                jb = (lat >= r["lat"][0]) & (lat <= r["lat"][1])
                ib = (lon - r["lon"][0]) % 360 <= (r["lon"][1] - r["lon"][0]) % 360  # also for boxes across 0 deg
            meta.append(tuple(codes_get(h, k) for k in keys))
            fields.append(codes_get_values(h).reshape(lat.size, lon.size)[np.ix_(jb, ib)])
            codes_release(h)
    return meta, np.stack(fields), lat[jb], lon[ib]


def to_date(yyyymmdd):
    return dt.datetime.strptime(str(yyyymmdd), "%Y%m%d").date()


def read_forecast(start):
    """Week-2 mean of every hindcast year and member for one start: (hdates, array (Y, M, lat, lon), lat, lon)."""
    f = CFG["forecast"]
    steps = [f"{24 * (d - 1)}-{24 * d}" for d in DAYS]
    meta, fields, lat, lon = read_grib(forecast_file(start), ["dataDate", "number", "stepRange"])
    hdates, members = sorted({m[0] for m in meta}), sorted({m[1] for m in meta})
    assert len(hdates) == f["hindcast_years"] and members == list(range(f["members"])), (start, hdates, members)
    # every hindcast year, member and day exactly once
    assert sorted(meta) == sorted((h, n, s) for h in hdates for n in members for s in steps), f"{start}: fields missing"
    week = np.zeros((len(hdates), len(members), lat.size, lon.size))
    for (h, n, _), field in zip(meta, fields):
        week[hdates.index(h), n] += field / len(steps)
    return [to_date(h) for h in hdates], week, lat, lon


def read_reference():
    """Reference daily means {date: field} over the box, with the box's lat/lon."""
    meta, fields, lat, lon = read_grib(reference_file(), ["dataDate"])
    dates, index, counts = np.unique([m[0] for m in meta], return_inverse=True, return_counts=True)
    assert (counts == 4).all(), "every day needs 00/06/12/18 UTC"
    daily = np.zeros((dates.size, lat.size, lon.size))
    np.add.at(daily, index, fields / 4)
    return {to_date(d): daily[i] for i, d in enumerate(dates)}, lat, lon


def week_mean(daily, hdate):
    """Observed mean over the forecast's days 12-18; day 1 is the hindcast start date."""
    return np.mean([daily[hdate + dt.timedelta(days=d - 1)] for d in DAYS], axis=0)


if __name__ == "__main__":
    s = starts()
    with ProcessPoolExecutor() as pool:
        fc = list(pool.map(read_forecast, s))
    daily, rlat, rlon = read_reference()
    lat, lon = fc[0][2], fc[0][3]
    assert np.array_equal(lat, rlat) and np.array_equal(lon, rlon), "forecast and reference grids differ"
    forecast = np.stack([week for _, week, _, _ in fc])
    observed = np.stack([[week_mean(daily, h) for h in hd] for hd, *_ in fc])
    out = ROOT / CFG["paths"]["data"] / f"week2_{CFG['reference']['source']}.npz"
    np.savez(out, starts=np.array(s, dtype="datetime64[D]"), hdates=np.array([hd for hd, *_ in fc], dtype="datetime64[D]"),
             forecast=forecast, observed=observed, lat=lat, lon=lon)
    print(f"wrote {out}: forecast {forecast.shape}, box {lat.size} x {lon.size} points")
