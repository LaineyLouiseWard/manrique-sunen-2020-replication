"""Fair ranked probability skill score for terciles (Ferro 2014), with the climatology setups
5 and 7 of Manrique-Suñén et al. (2020, Table 1).

Arrays: forecast (start, year, member, lat, lon); observed (start, year, lat, lon).
"""
import numpy as np

QUANTILES = (1 / 3, 2 / 3)


def categories(x, bounds):
    """0 = below normal, 1 = normal, 2 = above normal."""
    lower, upper = bounds
    return (x > lower).astype(np.int8) + (x > upper)


def fair_rps(member_cat, obs_cat, m):
    """Fair RPS of an m-member ensemble (members on the last axis) for three categories."""
    rps = 0.0
    for k in (0, 1):  # cumulative over the first two categories; the third always sums to 1
        e = (member_cat <= k).sum(-1)  # members in category k or below
        o = obs_cat <= k
        # usual RPS term, minus the expected penalty for having only m members (Ferro 2014)
        rps = rps + (e / m - o) ** 2 - e * (m - e) / (m ** 2 * (m - 1))
    return rps


def climatology_rps(obs_cat):
    """RPS of the climatological forecast: one third for each category."""
    return (1 / 3 - (obs_cat <= 0)) ** 2 + (2 / 3 - (obs_cat <= 1)) ** 2


def window(n_starts, i, half, year_index):
    """Indices of the 2*half+1 starts centred on start i.

    year_index: indices of the verification-year starts. If it is given, the window is shifted so
    it stays inside that year; if it is None, the window runs into the neighbouring years.
    """
    if year_index is None:
        lo = i - half
        assert lo >= 0 and i + half < n_starts, "neighbouring-year starts missing"
        return np.arange(lo, i + half + 1)
    pos = int(np.searchsorted(year_index, i))
    lo = min(max(pos - half, 0), len(year_index) - (2 * half + 1))
    return year_index[lo:lo + 2 * half + 1]


def month_scores(fc, ob, target, setup, half=4, year_index=None):
    """Mean fair RPS of the forecast and of climatology at each grid point, over all
    forecast-observation pairs of the target starts (one calendar month).

    setup 5: one climatology from all target starts (the calendar month).
    setup 7: for each target start, a climatology from the 9 starts centred on it.
    The climatology sets the tercile bounds for forecast and observations separately.
    """
    m = fc.shape[2]
    if setup == 5:
        f, o = fc[target], ob[target]
        fb = np.quantile(f, QUANTILES, axis=(0, 1, 2))
        ob_ = np.quantile(o, QUANTILES, axis=(0, 1))
        oc = categories(o, ob_)
        rps = fair_rps(np.moveaxis(categories(f, fb), 2, -1), oc, m)
        return rps.mean((0, 1)), climatology_rps(oc).mean((0, 1))
    if setup == 7:
        rps, ref = [], []
        for i in target:
            w = window(fc.shape[0], i, half, year_index)
            fb = np.quantile(fc[w], QUANTILES, axis=(0, 1, 2))
            ob_ = np.quantile(ob[w], QUANTILES, axis=(0, 1))
            oc = categories(ob[i], ob_)
            rps.append(fair_rps(np.moveaxis(categories(fc[i], fb), 1, -1), oc, m))
            ref.append(climatology_rps(oc))
        return np.mean(rps, axis=(0, 1)), np.mean(ref, axis=(0, 1))
    raise ValueError(f"setup {setup} not implemented")


def box_mean(field, lat, weighted):
    """Mean over the box's grid points, optionally weighted by cos(latitude)."""
    w = np.broadcast_to(np.cos(np.deg2rad(lat))[:, None], field.shape) if weighted else None
    return float(np.average(field, weights=w))
