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

    Anomalies are taken from the setup's climatological mean, separately for forecasts and observations:
      setup 5: the mean over all target starts (the calendar month);
      setup 7: for each target start, the mean over the 9 starts centred on it.
    Tercile bounds come from the month's pooled anomalies, so each tercile holds a third of the observations
    and the climatological RPS is about 4/9 for both setups, as in the paper's Fig. 4a.
    """
    if setup == 5:
        fa = fc[target] - fc[target].mean(axis=(0, 1, 2))
        oa = ob[target] - ob[target].mean(axis=(0, 1))
    elif setup == 7:
        wins = [window(fc.shape[0], i, half, year_index) for i in target]
        fa = np.stack([fc[i] - fc[w].mean(axis=(0, 1, 2)) for i, w in zip(target, wins)])
        oa = np.stack([ob[i] - ob[w].mean(axis=(0, 1)) for i, w in zip(target, wins)])
    else:
        raise ValueError(f"setup {setup} not implemented")
    oc = categories(oa, np.quantile(oa, QUANTILES, axis=(0, 1)))
    fcat = categories(fa, np.quantile(fa, QUANTILES, axis=(0, 1, 2)))
    rps = fair_rps(np.moveaxis(fcat, 2, -1), oc, fc.shape[2])       # members to the last axis
    return rps.mean((0, 1)), climatology_rps(oc).mean((0, 1))


def box_mean(field, lat, weighted):
    """Mean over the box's grid points, optionally weighted by cos(latitude)."""
    w = np.broadcast_to(np.cos(np.deg2rad(lat))[:, None], field.shape) if weighted else None
    return float(np.average(field, weights=w))
