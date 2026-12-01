import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
from scores import anomalies, categories, climatology_rps, fair_crps, fair_rps, month_crps, month_scores, window  # noqa: E402


def test_fair_rps_hand_example():
    # 11 members: 6 below, 3 normal, 2 above; observation normal.
    # k=1: (6/11 - 0)^2 - 6*5/(121*10) = 330/1210;  k=2: (9/11 - 1)^2 - 9*2/1210 = 22/1210
    members = np.array([0] * 6 + [1] * 3 + [2] * 2)
    assert fair_rps(members, np.array(1), 11) == pytest.approx(352 / 1210)


def test_climatology_rps_is_four_ninths_on_average():
    assert climatology_rps(np.array([0, 1, 2])).mean() == pytest.approx(4 / 9)


def _rpss(rho, n=40000, m=11, seed=0):
    """Fair RPSS of a calibrated ensemble whose signal correlates rho with the observation."""
    rng = np.random.default_rng(seed)
    s = rng.normal(size=n)
    e = np.sqrt(1 - rho ** 2)
    obs = rho * s + e * rng.normal(size=n)
    fc = rho * s[:, None] + e * rng.normal(size=(n, m))
    oc = categories(obs, np.quantile(obs, [1 / 3, 2 / 3]))
    fcat = categories(fc, np.quantile(fc, [1 / 3, 2 / 3]))
    return 1 - fair_rps(fcat, oc, m).mean() / climatology_rps(oc).mean()


def test_no_skill_scores_zero():
    # The fair score removes the finite-ensemble penalty (about -0.09 for 11 members unfairly).
    assert abs(_rpss(0.0)) < 0.01


def test_perfect_forecast_scores_one():
    obs = np.random.default_rng(1).normal(size=500)
    oc = categories(obs, np.quantile(obs, [1 / 3, 2 / 3]))
    assert 1 - fair_rps(np.repeat(oc[:, None], 11, 1), oc, 11).mean() / climatology_rps(oc).mean() == pytest.approx(1)


def test_window_shifts_inside_the_year():
    year_index = np.arange(4, 108)                       # 104 starts of the year among 112
    assert list(window(112, 4, 4, year_index)) == list(range(4, 13))      # first start
    assert list(window(112, 50, 4, year_index)) == list(range(46, 55))    # centred
    assert list(window(112, 107, 4, year_index)) == list(range(99, 108))  # last start


def test_window_extends_into_neighbouring_years():
    assert list(window(112, 4, 4, None)) == list(range(0, 9))


def test_climatological_rps_is_four_ninths_for_both_setups():
    # Fig. 4a: the reference RPS stays at about 0.44 whatever the setup; a drifting seasonal cycle must not change it.
    rng = np.random.default_rng(3)
    trend = np.linspace(0, 3, 30)[:, None, None, None]
    fc = rng.normal(size=(30, 20, 11, 2, 2)) + trend[..., None]
    ob = rng.normal(size=(30, 20, 2, 2)) + trend
    target, year_index = np.arange(10, 19), np.arange(30)
    for setup in (5, 7):
        _, clim = month_scores(fc, ob, target, setup, half=4, year_index=year_index)
        np.testing.assert_allclose(clim, 4 / 9, atol=0.005)


def test_setups_agree_when_window_equals_month():
    # With every start drawn from one distribution and 9 starts per "month", setup 7 with a
    # window equal to the month must give the same scores as setup 5.
    rng = np.random.default_rng(2)
    fc, ob = rng.normal(size=(9, 20, 11, 2, 2)), rng.normal(size=(9, 20, 2, 2))
    target = np.arange(9)
    r5, c5 = month_scores(fc, ob, target, 5)
    r7, c7 = month_scores(fc, ob, target, 7, half=4, year_index=target)
    np.testing.assert_allclose(r5, r7)
    np.testing.assert_allclose(c5, c7)


def test_fair_crps_hand_example():
    # members 1, 3, 5 and observation 2: mean |x - y| = 5/3; pairwise |xi - xj| sum 16, over 2*3*2 = 4/3
    assert fair_crps(np.array([1.0, 3.0, 5.0]), np.array(2.0)) == pytest.approx(1 / 3)


def test_monthly_climatology_makes_a_worse_crps_benchmark():
    # Fig. 4b: with a seasonal drift through the month that forecasts and observations share, the forecast's
    # fair CRPS hardly changes between setups, but the climatological forecast of setup 5 scores worse.
    def scores_with(top):
        rng = np.random.default_rng(4)
        trend = np.linspace(0, top, 30)[:, None, None, None]
        signal = rng.normal(size=(30, 20, 2, 2))
        ob = signal + rng.normal(size=signal.shape) + trend
        fc = (signal + trend)[:, :, None] + rng.normal(size=(30, 20, 11, 2, 2))
        target, year_index = np.arange(10, 19), np.arange(30)
        return [month_crps(fc, ob, target, s, half=4, year_index=year_index) for s in (5, 7)]
    (f5, c5), (f7, c7) = scores_with(20)                    # drift about 3 times the weekly spread, as in October
    np.testing.assert_allclose(f5, f7, rtol=0.05)
    assert (c5 > 1.2 * c7).all()


def test_running_window_benchmark_moves_with_the_start():
    # The climatological forecast pools the observed anomalies of the setup's climatology: one pool for the whole
    # month in setup 5, and for setup 7 the 9 starts around each start, about their own mean.
    rng = np.random.default_rng(5)
    ob = rng.normal(size=(30, 20, 2, 2)) + np.linspace(0, 20, 30)[:, None, None, None]
    fc = rng.normal(size=(30, 20, 11, 2, 2))
    target, year_index = np.arange(10, 19), np.arange(30)
    *_, p5 = anomalies(fc, ob, target, 5, half=4, year_index=year_index)
    *_, p7 = anomalies(fc, ob, target, 7, half=4, year_index=year_index)
    assert all(np.array_equal(p, p5[0]) for p in p5)
    np.testing.assert_allclose(p5[0].mean(0), 0, atol=1e-12)                 # about each grid point's own mean
    np.testing.assert_allclose(p7[0], (ob[6:15] - ob[6:15].mean(axis=(0, 1))).reshape(-1, 2, 2))
    np.testing.assert_allclose(p7[-1], (ob[14:23] - ob[14:23].mean(axis=(0, 1))).reshape(-1, 2, 2))


def test_weekly_climatology_is_each_starts_own_mean():
    # Setup 3 (and setup 1, one start): anomalies from each start's own 20-year mean, so a drift between starts
    # leaves no trace in them.
    rng = np.random.default_rng(6)
    trend = np.linspace(0, 20, 30)[:, None, None, None]
    ob = rng.normal(size=(30, 20, 2, 2)) + trend
    fc = rng.normal(size=(30, 20, 11, 2, 2)) + trend[..., None]
    fa, oa, pools = anomalies(fc, ob, np.arange(10, 19), 3)
    np.testing.assert_allclose(oa.mean(axis=1), 0, atol=1e-12)
    np.testing.assert_allclose(fa.mean(axis=(1, 2)), 0, atol=1e-12)
    np.testing.assert_allclose(pools[0], oa[0])
