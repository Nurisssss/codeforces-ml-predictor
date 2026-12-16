import numpy as np

from cfpredict.interval import apply_interval, empirical_coverage, fit_interval


def test_interval_covers_requested_share():
    rng = np.random.default_rng(0)
    y = rng.integers(8, 36, size=2000) * 100
    pred = y + rng.normal(0, 300, size=2000)
    interval = fit_interval(pred, y, coverage=0.8)
    assert 0.78 <= empirical_coverage(interval, pred, y) <= 0.95


def test_range_is_rounded_clipped_and_ordered():
    interval = {"edges": [1500.0], "offsets": [[-250.0, 250.0], [-600.0, 600.0]]}
    assert apply_interval(interval, 1000, 0) == (800, 1300)   # clipped at 800, widened up
    assert apply_interval(interval, 3300, 0) == (2700, 3500)  # clipped at 3500


def test_fallback_without_interval_uses_average_error():
    assert apply_interval(None, 2000, 300) == (1700, 2300)
