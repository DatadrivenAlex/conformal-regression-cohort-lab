import math

import numpy as np
import pytest

from conformal_lab.cli import run
from conformal_lab.conformal import calibrate, intervals, metrics, quantile_radius


def test_corrected_rank():
    assert quantile_radius([3, 1, 4, 2], 0.4) == 3


def test_infinite_when_calibration_too_small():
    assert math.isinf(quantile_radius([1, 2, 3], 0.1))


@pytest.mark.parametrize("values,alpha", [([], .1), ([1, float("nan")], .1), ([-1], .1), ([1], 0), ([1], 1)])
def test_bad_quantile_input(values, alpha):
    with pytest.raises(ValueError):
        quantile_radius(values, alpha)


def test_cohort_fallback_and_interval_width():
    y = np.array([1., 2., 5., 10., 12.])
    c = calibrate(y, np.zeros(5), ["a", "a", "a", "b", "b"], alpha=.5, min_group_size=3)
    lo, hi, fallback = intervals([0, 0, 0], ["a", "b", "new"], c, "cohort")
    assert c.cohort_sizes == {"a": 3, "b": 2}
    assert c.cohort_radii == {"a": 2.0}
    assert np.allclose(hi - lo, [4, 10, 10])
    assert fallback.tolist() == [False, True, True]


def test_pooled_mode_never_counts_cohort_fallback():
    c = calibrate([1, 2, 3], [0, 0, 0], ["a"] * 3, .5, 10)
    assert intervals([0], ["unknown"], c, "pooled")[2].tolist() == [False]


def test_metrics_inclusive_boundaries():
    r = metrics([0, 2, 5], [0, 0, 0], [1, 2, 3], ["a", "a", "b"], [0, 0, 1])
    assert r["overall"]["coverage"] == pytest.approx(2 / 3)
    assert r["cohorts"]["b"]["fallbacks"] == 1


def test_infinite_intervals_are_reportable():
    r = metrics([1], [-float("inf")], [float("inf")], ["a"], [False])
    assert r["overall"]["mean_finite_width"] is None
    assert r["overall"]["infinite_intervals"] == 1


def test_no_empty_and_nonfinite_inputs():
    with pytest.raises(ValueError):
        calibrate([], [], [], .1)
    with pytest.raises(ValueError):
        calibrate([1], [float("nan")], ["a"], .1)


def test_reproducible_end_to_end():
    r = run(seed=17, n=200)
    assert r == run(seed=17, n=200)
    assert sum(r["split_sizes"].values()) == 200
    for report in r["evaluation"].values():
        assert 0 <= report["overall"]["coverage"] <= 1
        assert sum(x["n"] for x in report["cohorts"].values()) == report["overall"]["n"]
