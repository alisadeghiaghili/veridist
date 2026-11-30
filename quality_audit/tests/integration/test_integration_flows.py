"""End-to-end integration flows: fit -> uncertainty -> derived quantities, and the
CSV and scale ingestion pipelines, exercised as a user would compose them.

These are not unit tests of one function; they wire several public components together
and assert the *whole* pipeline produces a coherent, statistically sensible result.
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np
import pytest

from veridist import (
    CsvLifetimeLimits,
    CsvLifetimeSchema,
    ExactLifetime,
    RightCensoredLifetime,
    fit,
    fit_exponential_csv,
    sample,
)
from veridist import PublicSourceId, scale
from veridist.families.results import FitSuccess


# --------------------------------------------------------------------- fit -> uncertainty pipeline


def test_exponential_fit_to_mean_to_b10_pipeline():
    """Fit exponential, read the MTTF mean, read the B10 life, and check the derived
    quantities are internally consistent with the fitted rate."""
    true_rate = 3.0
    rng = np.random.default_rng(101)
    # rng.exponential(scale) -> draw from Exponential(rate=1/scale); scale = 1/true_rate
    data = tuple(ExactLifetime(float(v)) for v in rng.exponential(1.0 / true_rate, 2000))
    result = fit("exponential", data)
    assert isinstance(result, FitSuccess)
    rate = result.parameters["rate"]

    unc = result.uncertainty()
    mean_est = unc.mean(level=0.95, method="wald")
    b10 = unc.quantile(0.1, level=0.95, method="wald")

    # mean estimate is 1/rate; B10 is -ln(0.9)/rate
    assert math.isclose(mean_est.estimate, 1.0 / rate, rel_tol=1e-9, abs_tol=1e-12)
    assert math.isclose(b10.estimate, -math.log(0.9) / rate, rel_tol=1e-9, abs_tol=1e-12)
    # B10 < mean (only 10% fail before the MTTF)
    assert b10.estimate < mean_est.estimate
    # the fitted rate should be close to the true rate: SE(rate)=rate/sqrt(n)=~0.042,
    # so 3 sigma is ~0.13; use a wide but still meaningful bound.
    assert abs(rate - true_rate) < 0.25


def test_censored_fit_recovers_rate_and_census():
    """Right-censored exponential: rate = events / total_time and the census is correct."""
    events = [1.0, 2.0, 4.0, 5.0, 8.0]
    censored = [3.0, 6.0, 9.0, 12.0]
    obs = tuple(ExactLifetime(v) for v in events) + tuple(RightCensoredLifetime(v) for v in censored)
    result = fit("exponential", obs)
    assert isinstance(result, FitSuccess)
    total_time = sum(events) + sum(censored)
    assert math.isclose(result.parameters["rate"], len(events) / total_time, rel_tol=1e-15, abs_tol=0.0)
    assert (result.event_count, result.censored_count, result.observation_count) == (5, 4, 9)
    # the exact CI is refused under censoring -> profile must be used instead
    with pytest.raises(ValueError):
        result.uncertainty().confidence_intervals(level=0.95, method="exact")
    profile = result.uncertainty().confidence_intervals(level=0.95, method="profile")["rate"]
    assert profile[0] < result.parameters["rate"] < profile[1]


def test_fit_reproduces_generator_parameter():
    """Fitting a large sample drawn from a known family recovers its parameters (the
    central statistical guarantee, end to end)."""
    rng = np.random.default_rng(7)
    data = tuple(ExactLifetime(float(v)) for v in rng.weibull(2.0, 5000))
    result = fit("weibull_min", data)
    assert isinstance(result, FitSuccess)
    assert abs(result.parameters["shape"] - 2.0) < 0.05
    assert abs(result.parameters["scale"] - 1.0) < 0.05


# --------------------------------------------------------------------- CSV pipeline


def test_csv_pipeline_to_rate_and_census():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "lifetimes.csv"
        # events at 1,2,3,4 and a censoring at 6 -> total_time=16, events=4, rate=0.25
        p.write_text("time,event_observed\n1,1\n2,1\n3,1\n4,1\n6,0\n", encoding="utf-8")
        result = fit_exponential_csv(
            p,
            schema=CsvLifetimeSchema("time", "event_observed"),
            source_id=PublicSourceId("src_0123456789abcdef0123456789abcdef"),
            limits=CsvLifetimeLimits(8192, 8192),
        )
        assert result.fit is not None
        assert math.isclose(result.fit.rate, 4.0 / 16.0, rel_tol=1e-15, abs_tol=0.0)


# --------------------------------------------------------------------- scale pipeline


def test_scale_pipeline_fit_to_profile_intervals():
    """The full scale pipeline: numpy source -> fit -> profile intervals on mean/B10/survival."""
    rng = np.random.default_rng(3)
    data = np.abs(rng.weibull(1.8, 2000) * 20.0) + 1e-9
    result = scale.fit(scale.NumpySource(data, partition_rows=500), "weibull_min")
    assert isinstance(result.fit, FitSuccess)
    intervals = scale.profile_intervals(
        scale.NumpySource(data, partition_rows=500),
        result,
        quantities=[scale.mean(), scale.quantile(0.1), scale.survival(10.0)],
    )
    # the profile intervals bracket the point estimate (computed from the fitted params)
    shape, scale_param = result.fit.parameters["shape"], result.fit.parameters["scale"]
    from math import gamma as _gamma

    mean_est = scale_param * _gamma(1.0 + 1.0 / shape)
    assert intervals.derived["mean"].lower < mean_est < intervals.derived["mean"].upper


def test_inmemory_and_scale_agree_on_a_realistic_censored_free_dataset():
    """Two independent engines (in-memory fit and scale fit) on the same exponential data
    give the same rate and the same exact CI."""
    rng = np.random.default_rng(11)
    data = rng.exponential(2.0, 3000) + 1e-9
    mem = fit("exponential", tuple(ExactLifetime(float(v)) for v in data))
    scl = scale.fit(scale.NumpySource(data, partition_rows=700), "exponential")
    assert isinstance(mem, FitSuccess) and isinstance(scl.fit, FitSuccess)
    assert scl.fit.parameters["rate"] == mem.parameters["rate"]  # bit-exact (one-pass)

    mem_ci = mem.uncertainty().confidence_intervals(level=0.95, method="exact")["rate"]
    scl_ci = scl.fit.uncertainty().confidence_intervals(level=0.95, method="exact")["rate"]
    assert math.isclose(mem_ci[0], scl_ci[0], rel_tol=1e-15, abs_tol=0.0)
    assert math.isclose(mem_ci[1], scl_ci[1], rel_tol=1e-15, abs_tol=0.0)
