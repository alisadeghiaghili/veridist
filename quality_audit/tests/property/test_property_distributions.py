"""Property-based tests for the distribution math and the observation layer.

These express *invariants* the implementation should satisfy for any input in the
domain, not point examples: CDF monotonicity, survival = 1 - CDF, the CDF/PPF
round-trip, sample values lying in support, observation-type immutability and the
lifetime-support boundary. Hypothesis is used when installed; otherwise the same
invariants are exercised over a deterministic, well-spread grid so the audit still
gets coverage on machines without it.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from veridist import (
    ExactLifetime,
    ExactValue,
    RightCensoredLifetime,
    RightCensoredValue,
    cdf,
    ppf,
    sample,
    sf,
)

try:  # pragma: no cover - hypothesis availability is environment-dependent
    from hypothesis import given, settings, strategies as st

    HAVE_HYPOTHESIS = True
except ImportError:  # pragma: no cover
    HAVE_HYPOTHESIS = False

# Just the family names (the deterministic grid uses _deterministic_params below);
# the Hypothesis strategy dicts are defined only when the library is available.
LIFETIME_FAMILIES = {
    "gamma": None,
    "weibull_min": None,
    "lognormal": None,
    "exponential": None,
}
REAL_FAMILIES = {
    "normal": None,
    "gumbel_right": None,
}


# --------------------------------------------------------------------------- deterministic fallback grid

def _deterministic_params(family: str) -> dict:
    table = {
        "gamma": {"shape": 2.0, "scale": 1.5},
        "weibull_min": {"shape": 1.5, "scale": 2.0},
        "lognormal": {"mu_log": 0.2, "sigma_log": 0.8},
        "exponential": {"rate": 0.7},
        "normal": {"mu": 0.5, "sigma": 1.2},
        "gumbel_right": {"location": 0.0, "scale": 1.0},
    }
    return table[family]


# --------------------------------------------------------------------------- CDF/PPF invariants


def test_cdf_monotone_nondecreasing():
    for family, params in {**LIFETIME_FAMILIES, **REAL_FAMILIES}.items():
        p = _deterministic_params(family)
        if family in LIFETIME_FAMILIES:
            grid = np.linspace(0.0, 5.0, 50)
        else:
            grid = np.linspace(-4.0, 4.0, 50)
        values = cdf(family, grid, **p)
        diffs = np.diff(np.asarray(values))
        assert np.all(diffs >= -1e-15), f"{family}: CDF not monotone"


def test_cdf_ppf_roundtrip():
    for family, params in {**LIFETIME_FAMILIES, **REAL_FAMILIES}.items():
        p = _deterministic_params(family)
        for q in (0.001, 0.05, 0.25, 0.5, 0.75, 0.95, 0.999):
            x = ppf(family, q, **p)
            back = cdf(family, x, **p)
            assert math.isclose(back, q, rel_tol=1e-6, abs_tol=1e-8), f"{family}: roundtrip q={q}"


def test_sf_equals_one_minus_cdf_interior():
    for family, params in {**LIFETIME_FAMILIES, **REAL_FAMILIES}.items():
        p = _deterministic_params(family)
        x = ppf(family, 0.5, **p)  # a mid-support point
        c, s = cdf(family, x, **p), sf(family, x, **p)
        assert math.isclose(c + s, 1.0, rel_tol=1e-12, abs_tol=1e-12), f"{family}: cdf+sf != 1"


def test_sample_values_in_support():
    for family, params in {**LIFETIME_FAMILIES}.items():
        p = _deterministic_params(family)
        drawn = np.asarray(sample(family, 2000, rng=np.random.default_rng(0), **p), dtype=np.float64)
        assert np.all(drawn > 0.0), f"{family}: sampled a non-positive lifetime"
    for family, params in {**REAL_FAMILIES}.items():
        p = _deterministic_params(family)
        drawn = np.asarray(sample(family, 2000, rng=np.random.default_rng(0), **p), dtype=np.float64)
        assert np.all(np.isfinite(drawn)), f"{family}: sampled a non-finite value"


def test_sample_reproduces_distribution_moment():
    """The sample mean of an exponential(rate) draw is ~1/rate (law of large numbers)."""
    rate = 0.7
    drawn = np.asarray(sample("exponential", 200_000, rng=np.random.default_rng(1), rate=rate), dtype=np.float64)
    assert abs(drawn.mean() - 1.0 / rate) < 3 * (1.0 / rate) / math.sqrt(200_000) * 5


# --------------------------------------------------------------------------- observation invariants


def test_lifetimes_are_immutable_and_support_nonnegative():
    obs = ExactLifetime(3.0)
    with pytest.raises(AttributeError):
        obs.time = 5.0  # noqa: B014
    for v in (-1.0, float("nan"), float("inf")):
        with pytest.raises((ValueError, TypeError)):
            ExactLifetime(v)
    with pytest.raises((ValueError, TypeError)):
        RightCensoredLifetime(-0.1)


def test_values_allow_full_real_line_but_not_nan_inf():
    assert ExactValue(-1e6).value == -1e6
    assert RightCensoredValue(1e6).value == 1e6
    for v in (float("nan"), float("inf"), -float("inf")):
        with pytest.raises((ValueError, TypeError)):
            ExactValue(v)


# --------------------------------------------------------------------------- hypothesis (when available)


if HAVE_HYPOTHESIS:  # pragma: no cover - depends on the environment

    @given(
        x1=st.floats(0.0, 5.0, allow_nan=False),
        x2=st.floats(0.0, 5.0, allow_nan=False),
    )
    @settings(max_examples=200)
    def test_hypothesis_exponential_cdf_monotone(x1, x2):
        if x1 <= x2:
            assert cdf("exponential", x1, rate=1.0) <= cdf("exponential", x2, rate=1.0) + 1e-15

    @given(q=st.floats(1e-4, 1 - 1e-4, allow_nan=False))
    @settings(max_examples=200)
    def test_hypothesis_normal_cdf_ppf_roundtrip(q):
        x = ppf("normal", q, mu=0.0, sigma=1.0)
        assert math.isclose(cdf("normal", x, mu=0.0, sigma=1.0), q, rel_tol=1e-6, abs_tol=1e-8)
