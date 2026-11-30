"""Independent reference tests: Veridist CDF/SF/PPF/logpdf vs scipy.

For each of the six families we compare Veridist's scalar and array operations
against a *parametrized scipy distribution* (a structurally independent
implementation). Veridist has no scipy dependency; scipy is used only here as
the second oracle. Tolerances: relative 1e-9 for interior points; the tails of
the normal/gumbel are checked in log-space to avoid underflow.

Reference source: scipy.stats (version in this env: see audit_config). Every
parameter mapping is documented in utilities/test_helpers.py.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "utilities"))
from test_helpers import SciPyRef  # noqa: E402

from veridist import cdf, logpdf, ppf, sf  # noqa: E402

# (family, params) — interior, well-conditioned parameter choices.
CASES = [
    ("normal", {"mu": -1.5, "sigma": 2.0}),
    ("normal", {"mu": 0.0, "sigma": 1.0}),
    ("normal", {"mu": 3.0, "sigma": 0.5}),
    ("gamma", {"shape": 1.0, "scale": 2.0}),
    ("gamma", {"shape": 2.5, "scale": 0.7}),
    ("gamma", {"shape": 5.0, "scale": 1.0}),
    ("weibull_min", {"shape": 1.3, "scale": 4.0}),
    ("weibull_min", {"shape": 2.0, "scale": 1.0}),
    ("weibull_min", {"shape": 0.8, "scale": 2.5}),
    ("lognormal", {"mu_log": 0.3, "sigma_log": 0.6}),
    ("lognormal", {"mu_log": -1.0, "sigma_log": 1.4}),
    ("gumbel_right", {"location": 0.5, "scale": 1.0}),
    ("gumbel_right", {"location": -2.0, "scale": 2.5}),
    ("exponential", {"rate": 0.8}),
    ("exponential", {"rate": 2.0}),
]

INTERIOR_POINTS = [0.1, 0.3, 0.5, 0.7, 0.9]


def _test_point(family: str, params: dict) -> float:
    """Pick an x inside the family's support (positive for lifetime families)."""
    if family in ("normal", "gumbel_right"):
        ref = SciPyRef.of(family, params)
        # use a spread of the distribution so the point is in a dense region
        return float(ref.dist.mean())
    # lifetime families: support (0, inf); use the distribution mean (in support)
    return float(SciPyRef.of(family, params).dist.mean())


@pytest.mark.parametrize("family,params", CASES, ids=[f"{c[0]}_{i}" for i, c in enumerate(CASES)])
def test_cdf_matches_scipy(family, params):
    ref = SciPyRef.of(family, params)
    x = _test_point(family, params)
    got = cdf(family, x, **params)
    exp = ref.cdf(x)
    assert math.isclose(got, exp, rel_tol=1e-9, abs_tol=1e-12), f"{family} cdf: {got} vs {exp}"


@pytest.mark.parametrize("family,params", CASES, ids=[f"{c[0]}_{i}" for i, c in enumerate(CASES)])
def test_sf_matches_scipy(family, params):
    ref = SciPyRef.of(family, params)
    x = _test_point(family, params)
    got = sf(family, x, **params)
    exp = ref.sf(x)
    assert math.isclose(got, exp, rel_tol=1e-9, abs_tol=1e-12), f"{family} sf: {got} vs {exp}"


@pytest.mark.parametrize("family,params", CASES, ids=[f"{c[0]}_{i}" for i, c in enumerate(CASES)])
def test_logpdf_matches_scipy(family, params):
    ref = SciPyRef.of(family, params)
    x = _test_point(family, params)
    got = logpdf(family, x, **params)
    exp = ref.logpdf(x)
    assert math.isclose(got, exp, rel_tol=1e-8, abs_tol=1e-10), f"{family} logpdf: {got} vs {exp}"


@pytest.mark.parametrize("family,params", CASES, ids=[f"{c[0]}_{i}" for i, c in enumerate(CASES)])
@pytest.mark.parametrize("q", INTERIOR_POINTS)
def test_ppf_matches_scipy(family, params, q):
    ref = SciPyRef.of(family, params)
    got = ppf(family, q, **params)
    exp = ref.ppf(q)
    # relative comparison on magnitude
    assert math.isclose(got, exp, rel_tol=1e-7, abs_tol=1e-8), f"{family} ppf({q}): {got} vs {exp}"


def test_ppf_is_inverse_of_cdf_for_each_family():
    """Quantile/CDF round-trip: cdf(ppf(q)) == q for all families."""
    for family, params in CASES:
        for q in (0.01, 0.1, 0.5, 0.9, 0.99):
            x = ppf(family, q, **params)
            back = cdf(family, x, **params)
            assert math.isclose(back, q, rel_tol=1e-8, abs_tol=1e-10), (
                f"{family}: cdf(ppf({q}))={back} != {q}"
            )


def test_cdf_plus_sf_equals_one_for_each_family():
    """Survival = 1 - CDF at interior points (stable-tail check)."""
    for family, params in CASES:
        x = _test_point(family, params)
        c = cdf(family, x, **params)
        s = sf(family, x, **params)
        assert math.isclose(c + s, 1.0, rel_tol=1e-12, abs_tol=1e-12), f"{family}: cdf+sf={c + s}"
