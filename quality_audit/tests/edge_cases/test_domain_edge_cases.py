"""Edge-case tests for the typed observation layer and scalar-operation validation.

These probe the input-validation contracts (NaN/inf/negative/bool/Decimal, array
length mismatch, probability bounds, support boundaries) that a statistics
library must enforce at its boundaries.
"""

from __future__ import annotations

import math
from decimal import Decimal

import numpy as np
import pytest

from veridist import (
    ExactLifetime,
    ExactValue,
    RightCensoredLifetime,
    RightCensoredValue,
    cdf,
    lifetimes_from_arrays,
    logpdf,
    ppf,
    sf,
    values_from_arrays,
)


# --------------------------------------------------------------------------- observation types

class TestLifetimeValidation:
    def test_zero_time_is_allowed(self):
        assert ExactLifetime(0.0).time == 0.0

    def test_positive_time(self):
        assert ExactLifetime(3.5).time == 3.5

    def test_negative_time_rejected(self):
        with pytest.raises(ValueError):
            ExactLifetime(-1.0)

    def test_nan_rejected(self):
        with pytest.raises(ValueError):
            ExactLifetime(float("nan"))

    def test_inf_rejected(self):
        with pytest.raises(ValueError):
            ExactLifetime(float("inf"))

    def test_bool_rejected(self):
        with pytest.raises(TypeError):
            ExactLifetime(True)

    def test_string_rejected(self):
        with pytest.raises(TypeError):
            ExactLifetime("1.5")

    def test_decimal_allowed(self):
        assert ExactLifetime(Decimal("1.5")).time == 1.5

    def test_right_censored_zero_allowed(self):
        assert RightCensoredLifetime(0.0).time == 0.0

    def test_right_censored_negative_rejected(self):
        with pytest.raises(ValueError):
            RightCensoredLifetime(-0.5)


class TestValueValidation:
    def test_negative_allowed(self):
        # normal / gumbel support the whole real line
        assert ExactValue(-3.0).value == -3.0

    def test_nan_rejected(self):
        with pytest.raises(ValueError):
            ExactValue(float("nan"))

    def test_inf_rejected(self):
        with pytest.raises(ValueError):
            ExactValue(float("inf"))

    def test_bool_rejected(self):
        with pytest.raises(TypeError):
            ExactValue(False)

    def test_right_censored_value(self):
        assert RightCensoredValue(2.5).value == 2.5


# --------------------------------------------------------------------------- arrays -> observations

class TestArraysToObservations:
    def test_lifetimes_from_arrays_basic(self):
        obs = lifetimes_from_arrays([1.0, 2.0, 3.0], [1, 1, 0])
        assert len(obs) == 3
        assert isinstance(obs[0], ExactLifetime)
        assert isinstance(obs[2], RightCensoredLifetime)

    def test_lifetimes_length_mismatch_rejected(self):
        with pytest.raises((ValueError, TypeError)):
            lifetimes_from_arrays([1.0, 2.0], [1, 1, 0])

    def test_values_from_arrays(self):
        obs = values_from_arrays([-1.0, 2.0], [1, 1])
        assert all(isinstance(o, ExactValue) for o in obs)

    def test_values_negative_time_in_lifetime_rejected(self):
        with pytest.raises(ValueError):
            lifetimes_from_arrays([-1.0], [1])


# --------------------------------------------------------------------------- scalar op validation

class TestParameterValidation:
    @pytest.mark.parametrize("family,params,bad", [
        ("exponential", {"rate": 0.0}, "non-positive rate"),
        ("exponential", {"rate": -1.0}, "negative rate"),
        ("exponential", {"rate": float("nan")}, "nan rate"),
        ("normal", {"mu": float("inf"), "sigma": 1.0}, "inf mu"),
        ("normal", {"mu": 0.0, "sigma": 0.0}, "zero sigma"),
        ("gamma", {"shape": 0.0, "scale": 1.0}, "zero shape"),
        ("weibull_min", {"shape": 1.0, "scale": -1.0}, "negative scale"),
        ("lognormal", {"mu_log": 0.0, "sigma_log": 0.0}, "zero sigma_log"),
    ])
    def test_invalid_parameter_rejected(self, family, params, bad):
        with pytest.raises((ValueError, TypeError)):
            cdf(family, 1.0, **params)

    def test_missing_parameter_rejected(self):
        with pytest.raises(TypeError):
            cdf("normal", 1.0, mu=0.0)  # sigma missing

    def test_unknown_parameter_rejected(self):
        with pytest.raises(TypeError):
            cdf("exponential", 1.0, rate=1.0, extra=2.0)


class TestPointAndProbabilityValidation:
    def test_nan_point_rejected(self):
        with pytest.raises(ValueError):
            cdf("normal", float("nan"), mu=0.0, sigma=1.0)

    def test_inf_point_rejected(self):
        with pytest.raises(ValueError):
            cdf("exponential", float("inf"), rate=1.0)

    def test_bool_point_rejected(self):
        with pytest.raises((TypeError, ValueError)):
            cdf("normal", True, mu=0.0, sigma=1.0)

    @pytest.mark.parametrize("q", [0.0, 1.0, -0.1, 1.1, float("nan")])
    def test_probability_out_of_open_unit_rejected(self, q):
        with pytest.raises(ValueError):
            ppf("normal", q, mu=0.0, sigma=1.0)


# --------------------------------------------------------------------------- support boundaries

class TestSupportBoundaries:
    def test_lifetime_cdf_at_zero_is_zero(self):
        # weibull/gamma/lognormal: cdf(0) = 0, sf(0) = 1
        for family, params in [
            ("weibull_min", {"shape": 1.5, "scale": 2.0}),
            ("gamma", {"shape": 2.0, "scale": 1.0}),
            ("lognormal", {"mu_log": 0.0, "sigma_log": 1.0}),
        ]:
            assert cdf(family, 0.0, **params) == 0.0
            assert sf(family, 0.0, **params) == 1.0

    def test_exponential_logpdf_at_zero_is_log_rate(self):
        # exponential has closed support [0,inf); logpdf(0) = log(rate)
        rate = 2.0
        got = logpdf("exponential", 0.0, rate=rate)
        assert math.isclose(got, math.log(rate), rel_tol=1e-15, abs_tol=0.0)

    def test_exponential_cdf_below_zero_is_zero(self):
        assert cdf("exponential", -5.0, rate=1.0) == 0.0
        assert sf("exponential", -5.0, rate=1.0) == 1.0

    def test_gamma_logpdf_outside_support_is_ninf(self):
        assert logpdf("gamma", 0.0, shape=2.0, scale=1.0) == float("-inf")
        assert logpdf("gamma", -1.0, shape=2.0, scale=1.0) == float("-inf")


# --------------------------------------------------------------------------- array vs scalar equivalence

class TestArrayScalarEquivalence:
    """logpdf/cdf/sf/ppf on a scalar array must equal the scalar result."""

    @pytest.mark.parametrize("family,params", [
        ("exponential", {"rate": 1.3}),
        ("normal", {"mu": 0.0, "sigma": 1.0}),
        ("gamma", {"shape": 2.0, "scale": 1.5}),
        ("weibull_min", {"shape": 1.8, "scale": 2.0}),
        ("lognormal", {"mu_log": 0.0, "sigma_log": 0.7}),
        ("gumbel_right", {"location": 0.0, "scale": 1.0}),
    ])
    def test_cdf_array_matches_scalar(self, family, params):
        x = np.array([0.5, 1.0, 2.5])
        got = cdf(family, x, **params)
        assert isinstance(got, np.ndarray)
        for xi in x:
            assert math.isclose(got[list(x).index(float(xi))],
                                cdf(family, float(xi), **params),
                                rel_tol=1e-15, abs_tol=1e-15)

    def test_scalar_input_returns_python_float(self):
        got = cdf("exponential", 1.0, rate=1.0)
        assert type(got) is float

    def test_scalar_array_call_returns_python_float(self):
        # 0-d numpy array is a scalar call -> Python float
        got = cdf("normal", np.float64(0.0), mu=0.0, sigma=1.0)
        assert isinstance(got, float)
