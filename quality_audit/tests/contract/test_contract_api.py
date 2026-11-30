"""Contract/API tests: public signatures, option forwarding, return types,
exception contracts, and the log-likelihood chunk reducers' invariance.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

from veridist import (
    ExactLifetime,
    ExactValue,
    RightCensoredLifetime,
    cdf,
    fit,
    logpdf,
    ppf,
    sample,
    sf,
)
from veridist.families.registry import FamilyId  # noqa: F401
from veridist.statistics.lifetime_log_likelihood import (  # noqa: F401
    reduce_lifetime_log_likelihood_chunks,
    reduce_value_log_likelihood_chunks,
)
from veridist.families.results import FitFailure, FitSuccess  # noqa: F401


# --------------------------------------------------------------------------- fit() contract

class TestFitContract:
    def test_fit_returns_success_or_failure_protocol(self):
        result = fit("exponential", (ExactLifetime(1.0), ExactLifetime(2.0)))
        assert isinstance(result, FitSuccess)

    def test_fit_unknown_family_raises_valueerror(self):
        with pytest.raises(ValueError):
            fit("does_not_exist", (ExactLifetime(1.0),))

    def test_fit_non_string_family_raises_typeerror(self):
        with pytest.raises(TypeError):
            fit(123, (ExactLifetime(1.0),))

    def test_fit_exponential_rejects_options(self):
        # the exponential fit takes no options
        with pytest.raises(TypeError):
            fit("exponential", (ExactLifetime(1.0),), frequency_weights=(1,))

    def test_weibull_fixed_shape_option_accepted(self):
        # weibull_min additionally accepts fixed_shape
        data = tuple(ExactLifetime(float(v)) for v in [1.0, 2.0, 3.0, 4.0, 5.0])
        result = fit("weibull_min", data, fixed_shape=2.0)
        assert isinstance(result, FitSuccess)
        assert math.isclose(result.parameters["shape"], 2.0, rel_tol=1e-12, abs_tol=0.0)

    def test_normal_rejects_lifetime_type_pair(self):
        # normal needs ExactValue, not ExactLifetime
        with pytest.raises(TypeError):
            fit("normal", (ExactLifetime(1.0), ExactLifetime(2.0)))

    def test_exponential_rejects_value_type_pair(self):
        # exponential needs ExactLifetime, not ExactValue
        with pytest.raises(TypeError):
            fit("exponential", (ExactValue(1.0), ExactValue(2.0)))

    def test_success_has_consistent_counts(self):
        obs = (ExactLifetime(1.0), ExactLifetime(2.0), RightCensoredLifetime(3.0))
        result = fit("exponential", obs)
        assert isinstance(result, FitSuccess)
        assert result.observation_count == result.event_count + result.censored_count
        assert (result.event_count, result.censored_count) == (2, 1)


# --------------------------------------------------------------------------- sample() contract

class TestSampleContract:
    def test_sample_requires_rng(self):
        with pytest.raises(TypeError):
            sample("exponential", 10, rate=1.0)  # no rng

    def test_sample_rejects_non_generator(self):
        with pytest.raises(TypeError):
            sample("exponential", 10, rng=12345, rate=1.0)

    def test_sample_negative_size_rejected(self):
        rng = np.random.default_rng(0)
        with pytest.raises(ValueError):
            sample("exponential", -1, rng=rng, rate=1.0)

    def test_sample_zero_size_returns_empty(self):
        rng = np.random.default_rng(0)
        out = sample("exponential", 0, rng=rng, rate=1.0)
        assert len(np.asarray(out)) == 0

    def test_sample_rejects_array_params(self):
        rng = np.random.default_rng(0)
        with pytest.raises(TypeError):
            sample("normal", 5, rng=rng, mu=np.array([0.0]), sigma=1.0)

    def test_sample_is_deterministic_given_seed(self):
        a = sample("exponential", 100, rng=np.random.default_rng(5), rate=1.0)
        b = sample("exponential", 100, rng=np.random.default_rng(5), rate=1.0)
        assert np.array_equal(np.asarray(a), np.asarray(b))


# --------------------------------------------------------------------------- log-likelihood reducers

class TestLogLikelihoodReducerInvariance:
    """The mergeable reducers must be independent of how the data is chunked."""

    @pytest.mark.parametrize("family,params", [
        ("gamma", {"shape": 2.0, "scale": 1.5}),
        ("weibull_min", {"shape": 1.7, "scale": 2.0}),
        ("lognormal", {"mu_log": 0.0, "sigma_log": 0.6}),
        ("exponential", {"rate": 1.0}),
    ])
    def test_lifetime_ll_chunk_invariant(self, family, params):
        rng = np.random.default_rng(42)
        if family == "gamma":
            vals = np.abs(rng.gamma(2.0, 1.5, 200)) + 1e-9
        elif family == "weibull_min":
            vals = np.abs(rng.weibull(1.7, 200) * 2.0) + 1e-9
        elif family == "lognormal":
            vals = np.abs(rng.lognormal(0.0, 0.6, 200)) + 1e-9
        else:
            vals = rng.exponential(1.0, 200) + 1e-9
        obs = [ExactLifetime(float(v)) for v in vals]

        def chunks(step):
            for i in range(0, len(obs), step):
                yield obs[i : i + step]

        def ll(step):
            r = reduce_lifetime_log_likelihood_chunks(FamilyId(family), chunks(step), **params)
            return r.total_log_likelihood

        assert math.isclose(ll(1), ll(50), rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(ll(50), ll(200), rel_tol=1e-12, abs_tol=1e-12)

    def test_value_ll_matches_scipy_for_normal(self):
        """The value reducer's normal log-likelihood equals sum of scipy logpdfs."""
        from veridist.statistics.lifetime_log_likelihood import (
            reduce_value_log_likelihood_chunks,
        )

        rng = np.random.default_rng(3)
        vals = rng.normal(0.0, 1.0, 200)
        obs = [ExactValue(float(v)) for v in vals]
        r = reduce_value_log_likelihood_chunks(FamilyId.NORMAL, [obs], mu=0.0, sigma=1.0)
        from scipy import stats

        ref = float(sum(stats.norm(0.0, 1.0).logpdf(float(v)) for v in vals))
        assert math.isclose(r.total_log_likelihood, ref, rel_tol=1e-10, abs_tol=1e-9)

    def test_lifecycle_reducer_rejects_normal_family(self):
        """The *lifetime* reducer is for exp/weibull/lognormal/gamma only."""
        from veridist.statistics.lifetime_log_likelihood import (
            reduce_lifetime_log_likelihood_chunks,
        )

        obs = [ExactLifetime(1.0)]
        with pytest.raises(ValueError):
            reduce_lifetime_log_likelihood_chunks(FamilyId.NORMAL, [obs], mu=0.0, sigma=1.0)


# --------------------------------------------------------------------------- deprecation contract

class TestDeprecatedForms:
    def test_mapping_form_emits_deprecation_warning(self):
        with pytest.warns(DeprecationWarning):
            cdf("exponential", 1.0, {"rate": 1.0})  # legacy mapping form

    def test_deprecated_form_matches_keyword_form(self):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            legacy = cdf("weibull_min", 2.0, {"shape": 1.5, "scale": 3.0})
        modern = cdf("weibull_min", 2.0, shape=1.5, scale=3.0)
        assert math.isclose(legacy, modern, rel_tol=0.0, abs_tol=0.0)
