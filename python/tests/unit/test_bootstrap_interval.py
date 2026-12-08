"""The percentile bootstrap confidence interval of one fitted parameter."""

from __future__ import annotations

import dataclasses
import unittest
from collections.abc import Callable
from typing import Any
from unittest.mock import patch

import numpy as np

from veridist import fit, inference
from veridist.domain.lifetimes import ExactLifetime
from veridist.domain.values import ExactValue
from veridist.families.registry import FamilyId
from veridist.inference import (
    BootstrapInterval,
    GofFitError,
    MonteCarloRefitFailure,
    RefitGofRefused,
    RefitRefusedReason,
    _linear_quantile,
    bootstrap_interval,
)
from veridist.scale._sources import NumpySource


def interval(
    family: Any,
    observations: Any,
    parameter: Any,
    seed: int,
    **overrides: Any,
) -> BootstrapInterval:
    arguments: dict[str, Any] = {
        "observations": observations,
        "family": family,
        "parameter": parameter,
        "replicates": 40,
        "rng": np.random.default_rng(seed),
    }
    arguments.update(overrides)
    return bootstrap_interval(**arguments)


def exponential_sample(seed: int, size: int = 40) -> list[float]:
    """Forty draws of the exponential with rate 0.5 (mean 2)."""

    return [float(value) for value in np.random.default_rng(seed).exponential(2.0, size)]


def gamma_sample(seed: int, size: int = 60) -> list[float]:
    """Sixty draws of the gamma with shape 2.0 and scale 1.5."""

    return [float(value) for value in np.random.default_rng(seed).gamma(2.0, 1.5, size)]


def normal_sample(seed: int, size: int = 30) -> list[float]:
    """Thirty draws of the normal with mu 5.0, plus one negative value."""

    values = [float(value) for value in np.random.default_rng(seed).normal(5.0, 2.0, size)]
    return [*values, -2.5]


class HappyPathTests(unittest.TestCase):
    def test_exponential_rate_interval_is_deterministic_and_brackets_the_truth(
        self,
    ) -> None:
        observations = exponential_sample(1)  # rate 0.5
        first = interval("exponential", observations, "rate", 7)
        second = interval("exponential", observations, "rate", 7)
        self.assertEqual(first, second)
        self.assertLess(first.lower, 0.5)
        self.assertLess(0.5, first.upper)
        self.assertLess(first.lower, first.upper)
        self.assertEqual(
            (first.requested_replicates, first.successful_replicates, first.failed_replicates),
            (40, 40, 0),
        )
        self.assertEqual(first.method, "percentile")
        self.assertEqual(first.rng_policy, "caller_owned_generator")

    def test_gamma_shape_interval_brackets_the_truth(self) -> None:
        observations = gamma_sample(3)  # shape 2.0
        result = interval("gamma", observations, "shape", 11, replicates=50)
        self.assertLess(result.lower, 2.0)
        self.assertLess(2.0, result.upper)
        self.assertEqual(result.successful_replicates + result.failed_replicates, 50)

    def test_gamma_scale_interval_brackets_the_truth(self) -> None:
        observations = gamma_sample(3)  # scale 1.5
        result = interval("gamma", observations, "scale", 12, replicates=50)
        self.assertLess(result.lower, 1.5)
        self.assertLess(1.5, result.upper)

    def test_normal_mu_interval_brackets_the_truth_on_the_real_line(self) -> None:
        observations = normal_sample(5)  # mu 5.0, one negative observation
        result = interval("normal", observations, "mu", 13, replicates=40)
        fitted = fit("normal", [ExactValue(value) for value in observations])
        mu = float(fitted.parameters["mu"])
        self.assertLess(result.lower, mu)
        self.assertLess(mu, result.upper)

    def test_family_id_and_string_give_identical_intervals(self) -> None:
        observations = exponential_sample(1)
        by_id = interval(FamilyId.EXPONENTIAL, observations, "rate", 7)
        by_string = interval("exponential", observations, "rate", 7)
        self.assertEqual(by_id, by_string)

    def test_a_lower_confidence_gives_a_narrower_interval(self) -> None:
        observations = exponential_sample(1)
        wide = interval("exponential", observations, "rate", 7, confidence=0.95)
        narrow = interval("exponential", observations, "rate", 7, confidence=0.5)
        self.assertLessEqual(wide.lower, narrow.lower)
        self.assertLessEqual(narrow.upper, wide.upper)


class LinearQuantileTests(unittest.TestCase):
    def test_the_quantile_interpolates_linearly(self) -> None:
        self.assertEqual(_linear_quantile([1.0, 2.0, 3.0, 4.0], 0.25), 1.75)
        self.assertEqual(_linear_quantile([1.0, 2.0, 3.0, 4.0], 0.5), 2.5)
        # The estimates are sorted before the position is taken.
        self.assertEqual(_linear_quantile([4.0, 1.0, 3.0, 2.0], 0.25), 1.75)

    def test_the_ends_and_a_single_estimate(self) -> None:
        self.assertEqual(_linear_quantile([1.0, 2.0, 3.0], 0.0), 1.0)
        self.assertEqual(_linear_quantile([1.0, 2.0, 3.0], 1.0), 3.0)
        self.assertEqual(_linear_quantile([3.0], 0.9), 3.0)


class ReplicateFailureAccountingTests(unittest.TestCase):
    """Failed refits are counted, never retried and never hidden."""

    OUTCOMES = ("ok", "failure", "not_converged", "arithmetic", "value")

    def scripted_fitter(self, observations: list[float]) -> Callable[..., Any]:
        real = fit("gamma", [ExactLifetime(value) for value in observations])
        failure = fit("gamma", [ExactLifetime(2.0)] * 4)
        calls = {"count": 0}

        def fitter(name: Any, values: Any, /, **options: Any) -> Any:
            index = calls["count"]
            calls["count"] += 1
            if index == 0:  # the observed sample
                return fit(name, values)
            outcome = self.OUTCOMES[(index - 1) % len(self.OUTCOMES)]
            if outcome == "ok":
                return fit(name, values)
            if outcome == "failure":
                return failure
            if outcome == "not_converged":
                return dataclasses.replace(real, converged=False)
            if outcome == "arithmetic":
                raise ArithmeticError("synthetic refit failure")
            raise ValueError("synthetic refit failure")

        return fitter

    def test_failed_refits_are_counted(self) -> None:
        observations = gamma_sample(300)
        fitter = self.scripted_fitter(observations)
        with patch.object(inference, "_fit_family", side_effect=fitter):
            result = interval("gamma", observations, "shape", 5, replicates=10)
        self.assertEqual(result.requested_replicates, 10)
        self.assertEqual(result.successful_replicates, 2)
        self.assertEqual(result.failed_replicates, 8)
        self.assertEqual(result.successful_replicates + result.failed_replicates, 10)

    def test_every_replicate_failing_is_the_typed_failure(self) -> None:
        observations = gamma_sample(301)
        real = fit("gamma", [ExactLifetime(value) for value in observations])
        calls = {"count": 0}

        def fitter(name: Any, values: Any, /, **options: Any) -> Any:
            calls["count"] += 1
            if calls["count"] == 1:  # the observed sample
                return real
            raise ArithmeticError("synthetic refit failure")

        with patch.object(inference, "_fit_family", side_effect=fitter):
            with self.assertRaises(MonteCarloRefitFailure) as caught:
                interval("gamma", observations, "shape", 5, replicates=6)
        self.assertEqual(caught.exception.code, "MONTE_CARLO_REFITS_FAILED")
        self.assertEqual(caught.exception.replicates, 6)

    def test_non_finite_draws_count_as_failed_replicates(self) -> None:
        observations = gamma_sample(9)
        real_sample = inference.sample
        calls = {"count": 0}

        def sometimes_infinite(*args: Any, **kwargs: Any) -> Any:
            calls["count"] += 1
            values = real_sample(*args, **kwargs)
            if calls["count"] % 2 == 0:
                values[0] = np.inf
            return values

        with patch.object(inference, "sample", side_effect=sometimes_infinite):
            result = interval("gamma", observations, "shape", 9, replicates=10)
        self.assertEqual((result.successful_replicates, result.failed_replicates), (5, 5))


class ArgumentValidationTests(unittest.TestCase):
    def test_family_must_be_registered(self) -> None:
        with self.assertRaises(ValueError):
            interval("poisson", [1.0, 2.0, 3.0], "rate", 1)
        for bad in (3, None, 1.5):
            with self.subTest(family=bad), self.assertRaises(TypeError):
                interval(bad, [1.0, 2.0, 3.0], "rate", 1)

    def test_observations_must_be_plain_real_numbers(self) -> None:
        rejected: tuple[Any, ...] = (
            [ExactLifetime(1.0), ExactLifetime(2.0), ExactLifetime(3.0)],
            [ExactValue(1.0), ExactValue(2.0), ExactValue(3.0)],
            [1.0, 2.0, "3.0"],
            [1.0, 2.0, None],
            [1.0, 2.0, True],
        )
        for observations in rejected:
            with self.subTest(observations=observations), self.assertRaises(TypeError):
                interval("gamma", observations, "shape", 1)

    def test_observations_must_not_be_empty_or_non_finite(self) -> None:
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            interval("gamma", [], "shape", 1)
        for bad in (float("nan"), float("inf"), float("-inf"), 10**400):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "must be finite"):
                    interval("gamma", [1.0, 2.0, bad, 4.0], "shape", 1)

    def test_lifetime_families_need_strictly_positive_values(self) -> None:
        for family in ("gamma", "exponential", "weibull_min", "lognormal"):
            parameter = "rate" if family == "exponential" else "shape"
            for bad in (0.0, -1.0):
                with self.subTest(family=family, value=bad):
                    with self.assertRaisesRegex(ValueError, "strictly positive"):
                        interval(family, [1.0, 2.0, 3.0, bad], parameter, 1)

    def test_minimum_sample_size_is_three_for_two_parameter_families(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least 3 observations"):
            interval("gamma", [1.0, 2.0], "shape", 1)
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            interval("exponential", [], "rate", 1)

    def test_scale_sources_and_row_limits_are_refused(self) -> None:
        source = NumpySource(np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
        with self.assertRaises(RefitGofRefused) as caught:
            interval("gamma", source, "shape", 1)
        self.assertEqual(caught.exception.reason, RefitRefusedReason.SCALE_SOURCE)
        with self.assertRaises(RefitGofRefused) as caught:
            interval("gamma", [1.0, 2.0, 3.0, 4.0, 5.0], "shape", 1, max_observations=3)
        self.assertEqual(caught.exception.reason, RefitRefusedReason.ROW_LIMIT_EXCEEDED)
        # A non-sized iterator is refused by the same limit past the length check.
        with self.assertRaises(RefitGofRefused) as caught:
            interval("gamma", iter([1.0, 2.0, 3.0, 4.0, 5.0]), "shape", 1, max_observations=3)
        self.assertEqual(caught.exception.reason, RefitRefusedReason.ROW_LIMIT_EXCEEDED)

    def test_parameter_must_name_a_fitted_parameter(self) -> None:
        observations = gamma_sample(30)
        with self.assertRaisesRegex(ValueError, "shape, scale"):
            interval("gamma", observations, "rate", 1)
        with self.assertRaisesRegex(ValueError, "rate"):
            interval("exponential", exponential_sample(1), "shape", 1)
        with self.assertRaises(TypeError):
            interval("gamma", observations, 5, 1)

    def test_confidence_must_be_a_real_interior_probability(self) -> None:
        observations = exponential_sample(1)
        for bad in (0.0, 1.0, float("nan"), True, False, 1, "0.95"):
            with self.subTest(confidence=bad), self.assertRaises(ValueError):
                interval("exponential", observations, "rate", 1, confidence=bad)

    def test_replicates_must_be_a_positive_integer(self) -> None:
        observations = exponential_sample(1)
        for bad in (0, -1, True, "5", 2.0):
            with self.subTest(replicates=bad), self.assertRaises(ValueError):
                interval("exponential", observations, "rate", 1, replicates=bad)

    def test_rng_must_be_a_generator(self) -> None:
        observations = exponential_sample(1)
        for bad in (None, [], object(), np.random.RandomState(1)):
            with self.subTest(rng=bad), self.assertRaises(TypeError):
                interval("exponential", observations, "rate", 1, rng=bad)

    def test_max_observations_must_be_a_positive_integer(self) -> None:
        observations = exponential_sample(1)
        for bad in (0, -1, True, "5"):
            with self.subTest(max_observations=bad), self.assertRaises(ValueError):
                interval("exponential", observations, "rate", 1, max_observations=bad)

    def test_a_failed_observed_fit_raises_the_gof_error_and_draws_nothing(self) -> None:
        observations = [2.0, 2.0, 2.0, 2.0]
        failure = fit("gamma", [ExactLifetime(value) for value in observations])
        generator = np.random.default_rng(1)
        before = generator.bit_generator.state
        with self.assertRaises(GofFitError) as caught:
            interval("gamma", observations, "shape", 1, rng=generator)
        self.assertEqual(caught.exception.code, failure.code.value)
        self.assertEqual(caught.exception.family, FamilyId.GAMMA)
        # No replicate was drawn: the generator is untouched.
        self.assertEqual(generator.bit_generator.state, before)


class BootstrapIntervalDataclassTests(unittest.TestCase):
    def valid(self, **overrides: Any) -> BootstrapInterval:
        arguments: dict[str, Any] = {
            "lower": 1.0,
            "upper": 2.0,
            "requested_replicates": 10,
            "successful_replicates": 9,
            "failed_replicates": 1,
            "method": "percentile",
        }
        arguments.update(overrides)
        return BootstrapInterval(**arguments)

    def test_a_valid_interval_carries_its_facts(self) -> None:
        result = self.valid()
        self.assertEqual(result.method, "percentile")
        self.assertEqual(result.rng_policy, "caller_owned_generator")

    def test_bounds_must_be_ordered_finite_reals(self) -> None:
        with self.assertRaisesRegex(ValueError, "lower must not exceed upper"):
            self.valid(lower=2.0, upper=1.0)
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bound=bad):
                with self.assertRaisesRegex(ValueError, "must be finite"):
                    self.valid(lower=bad)
                with self.assertRaisesRegex(ValueError, "must be finite"):
                    self.valid(upper=bad)
        for bad in ("1.0", True, None):
            with self.subTest(bound=bad), self.assertRaises(TypeError):
                self.valid(lower=bad)

    def test_counts_must_be_non_negative_integers_that_sum(self) -> None:
        for name in ("requested_replicates", "successful_replicates", "failed_replicates"):
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, "non-negative"):
                    self.valid(**{name: -1})
                with self.assertRaises(TypeError):
                    self.valid(**{name: 1.5})
                with self.assertRaises(TypeError):
                    self.valid(**{name: True})
        with self.assertRaisesRegex(ValueError, "must sum"):
            self.valid(successful_replicates=8, failed_replicates=5)

    def test_method_and_rng_policy_must_be_non_empty_strings(self) -> None:
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            self.valid(method="")
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            self.valid(rng_policy="")
        with self.assertRaises(TypeError):
            self.valid(method=5)
        with self.assertRaises(TypeError):
            self.valid(rng_policy=None)


if __name__ == "__main__":
    unittest.main()
