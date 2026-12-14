"""Goodness of fit accepts right-censored lifetimes for the four lifetime families.

WP-2 of the gap-closure plan: ``refit_monte_carlo_gof`` and ``assess_families``
accept mixed exact and right-censored lifetime observations for ``exponential``,
``weibull_min``, ``lognormal`` and ``gamma``.  The censored null is simulated
with the same observation times and censoring pattern — a censored design time
censors the simulated lifetime exactly as it censored the observed one, and an
exact observation stays exact — every replicate is refit with the family's
censored maximum likelihood, and the p-value protocol, the typed failures, the
seed determinism and the observation limits are unchanged from the uncensored
cells.  A censored cell names its calibration path ``refit_monte_carlo_censored``.

Still refused loudly: left- and interval-censored observations, truncation
windows, value observations given to a lifetime family, censored observations
given to ``normal`` or ``gumbel_right`` (their goodness of fit stays exact-only
until a cited specification exists), and every observation object for the scale
engine.  ``bootstrap_interval`` stays exact-only in this release.
"""

from __future__ import annotations

import dataclasses
import unittest
from typing import Any
from unittest.mock import patch

import numpy as np

from veridist import (
    ExactLifetime,
    ExactValue,
    IntervalCensoredLifetime,
    IntervalCensoredValue,
    LeftCensoredLifetime,
    LeftCensoredValue,
    RightCensoredLifetime,
    RightCensoredValue,
    fit,
    inference,
    scale,
)
from veridist.inference import (
    GofFitError,
    GofStatistic,
    MonteCarloRefitFailure,
    RefitGofRefused,
    RefitRefusedReason,
    SelectionCode,
    assess_families,
    bootstrap_interval,
    refit_monte_carlo_gof,
)
from veridist.scale._sources import NumpySource

LIFETIME_FAMILIES = ("exponential", "weibull_min", "lognormal", "gamma")

#: Eight deterministic lifetimes, three of them right-censored at their time.
MIXED_TIMES = (1.0, 2.5, 3.0, 4.5, 6.0, 8.0, 12.0, 18.0)
MIXED_EVENTS = (1, 1, 0, 1, 0, 1, 0, 1)


def mixed_sample() -> list[Any]:
    return [
        ExactLifetime(time) if event else RightCensoredLifetime(time)
        for time, event in zip(MIXED_TIMES, MIXED_EVENTS, strict=True)
    ]


def exact_only_sample() -> list[Any]:
    return [ExactLifetime(time) for time in MIXED_TIMES]


class CensoredAcceptanceTests(unittest.TestCase):
    def test_refit_gof_accepts_mixed_exact_and_right_censored_lifetimes(self) -> None:
        for family in LIFETIME_FAMILIES:
            with self.subTest(family=family):
                result = refit_monte_carlo_gof(
                    observations=mixed_sample(),
                    family=family,
                    statistics=frozenset({GofStatistic.KS}),
                    replicates=8,
                    rng=np.random.default_rng(20261214),
                )
                self.assertEqual(result.successful_replicates + result.failed_replicates, 8)
                self.assertEqual(result.method, "refit_monte_carlo_censored")
                self.assertEqual(result.primary_statistic, GofStatistic.KS)
                for p_value in result.p_values.values():
                    self.assertGreaterEqual(p_value, 1.0 / 9.0)
                    self.assertLessEqual(p_value, 1.0)

    def test_the_censored_result_is_deterministic_for_a_seed(self) -> None:
        first = refit_monte_carlo_gof(
            observations=mixed_sample(),
            family="weibull_min",
            statistics=frozenset({GofStatistic.KS, GofStatistic.AD, GofStatistic.CVM}),
            replicates=8,
            rng=np.random.default_rng(7),
        )
        second = refit_monte_carlo_gof(
            observations=mixed_sample(),
            family="weibull_min",
            statistics=frozenset({GofStatistic.KS, GofStatistic.AD, GofStatistic.CVM}),
            replicates=8,
            rng=np.random.default_rng(7),
        )
        self.assertEqual(first, second)
        self.assertEqual(set(first.p_values), set(GofStatistic))

    def test_plain_values_and_exact_only_typed_samples_keep_the_uncensored_cells(
        self,
    ) -> None:
        for family in LIFETIME_FAMILIES:
            with self.subTest(family=family):
                plain = refit_monte_carlo_gof(
                    observations=list(MIXED_TIMES),
                    family=family,
                    statistics=frozenset({GofStatistic.KS}),
                    replicates=6,
                    rng=np.random.default_rng(3),
                )
                typed = refit_monte_carlo_gof(
                    observations=exact_only_sample(),
                    family=family,
                    statistics=frozenset({GofStatistic.KS}),
                    replicates=6,
                    rng=np.random.default_rng(3),
                )
                self.assertEqual(plain, typed)
                self.assertEqual(plain.method, "refit_monte_carlo")

    def test_plain_and_typed_observations_may_mix(self) -> None:
        observations: list[Any] = [*MIXED_TIMES[:4], RightCensoredLifetime(6.0), *MIXED_TIMES[6:]]
        result = refit_monte_carlo_gof(
            observations=observations,
            family="lognormal",
            statistics=frozenset({GofStatistic.KS}),
            replicates=6,
            rng=np.random.default_rng(5),
        )
        self.assertEqual(result.successful_replicates + result.failed_replicates, 6)
        self.assertEqual(result.method, "refit_monte_carlo_censored")


class CensoredRefusalTests(unittest.TestCase):
    def assert_refused(self, call: Any, *fragments: str) -> None:
        with self.assertRaises(TypeError) as captured:
            call()
        message = str(captured.exception)
        for fragment in fragments:
            self.assertIn(fragment, message)

    def test_left_and_interval_censoring_and_truncation_stay_refused(self) -> None:
        rows = [
            [LeftCensoredLifetime(2.0), ExactLifetime(3.0), ExactLifetime(4.0)],
            [IntervalCensoredLifetime(1.0, 2.0), ExactLifetime(3.0), ExactLifetime(4.0)],
            [ExactLifetime(3.0, truncation_upper=9.0), ExactLifetime(4.0), ExactLifetime(5.0)],
            [
                RightCensoredLifetime(3.0, truncation_lower=1.0, truncation_upper=9.0),
                ExactLifetime(4.0),
                ExactLifetime(5.0),
            ],
        ]
        for sample in rows:
            with self.subTest(sample=sample[0]):
                self.assert_refused(
                    lambda sample=sample: refit_monte_carlo_gof(
                        observations=sample,
                        family="weibull_min",
                        statistics=frozenset({GofStatistic.KS}),
                        replicates=5,
                        rng=np.random.default_rng(1),
                    ),
                    "not supported",
                )

    def test_value_observations_are_refused_for_the_lifetime_cells(self) -> None:
        self.assert_refused(
            lambda: refit_monte_carlo_gof(
                observations=[ExactValue(1.0), ExactValue(2.0), ExactValue(3.0)],
                family="weibull_min",
                statistics=frozenset({GofStatistic.KS}),
                replicates=5,
                rng=np.random.default_rng(1),
            ),
            "not supported",
        )

    def test_censored_observations_are_refused_for_the_value_families(self) -> None:
        for family in ("normal", "gumbel_right"):
            with self.subTest(family=family):
                self.assert_refused(
                    lambda family=family: refit_monte_carlo_gof(
                        observations=[
                            ExactValue(1.0),
                            RightCensoredValue(2.0),
                            ExactValue(3.0),
                        ],
                        family=family,
                        statistics=frozenset({GofStatistic.KS}),
                        replicates=5,
                        rng=np.random.default_rng(1),
                    ),
                    "exactly observed",
                )

    def test_the_scale_engine_still_refuses_every_observation_object(self) -> None:
        with self.assertRaises(TypeError):
            scale.fit(tuple(mixed_sample()), "weibull_min")

    def test_truncated_value_observations_are_refused(self) -> None:
        self.assert_refused(
            lambda: refit_monte_carlo_gof(
                observations=[
                    ExactValue(1.0, truncation_upper=9.0),
                    ExactValue(2.0),
                    ExactValue(3.0),
                ],
                family="weibull_min",
                statistics=frozenset({GofStatistic.KS}),
                replicates=5,
                rng=np.random.default_rng(1),
            ),
            "not supported",
        )

    def test_left_and_interval_censored_value_observations_are_refused(self) -> None:
        for observations in (
            [LeftCensoredValue(1.0), ExactValue(2.0), ExactValue(3.0)],
            [IntervalCensoredValue(1.0, 2.0), ExactValue(2.0), ExactValue(3.0)],
        ):
            with self.subTest(observations=observations):
                self.assert_refused(
                    lambda observations=observations: refit_monte_carlo_gof(
                        observations=observations,
                        family="weibull_min",
                        statistics=frozenset({GofStatistic.KS}),
                        replicates=5,
                        rng=np.random.default_rng(1),
                    ),
                    "not supported",
                )

    def test_bootstrap_interval_stays_exact_only(self) -> None:
        self.assert_refused(
            lambda: bootstrap_interval(
                observations=mixed_sample(),
                family="weibull_min",
                parameter="scale",
                replicates=5,
                rng=np.random.default_rng(1),
            ),
            "not supported",
        )


class CensoredAssessmentTests(unittest.TestCase):
    def test_assess_families_accepts_censored_lifetimes(self) -> None:
        assessment = assess_families(
            observations=mixed_sample(),
            families=("exponential", "weibull_min", "gamma"),
            statistic=GofStatistic.KS,
            replicates=6,
            rng=np.random.default_rng(11),
        )
        self.assertEqual(
            [row.family.value for row in assessment.candidates],
            ["exponential", "weibull_min", "gamma"],
        )
        for row in assessment.candidates:
            with self.subTest(family=row.family.value):
                self.assertIsNone(row.failure_code)
                self.assertGreater(row.p_value, 0.0)
        self.assertEqual(assessment.method, "refit_monte_carlo_censored")
        selection = assessment.selection
        if selection.code is SelectionCode.SELECTED:
            self.assertIsNotNone(selection.selected_family)
            self.assertIn(selection.selected_family, {"exponential", "weibull_min", "gamma"})
        else:
            self.assertIs(selection.code, SelectionCode.NONE_ADEQUATE)
            self.assertIsNone(selection.selected_family)

    def test_value_families_get_unsupported_rows_for_a_censored_sample(self) -> None:
        assessment = assess_families(
            observations=mixed_sample(),
            families=("normal", "weibull_min"),
            statistic=GofStatistic.KS,
            replicates=6,
            rng=np.random.default_rng(11),
        )
        rows = {row.family.value: row for row in assessment.candidates}
        self.assertEqual(rows["normal"].failure_code, "CENSORED_NOT_SUPPORTED")
        self.assertIsNone(rows["weibull_min"].failure_code)

    def test_an_explicit_value_family_with_censored_observations_is_refused(self) -> None:
        with self.assertRaises(TypeError) as captured:
            assess_families(
                observations=mixed_sample(),
                families=("normal",),
                statistic=GofStatistic.KS,
                replicates=6,
                rng=np.random.default_rng(11),
            )
        self.assertIn("exactly observed", str(captured.exception))


class CensoredTypedFailureTests(unittest.TestCase):
    def test_a_scale_source_is_refused_before_anything_is_fitted(self) -> None:
        with self.assertRaises(RefitGofRefused):
            refit_monte_carlo_gof(
                observations=NumpySource(np.ones(5)),  # type: ignore[arg-type]
                family="weibull_min",
                statistics=frozenset({GofStatistic.KS}),
                replicates=5,
                rng=np.random.default_rng(1),
            )

    def test_a_degenerate_observed_fit_raises_the_typed_failure_code(self) -> None:
        # Every observation censored at the same time leaves the censored MLE
        # nothing to estimate; the observed fit's typed failure surfaces before
        # any replicate is drawn.
        sample = [RightCensoredLifetime(1.0)] * 8
        with self.assertRaises(GofFitError):
            refit_monte_carlo_gof(
                observations=sample,
                family="gamma",
                statistics=frozenset({GofStatistic.KS}),
                replicates=4,
                rng=np.random.default_rng(2),
            )

    def test_an_oversized_generator_is_refused_by_the_row_limit(self) -> None:
        # A generator is not sized, so the length pre-check cannot fire; the
        # read-ahead limit must refuse it before anything is fitted or drawn.
        def endless() -> Any:
            yield from (1.0, 2.0, 3.0)
            yield from (4.0,) * 100

        with self.assertRaises(RefitGofRefused) as caught:
            refit_monte_carlo_gof(
                observations=endless(),
                family="exponential",
                statistics=frozenset({GofStatistic.KS}),
                replicates=5,
                rng=np.random.default_rng(1),
                max_observations=10,
            )
        self.assertIs(caught.exception.reason, RefitRefusedReason.ROW_LIMIT_EXCEEDED)

    def test_an_oversized_generator_is_refused_by_assessment_too(self) -> None:
        def endless() -> Any:
            yield from (1.0, 2.0, 3.0)
            yield from (4.0,) * 100

        with self.assertRaises(RefitGofRefused) as caught:
            assess_families(
                observations=endless(),
                statistic=GofStatistic.KS,
                replicates=5,
                rng=np.random.default_rng(1),
                max_observations=10,
            )
        self.assertIs(caught.exception.reason, RefitRefusedReason.ROW_LIMIT_EXCEEDED)


class CensoredFailureAccountingTests(unittest.TestCase):
    """The censored cell counts refit failures exactly like the uncensored one."""

    OUTCOMES = ("ok", "failure", "not_converged", "arithmetic", "value")

    #: Twenty-four deterministic lifetimes, eight of them right-censored.
    WIDE_TIMES = (
        1.0, 1.8, 2.5, 3.4, 4.5, 5.2, 6.0, 7.3, 8.0, 9.6,
        11.0, 12.5, 14.0, 16.0, 18.0, 21.0, 24.0, 28.0, 33.0, 40.0,
        48.0, 60.0, 75.0, 95.0,
    )
    WIDE_CENSORED = frozenset({3.4, 9.6, 16.0, 24.0, 33.0, 48.0, 75.0, 95.0})

    def wide_sample(self) -> list[Any]:
        return [
            RightCensoredLifetime(time) if time in self.WIDE_CENSORED else ExactLifetime(time)
            for time in self.WIDE_TIMES
        ]

    def test_an_unrepresentable_observed_cdf_is_a_fit_error(self) -> None:
        def broken(family: Any, x: Any, /, **parameters: Any) -> Any:
            return np.full(len(x), np.nan)

        with patch.object(inference, "cdf", side_effect=broken):
            with self.assertRaises(GofFitError) as caught:
                refit_monte_carlo_gof(
                    observations=mixed_sample(),
                    family="weibull_min",
                    statistics=frozenset({GofStatistic.KS}),
                    replicates=5,
                    rng=np.random.default_rng(1),
                )
        self.assertEqual(caught.exception.code, "NOT_REPRESENTABLE")

    def test_replicate_failures_are_counted_not_retried(self) -> None:
        observations = self.wide_sample()
        real = fit("weibull_min", observations)
        failure = fit("weibull_min", [ExactLifetime(2.0)] * 4)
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

        with patch.object(inference, "_fit_family", side_effect=fitter):
            result = refit_monte_carlo_gof(
                observations=observations,
                family="weibull_min",
                statistics=frozenset({GofStatistic.KS}),
                replicates=10,
                rng=np.random.default_rng(3),
            )
        # Replicates 1 and 6 fit; the other eight scripted outcomes fail.
        self.assertEqual(result.requested_replicates, 10)
        self.assertEqual(result.successful_replicates, 2)
        self.assertEqual(result.failed_replicates, 8)

    def test_every_replicate_failing_is_an_error(self) -> None:
        observations = self.wide_sample()
        real = fit("weibull_min", observations)
        calls = {"count": 0}

        def fitter(name: Any, values: Any, /, **options: Any) -> Any:
            calls["count"] += 1
            if calls["count"] == 1:  # the observed sample
                return real
            raise ArithmeticError("synthetic refit failure")

        with patch.object(inference, "_fit_family", side_effect=fitter):
            with self.assertRaises(MonteCarloRefitFailure):
                refit_monte_carlo_gof(
                    observations=observations,
                    family="weibull_min",
                    statistics=frozenset({GofStatistic.KS}),
                    replicates=10,
                    rng=np.random.default_rng(4),
                )

    def test_tied_event_and_censoring_times_run_deterministically(self) -> None:
        observations = [
            ExactLifetime(5.0),
            RightCensoredLifetime(5.0),
            ExactLifetime(2.0),
            RightCensoredLifetime(8.0),
            ExactLifetime(6.5),
            RightCensoredLifetime(9.0),
            ExactLifetime(3.0),
            ExactLifetime(7.5),
        ]
        first = refit_monte_carlo_gof(
            observations=observations,
            family="weibull_min",
            statistics=frozenset({GofStatistic.KS}),
            replicates=8,
            rng=np.random.default_rng(21),
        )
        second = refit_monte_carlo_gof(
            observations=observations,
            family="weibull_min",
            statistics=frozenset({GofStatistic.KS}),
            replicates=8,
            rng=np.random.default_rng(21),
        )
        self.assertEqual(first, second)
        self.assertEqual(first.method, "refit_monte_carlo_censored")


class CensoredAssessmentAdmissionTests(unittest.TestCase):
    def test_value_typed_observations_get_unsupported_rows_for_lifetime_families(
        self,
    ) -> None:
        assessment = assess_families(
            observations=[
                ExactValue(1.0),
                RightCensoredValue(2.0),
                ExactValue(3.0),
                ExactValue(4.0),
            ],
            families=("weibull_min", "gamma"),
            statistic=GofStatistic.KS,
            replicates=6,
            rng=np.random.default_rng(11),
        )
        rows = {row.family.value: row for row in assessment.candidates}
        self.assertEqual(rows["weibull_min"].failure_code, "INVALID_SUPPORT")
        self.assertEqual(rows["gamma"].failure_code, "INVALID_SUPPORT")

    def test_mixing_lifetime_and_value_observations_is_refused(self) -> None:
        for observations in (
            [ExactLifetime(1.0), ExactValue(2.0), ExactValue(3.0)],
            [ExactValue(1.0), ExactLifetime(2.0), ExactValue(3.0)],
        ):
            with self.subTest(observations=observations):
                with self.assertRaises(TypeError) as captured:
                    assess_families(
                        observations=observations,
                        statistic=GofStatistic.KS,
                        replicates=6,
                        rng=np.random.default_rng(11),
                    )
                self.assertIn("mixing", str(captured.exception))

    def test_truncated_observations_are_refused_by_assessment(self) -> None:
        with self.assertRaises(TypeError) as captured:
            assess_families(
                observations=[
                    ExactLifetime(3.0, truncation_upper=9.0),
                    ExactLifetime(4.0),
                    ExactLifetime(5.0),
                ],
                statistic=GofStatistic.KS,
                replicates=6,
                rng=np.random.default_rng(11),
            )
        self.assertIn("not supported", str(captured.exception))

    def test_left_and_interval_censored_value_observations_are_refused_by_assessment(
        self,
    ) -> None:
        for observations in (
            [LeftCensoredValue(1.0), ExactValue(2.0), ExactValue(3.0)],
            [IntervalCensoredValue(1.0, 2.0), ExactValue(2.0), ExactValue(3.0)],
        ):
            with self.subTest(observations=observations):
                with self.assertRaises(TypeError) as captured:
                    assess_families(
                        observations=observations,
                        statistic=GofStatistic.KS,
                        replicates=6,
                        rng=np.random.default_rng(11),
                    )
                self.assertIn("not supported", str(captured.exception))


if __name__ == "__main__":
    unittest.main()
