"""Independent invariants for the 0.7 reliability fitting cells."""

from __future__ import annotations

import math
import unittest

import numpy as np

from veridist.domain.lifetimes import ExactLifetime, RightCensoredLifetime


class V1ReliabilityFitTests(unittest.TestCase):
    def test_weibull_shape_one_reduces_to_exponential_likelihood(self) -> None:
        from veridist.families.weibull import fit_weibull

        observations = (
            ExactLifetime(1.0),
            RightCensoredLifetime(2.0),
            ExactLifetime(3.0),
        )
        result = fit_weibull(observations, fixed_shape=1.0)
        self.assertTrue(result.converged)
        self.assertAlmostEqual(result.shape, 1.0, places=15)
        self.assertAlmostEqual(result.scale, 3.0, places=15)
        expected = 2 * math.log(1.0 / 3.0) - 6.0 / 3.0
        self.assertAlmostEqual(result.log_likelihood, expected, places=14)
        self.assertEqual((result.event_count, result.censored_count), (2, 1))

    def test_lognormal_exact_fit_matches_log_space_closed_form(self) -> None:
        from veridist.families.lognormal import fit_lognormal

        observations = tuple(ExactLifetime(value) for value in (1.0, math.e, math.e**2))
        result = fit_lognormal(observations)
        self.assertTrue(result.converged)
        self.assertAlmostEqual(result.mu_log, 1.0, places=14)
        self.assertAlmostEqual(result.sigma_log, math.sqrt(2.0 / 3.0), places=14)
        self.assertEqual(result.restart_failures, 0)

    def test_censored_cells_return_finite_declared_estimates(self) -> None:
        from veridist.families.lognormal import fit_lognormal
        from veridist.families.weibull import fit_weibull

        observations = (
            ExactLifetime(0.5),
            ExactLifetime(1.0),
            RightCensoredLifetime(2.0),
        )
        weibull = fit_weibull(observations)
        lognormal = fit_lognormal(observations)
        self.assertTrue(weibull.complete)
        self.assertTrue(lognormal.complete)
        self.assertTrue(math.isfinite(weibull.log_likelihood))
        self.assertTrue(math.isfinite(lognormal.log_likelihood))

    def test_typed_non_estimates_preserve_the_reason(self) -> None:
        from veridist.families.lognormal import LognormalFitFailureCode, fit_lognormal
        from veridist.families.weibull import WeibullFitFailureCode, fit_weibull

        all_censored = (RightCensoredLifetime(1.0), RightCensoredLifetime(2.0))
        zero_event = (ExactLifetime(0.0),)
        self.assertEqual(fit_weibull(()).code, WeibullFitFailureCode.EMPTY_SAMPLE)
        self.assertEqual(fit_lognormal(()).code, LognormalFitFailureCode.EMPTY_SAMPLE)
        self.assertEqual(
            fit_weibull(all_censored).code, WeibullFitFailureCode.NO_OBSERVED_EVENTS
        )
        self.assertEqual(
            fit_lognormal(all_censored).code, LognormalFitFailureCode.NO_OBSERVED_EVENTS
        )
        self.assertEqual(fit_weibull(zero_event).code, WeibullFitFailureCode.INVALID_SUPPORT)
        self.assertEqual(fit_lognormal(zero_event).code, LognormalFitFailureCode.INVALID_SUPPORT)

    def test_invalid_fixed_shape_raises_instead_of_reporting_a_statistical_failure(
        self,
    ) -> None:
        # A non-positive/non-finite `fixed_shape` is a programmer error: it used
        # to be raised inside the fit's `try`, so the `except (ArithmeticError,
        # OverflowError, ValueError)` converted it into an OPTIMIZER_EXHAUSTED
        # statistical failure. It is validated before the try now and always
        # raises -- a real-but-unusable value raises ValueError, a non-real one
        # raises TypeError, exactly as before for the TypeError class.
        from veridist.families.weibull import fit_weibull

        observations = (ExactLifetime(1.0), ExactLifetime(2.0))
        for bad in (0.0, -1.0, float("nan"), float("inf"), -float("inf"), -0.0):
            with self.subTest(fixed_shape=repr(bad)):
                with self.assertRaises(ValueError):
                    fit_weibull(observations, fixed_shape=bad)
        for bad in ("one", True, False, 1 + 2j, [2.0]):
            with self.subTest(fixed_shape=repr(bad)):
                with self.assertRaises(TypeError):
                    fit_weibull(observations, fixed_shape=bad)

    def test_explicit_none_fixed_shape_estimates_the_shape_freely(self) -> None:
        # `fixed_shape=None` is the documented default sentinel for "estimate
        # the shape"; passing it explicitly must behave exactly like omitting
        # it -- a free fit, never a raise and never a failure result.
        from veridist.families.weibull import fit_weibull

        observations = (ExactLifetime(1.0), ExactLifetime(2.5), ExactLifetime(4.0))
        explicit = fit_weibull(observations, fixed_shape=None)
        self.assertTrue(explicit.converged)
        self.assertNotEqual(getattr(explicit, "code", None), "DEGENERATE_SAMPLE")
        self.assertEqual(explicit, fit_weibull(observations))

    def test_valid_fixed_shape_is_kept_exactly(self) -> None:
        from veridist.families.weibull import fit_weibull

        observations = (ExactLifetime(1.0), ExactLifetime(2.5), ExactLifetime(4.0))
        for shape in (1.0, 1.3, 2.5):
            with self.subTest(fixed_shape=shape):
                result = fit_weibull(observations, fixed_shape=shape)
                self.assertTrue(result.converged)
                self.assertEqual(result.shape, shape)

    def test_an_overflowing_fixed_shape_still_reports_the_statistical_failure(self) -> None:
        # A huge but valid fixed_shape overflows `exp(shape * log_time)` inside
        # the likelihood: that remains the OPTIMIZER_EXHAUSTED statistical
        # failure (a numerical property of the sample), not a raise.
        from veridist.families.weibull import WeibullFitFailure, WeibullFitFailureCode, fit_weibull

        observations = (ExactLifetime(1.0), ExactLifetime(2.5), ExactLifetime(4.0))
        result = fit_weibull(observations, fixed_shape=1e300)
        assert isinstance(result, WeibullFitFailure)
        self.assertIs(result.code, WeibullFitFailureCode.OPTIMIZER_EXHAUSTED)

    def test_lognormal_exhaustion_survives_beyond_the_degeneracy_rule(self) -> None:
        # Two distinct raw times whose logarithms round to the same double are
        # NOT caught by the identical-value rule, but the uncensored closed
        # form then has sigma == 0 exactly. That remains an OPTIMIZER_EXHAUSTED
        # statistical failure -- not a raise, and not DEGENERATE_SAMPLE.
        from veridist.families.lognormal import (
            LognormalFitFailure,
            LognormalFitFailureCode,
            fit_lognormal,
        )

        low = math.nextafter(1e300, 0.0)
        self.assertEqual(math.log(low), math.log(1e300))
        result = fit_lognormal((ExactLifetime(low), ExactLifetime(1e300)))
        assert isinstance(result, LognormalFitFailure)
        self.assertIs(result.code, LognormalFitFailureCode.OPTIMIZER_EXHAUSTED)

    def test_degenerate_lognormal_sample_is_declared_like_its_siblings(self) -> None:
        # Previously an identical-value lognormal sample fell through to the
        # uncensored closed form, whose `sigma <= 0` guard raised ValueError
        # inside the fit's `try` and was reported as OPTIMIZER_EXHAUSTED; a
        # censored identical sample instead drifted to BOUNDARY_SOLUTION. Both
        # are now DEGENERATE_SAMPLE up front, like weibull/gamma/normal/gumbel.
        from veridist.families.lognormal import LognormalFitFailureCode, fit_lognormal

        single = fit_lognormal((ExactLifetime(1.0),))
        self.assertEqual(single.code, LognormalFitFailureCode.DEGENERATE_SAMPLE)
        self.assertFalse(single.converged)
        self.assertEqual(single.restart_failures, 0)

        repeated = fit_lognormal((ExactLifetime(1.0), ExactLifetime(1.0)))
        self.assertEqual(repeated.code, LognormalFitFailureCode.DEGENERATE_SAMPLE)

        # A tied censored time at the common exact time does not add
        # information either; still degenerate.
        with_tied_censoring = fit_lognormal(
            (ExactLifetime(2.0), ExactLifetime(2.0), RightCensoredLifetime(2.0))
        )
        self.assertEqual(with_tied_censoring.code, LognormalFitFailureCode.DEGENERATE_SAMPLE)

        # A censored time strictly beyond the tied exact times is not covered by
        # the degeneracy rule.
        not_degenerate = fit_lognormal(
            (ExactLifetime(2.0), ExactLifetime(2.0), RightCensoredLifetime(2.1))
        )
        self.assertNotEqual(
            getattr(not_degenerate, "code", None), LognormalFitFailureCode.DEGENERATE_SAMPLE
        )

    def test_estimate_value_objects_reject_non_finite_parameters(self) -> None:
        from veridist.families.lognormal import LognormalFitSuccess
        from veridist.families.weibull import WeibullFitSuccess

        with self.assertRaises(ValueError):
            WeibullFitSuccess(0.0, 1.0, 0.0, 1, 1, 0)
        with self.assertRaises(ValueError):
            WeibullFitSuccess(1.0, float("inf"), 0.0, 1, 1, 0)
        with self.assertRaises(ValueError):
            LognormalFitSuccess(0.0, 0.0, 0.0, 1, 1, 0)
        with self.assertRaises(ValueError):
            LognormalFitSuccess(0.0, 1.0, float("nan"), 1, 1, 0)

    def test_weibull_reports_degenerate_sample_instead_of_a_boundary_success(self) -> None:
        # Previously `fit_weibull` returned `WeibullFitSuccess(shape=403.43,
        # converged=True)` for these two samples: 403.43 == e**6, the hard-
        # coded search bound. No finite-shape MLE exists when every exact
        # time is tied (and no censored time exceeds it), so this is now
        # declared non-estimable up front, before any search is attempted.
        from veridist.families.weibull import WeibullFitFailureCode, fit_weibull

        single = fit_weibull((ExactLifetime(5.0),))
        self.assertEqual(single.code, WeibullFitFailureCode.DEGENERATE_SAMPLE)
        self.assertFalse(single.converged)
        self.assertEqual(single.restart_failures, 0)

        repeated = fit_weibull((ExactLifetime(5.0),) * 5)
        self.assertEqual(repeated.code, WeibullFitFailureCode.DEGENERATE_SAMPLE)

        # A tied censored time at the common exact time does not add
        # information either; still degenerate.
        with_tied_censoring = fit_weibull(
            (ExactLifetime(5.0), ExactLifetime(5.0), RightCensoredLifetime(5.0))
        )
        self.assertEqual(with_tied_censoring.code, WeibullFitFailureCode.DEGENERATE_SAMPLE)

        # A censored time strictly beyond the tied exact times means the MLE
        # is no longer degenerate by this rule, and a shape is found.
        not_degenerate = fit_weibull(
            (ExactLifetime(5.0), ExactLifetime(5.0), RightCensoredLifetime(5.1))
        )
        self.assertNotEqual(
            getattr(not_degenerate, "code", None), WeibullFitFailureCode.DEGENERATE_SAMPLE
        )

    def test_weibull_reports_boundary_solution_when_the_expanded_bracket_still_fails(
        self,
    ) -> None:
        # A sample with near-zero (but not exactly zero) spread has a finite
        # MLE shape that can lie far beyond the original [-6, 6] log-shape
        # search bracket. Bracket expansion up to the hard limit [-20, 20]
        # finds genuine interior optima for moderate spreads (see the
        # scale-invariance reference test); only once the hard limit itself
        # is reached without an interior optimum is this reported as a
        # failure rather than a false "converged" success.
        from veridist.families.weibull import WeibullFitFailureCode, fit_weibull

        tiny_spread = tuple(
            ExactLifetime(5.0 + offset)
            for offset in (
                1e-12, -1e-12, 2e-12, -2e-12, 0.5e-12, -0.5e-12,
                1.5e-12, -1.5e-12, 3e-13, -3e-13, 7e-13, -7e-13,
            )
        )
        result = fit_weibull(tiny_spread)
        self.assertEqual(result.code, WeibullFitFailureCode.BOUNDARY_SOLUTION)
        self.assertFalse(result.converged)

    def test_lognormal_reports_boundary_solution_when_the_expanded_bracket_still_fails(
        self,
    ) -> None:
        # A single exact observation tied down by a handful of right-censored
        # observations far out on the tail pulls the profile mu estimate
        # beyond even the 64x-widened hard limit around the single exact
        # time: no interior optimum exists within the declared search range.
        from veridist.families.lognormal import LognormalFitFailureCode, fit_lognormal

        observations = (ExactLifetime(1.0),) + (RightCensoredLifetime(math.exp(50.0)),) * 10
        result = fit_lognormal(observations)
        self.assertEqual(result.code, LognormalFitFailureCode.BOUNDARY_SOLUTION)
        self.assertFalse(result.converged)
        self.assertEqual(result.restart_failures, 0)

    def test_lognormal_boundary_solution_can_come_from_sigma_alone(self) -> None:
        # Near-tied exact times (spread far below 1, so mu's search half-width
        # clamps to its 8x/64x floor and stays wide relative to the data) let
        # mu settle near the common center, while a single right-censored
        # observation placed far below that center still cannot stop sigma
        # from shrinking toward the degenerate point-mass limit: mu converges
        # but log-sigma is pinned at the -20 hard limit.
        from veridist.families.lognormal import LognormalFitFailureCode, fit_lognormal

        rng = np.random.default_rng(0)
        near_tied = 5.0 + rng.normal(0.0, 1e-12, 20)
        observations = tuple(ExactLifetime(float(value)) for value in near_tied) + (
            RightCensoredLifetime(0.001),
        )
        result = fit_lognormal(observations)
        self.assertEqual(result.code, LognormalFitFailureCode.BOUNDARY_SOLUTION)
        self.assertFalse(result.converged)

    def test_right_tail_underflow_no_longer_aborts_the_optimizer(self) -> None:
        # Previously `_log_sf` raised ValueError whenever `erfc` underflowed to
        # exactly 0.0, which aborted the whole fit with OPTIMIZER_EXHAUSTED even
        # when the true optimum was fine elsewhere. It now falls back to
        # `_log_normal_sf`'s stable asymptotic tail and never raises for a
        # finite z (see test_log_normal_sf_reference.py for the dedicated
        # accuracy check). Reference value for z = (log(1e300) - 0.0) / 1e-6
        # computed with mpmath.log(mpmath.ncdf(-z)) at mp.dps = 60:
        # -238585414971527931.747538998559834503340290434572838408427696
        from veridist.families.lognormal import _log_sf

        result = _log_sf(1e300, 0.0, 1e-6)
        self.assertTrue(math.isfinite(result))
        expected = -238585414971527931.74753899855983450334029043457
        self.assertAlmostEqual(result, expected, delta=abs(expected) * 1e-9)


if __name__ == "__main__":
    unittest.main()
