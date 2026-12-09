"""Public fit contracts for right-censored exponential data at scale (WP-1).

The first censored vertical: a source with a ``status`` column (0 =
independent right censoring, 1 = exact event) folds the exact
``ExponentialCensoredState`` and ``fit`` returns the in-memory censored
exponential fit — the same failure codes, uncertainty and estimate — with the
bit-identical reproducibility of the exact one-pass path.
"""

from __future__ import annotations

import unittest
from fractions import Fraction

import numpy as np

from tests.unit.scale_oracle import MAX_FLOAT
from veridist.families.exponential import (
    ExponentialFitFailureCode,
    ExponentialFitSuccess,
)
from veridist.scale import NumpySource, fit
from veridist.scale._errors import ScaleSourceError, ScaleSourceErrorCode


class NumpySourceStatusTests(unittest.TestCase):
    """The ``status`` argument: validated at construction, values at fold time."""

    def test_non_array_and_masked_statuses_are_type_errors(self) -> None:
        values = np.array([1.0, 2.0])
        with self.assertRaises(TypeError):
            NumpySource(values, status=[1, 0])  # type: ignore[arg-type]
        masked = np.ma.masked_array(np.array([1, 0]))
        with self.assertRaises(TypeError):
            NumpySource(values, status=masked)

    def test_multi_dimensional_status_is_a_value_error(self) -> None:
        with self.assertRaises(ValueError):
            NumpySource(np.array([1.0, 2.0]), status=np.array([[1, 0]]))

    def test_unsupported_status_dtypes_are_refused(self) -> None:
        values = np.array([1.0, 2.0])
        for dtype in (np.bool_, np.float16, np.complex128):
            with self.subTest(dtype=dtype):
                with self.assertRaises(ScaleSourceError) as caught:
                    NumpySource(values, status=np.array([1, 0], dtype=dtype))
                self.assertIs(
                    caught.exception.code, ScaleSourceErrorCode.UNSUPPORTED_DTYPE
                )

    def test_length_mismatch_is_a_value_error(self) -> None:
        with self.assertRaises(ValueError):
            NumpySource(np.array([1.0, 2.0]), status=np.array([1]))

    def test_supported_statuses_set_has_status(self) -> None:
        values = np.array([1.0, 2.0])
        for dtype in (np.int64, np.int32, np.float64, np.float32):
            with self.subTest(dtype=dtype):
                source = NumpySource(values, status=np.array([1, 0], dtype=dtype))
                self.assertTrue(source.has_status)
        self.assertFalse(NumpySource(values).has_status)
        self.assertFalse(NumpySource(values, status=None).has_status)

    def test_masked_values_are_still_refused(self) -> None:
        with self.assertRaises(TypeError):
            NumpySource(np.ma.masked_array(np.array([1.0])), status=np.array([1]))


class CensoredSourceShapeTests(unittest.TestCase):
    """Batches are ``(times, status)`` pairs; fingerprints cover the status."""

    def test_censored_batches_are_pairs_of_float64_arrays(self) -> None:
        times = np.array([1.0, 2.0, 3.0, 4.0])
        status = np.array([1, 0, 1, 0], dtype=np.int64)
        source = NumpySource(times, status=status)
        batches = list(source.batches(source.partitions()[0]))
        self.assertEqual(len(batches), 1)
        batch_times, batch_status = batches[0]
        self.assertEqual(batch_times.dtype, np.float64)
        self.assertEqual(batch_status.dtype, np.float64)
        np.testing.assert_array_equal(batch_times, times)
        np.testing.assert_array_equal(batch_status, status.astype(np.float64))

    def test_exact_batches_stay_plain_arrays(self) -> None:
        source = NumpySource(np.array([1.0, 2.0]))
        batch = next(iter(source.batches(source.partitions()[0])))
        self.assertIsInstance(batch, np.ndarray)

    def test_censored_fingerprint_differs_from_the_exact_one(self) -> None:
        times = np.array([1.0, 2.0, 3.0])
        exact = NumpySource(times).partitions()[0]
        censored = NumpySource(times, status=np.array([1, 0, 1])).partitions()[0]
        self.assertNotEqual(exact.fingerprint, censored.fingerprint)
        self.assertEqual(censored.rows, 3)
        self.assertTrue(censored.resumable)

    def test_status_and_value_changes_move_the_partition_fingerprint(self) -> None:
        times = np.array([1.0, 2.0, 3.0, 4.0])
        base = NumpySource(times, status=np.array([1, 0, 1, 0]), partition_rows=2)
        base_fingerprints = [p.fingerprint for p in base.partitions()]
        changed_status = NumpySource(
            times, status=np.array([1, 1, 1, 0]), partition_rows=2
        )
        changed_values = NumpySource(
            times + 0.5, status=np.array([1, 0, 1, 0]), partition_rows=2
        )
        self.assertNotEqual(
            base_fingerprints, [p.fingerprint for p in changed_status.partitions()]
        )
        self.assertNotEqual(
            base_fingerprints, [p.fingerprint for p in changed_values.partitions()]
        )
        self.assertEqual(
            [p.rows for p in base.partitions()], [2, 2]
        )


class CensoredDispatchTests(unittest.TestCase):
    """A censored source is refused by every family without a censored fit."""

    def test_other_families_refuse_a_censored_source(self) -> None:
        times = np.array([1.0, 2.0, 3.0])
        status = np.array([1, 0, 1])
        for family in ("normal", "gamma", "lognormal", "weibull_min", "gumbel_right"):
            with self.subTest(family=family):
                with self.assertRaises(ScaleSourceError) as caught:
                    fit(NumpySource(times, status=status), family)
                self.assertIs(
                    caught.exception.code,
                    ScaleSourceErrorCode.CENSORED_FIT_UNAVAILABLE,
                )


class CensoredFitFailureTests(unittest.TestCase):
    """The in-memory failure codes surface through the scale fit."""

    def _fit(self, times: np.ndarray, status: np.ndarray) -> object:
        result = fit(NumpySource(times, status=status), "exponential")
        return result.fit

    def test_empty_source_is_an_empty_sample(self) -> None:
        failure = self._fit(np.array([]), np.array([], dtype=np.int64))
        self.assertIs(failure.code, ExponentialFitFailureCode.EMPTY_SAMPLE)  # type: ignore[attr-defined]
        self.assertEqual(failure.observation_count, 0)  # type: ignore[attr-defined]

    def test_all_censored_observations_have_no_events(self) -> None:
        failure = self._fit(np.array([1.0, 2.0]), np.array([0, 0]))
        self.assertIs(failure.code, ExponentialFitFailureCode.NO_OBSERVED_EVENTS)  # type: ignore[attr-defined]
        self.assertEqual(failure.observation_count, 2)  # type: ignore[attr-defined]
        self.assertEqual(failure.event_count, 0)  # type: ignore[attr-defined]
        self.assertEqual(failure.total_time, 3.0)  # type: ignore[attr-defined]

    def test_an_event_at_zero_time_is_unbounded(self) -> None:
        failure = self._fit(np.array([0.0]), np.array([1]))
        self.assertIs(failure.code, ExponentialFitFailureCode.UNBOUNDED_LIKELIHOOD)  # type: ignore[attr-defined]
        self.assertEqual(failure.observation_count, 1)  # type: ignore[attr-defined]
        self.assertEqual(failure.event_count, 1)  # type: ignore[attr-defined]
        self.assertEqual(failure.total_time, 0.0)  # type: ignore[attr-defined]

    def test_a_total_beyond_the_float_range_overflows(self) -> None:
        failure = self._fit(
            np.array([MAX_FLOAT, MAX_FLOAT]), np.array([1, 1])
        )
        self.assertIs(failure.code, ExponentialFitFailureCode.NUMERICAL_OVERFLOW)  # type: ignore[attr-defined]
        self.assertEqual(failure.observation_count, 2)  # type: ignore[attr-defined]
        self.assertEqual(failure.event_count, 2)  # type: ignore[attr-defined]
        self.assertIsNone(failure.total_time)  # type: ignore[attr-defined]


class CensoredExponentialFitTests(unittest.TestCase):
    """``fit()`` over a status column: 1 = exact event, 0 = right censoring."""

    def test_fit_returns_the_closed_form_rate_for_right_censored_data(self) -> None:
        # Three events at 1, 3 and 5; right censoring at 2, 4 and 6:
        # r = 3, tau = 21, rate = r / tau = 1 / 7.
        times = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        status = np.array([1, 0, 1, 0, 1, 0])
        result = fit(NumpySource(times, status=status), "exponential")
        self.assertIsInstance(result.fit, ExponentialFitSuccess)
        self.assertEqual(result.fit.rate, float(Fraction(3, 21)))
        self.assertEqual(result.scale.row_count, 6)

    def test_the_rate_is_bit_identical_across_batch_sizes(self) -> None:
        rng = np.random.default_rng(7)
        times = rng.exponential(3.0, size=200)
        status = np.ones(200, dtype=np.int64)
        status[::3] = 0  # every third observation right-censored
        base = fit(NumpySource(times, status=status), "exponential")
        for rows in (1, 7, 64, 199):
            with self.subTest(max_rows=rows):
                other = fit(NumpySource(times, status=status), "exponential", max_rows=rows)
                self.assertEqual(other.fit, base.fit)
                self.assertEqual(other.fit.rate, base.fit.rate)

    def test_partition_layout_does_not_change_the_result(self) -> None:
        rng = np.random.default_rng(11)
        times = rng.exponential(2.0, size=120)
        status = np.ones(120, dtype=np.int64)
        status[::4] = 0
        base = fit(NumpySource(times, status=status), "exponential")
        for rows in (1, 17, 119):
            with self.subTest(partition_rows=rows):
                other = fit(
                    NumpySource(times, status=status, partition_rows=rows),
                    "exponential",
                )
                self.assertEqual(other.fit, base.fit)
                self.assertEqual(
                    other.scale.state.digest_sha256, base.scale.state.digest_sha256
                )


if __name__ == "__main__":
    unittest.main()