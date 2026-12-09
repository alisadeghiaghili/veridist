"""Public fit contracts for right-censored exponential data at scale (WP-1).

The scale engine fits exact observations only today. These tests specify the
first censored vertical: right-censored exponential fits whose estimate is the
closed form ``rate = r / tau`` of the accumulated event count ``r`` and total
time on test ``tau``, bit-identical across the execution choices like the
exact one-pass path.
"""

from __future__ import annotations

import unittest
from fractions import Fraction

import numpy as np

from veridist.families.exponential import ExponentialFitSuccess
from veridist.scale import NumpySource, fit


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


if __name__ == "__main__":
    unittest.main()