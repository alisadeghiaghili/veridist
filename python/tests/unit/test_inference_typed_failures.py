"""The typed failure of a refit Monte Carlo run in which every refit failed."""

from __future__ import annotations

import unittest
from typing import Any
from unittest.mock import patch

import numpy as np

from veridist import fit, inference
from veridist.domain.values import ExactValue
from veridist.engine.errors import VeridistError
from veridist.inference import (
    GofStatistic,
    MonteCarloRefitFailure,
    refit_monte_carlo_gof,
)


def sample_values(seed: int, size: int = 10) -> list[float]:
    rng = np.random.default_rng(seed)
    return [float(value) for value in rng.normal(2.0, 1.0, size)]


def observed_fit(values: list[float]) -> Any:
    return fit("normal", [ExactValue(value) for value in values])


def all_fail_fitter(real: Any) -> Any:
    """A fitter that accepts the observed sample and fails every refit after it."""

    calls = {"count": 0}

    def fitter(name: Any, values: Any, /, **options: Any) -> Any:
        calls["count"] += 1
        if calls["count"] == 1:  # the observed sample
            return real
        raise ArithmeticError("synthetic refit failure")

    return fitter


class MonteCarloRefitFailureTests(unittest.TestCase):
    """_summarize raises the typed failure when no refit succeeded."""

    def test_every_replicate_failing_raises_the_typed_failure(self) -> None:
        values = sample_values(8)
        fitter = all_fail_fitter(observed_fit(values))
        with patch.object(inference, "_fit_family", side_effect=fitter):
            with self.assertRaises(MonteCarloRefitFailure) as caught:
                refit_monte_carlo_gof(
                    observations=values,
                    family="normal",
                    statistics=frozenset({GofStatistic.KS}),
                    replicates=6,
                    rng=np.random.default_rng(5),
                )
        error = caught.exception
        self.assertEqual(error.code, "MONTE_CARLO_REFITS_FAILED")
        self.assertEqual(error.replicates, 6)
        self.assertIn("all Monte Carlo refits failed", str(error))
        self.assertIn("6", str(error))

    def test_the_failure_is_a_veridist_error_and_still_a_runtime_error(self) -> None:
        # The pre-existing contract catches this outcome as a RuntimeError.
        error = MonteCarloRefitFailure(4)
        self.assertIsInstance(error, VeridistError)
        self.assertIsInstance(error, RuntimeError)
        self.assertEqual(error.code, "MONTE_CARLO_REFITS_FAILED")
        self.assertEqual(error.replicates, 4)
        self.assertIn("all Monte Carlo refits failed", str(error))

    def test_the_failure_is_exported(self) -> None:
        self.assertIn("MonteCarloRefitFailure", inference.__all__)
        self.assertIs(inference.MonteCarloRefitFailure, MonteCarloRefitFailure)


if __name__ == "__main__":
    unittest.main()
