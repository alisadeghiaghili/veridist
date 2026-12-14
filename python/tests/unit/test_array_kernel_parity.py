"""The ADR-0025 array kernels reproduce the scalar reference within their class.

Issue #132 moved the ``cdf``/``sf``/``ppf`` array kernels of the normal,
lognormal and gamma families to numpy-native evaluation (ADR-0025).  The scalar
paths are untouched and remain the reference.  The equivalence class of each
array result is pinned here on deterministic wide grids:

* normal ``cdf``/``sf`` stay **bit for bit** identical — ``erfc`` has no numpy
  ufunc and stays mapped to ``math.erfc``, and the surrounding arithmetic is
  exactly rounded IEEE 754;
* every other moved result is within the native-family budget of 4 ulp of the
  element-wise scalar reference (numpy's ``exp``/``log``/``log1p`` may differ
  from the C library's in the last bit between platforms).

The grids cover both sides of every branch the kernels take: the gamma series
and continued-fraction regimes, the large-shape (``>= 512``) scalar-fallback
regime, the quantile zero result, both bisection complement branches, the
Acklam branch boundaries, the support saturation, empty and broadcast shapes.
"""

from __future__ import annotations

import unittest
from collections.abc import Mapping
from typing import Any
from unittest import mock

import numpy as np

from veridist.families.registry import FamilyId, Operation
from veridist.statistics import _vectorized as vec
from veridist.statistics import distributions
from veridist.statistics.distributions import cdf, ppf, sf

#: The native-family ulp budget, identical to the property test's.
ULP_BUDGET = 4.0

#: Shapes whose regularized-gamma evaluation exercises both regimes of the
#: scalar reference (series below ``shape + 1``, continued fraction above) and
#: the large-shape fallback (``>= _STABLE_PREFACTOR_SHAPE``).
_GAMMA_SHAPES = (0.05, 0.3, 1.0, 2.5, 8.0, 50.0, 600.0)
_GAMMA_SCALES = (1e-6, 1.0, 2.5, 1e6)
_GAMMA_POINTS = (0.0, -1.0, 1e-12, 1e-3, 0.5, 1.0, 3.0, 25.0, 500.0, 5e3, 1e8)

#: Probabilities spanning the Acklam branch boundaries (0.02425 and 1 - 0.02425),
#: the two bisection complement branches, and both representable tails.
_PROBABILITIES = (
    1e-300,
    1e-6,
    0.024249999,
    0.02425,
    0.024250001,
    0.25,
    0.5,
    0.75,
    1.0 - 1e-6,
    np.nextafter(1.0, 0.0),
)


def _scalar_reference(
    operation: str,
    family: FamilyId,
    point: Any,
    parameters: Mapping[str, Any],
) -> np.ndarray:
    """Evaluate element by element through the public scalar path (Python floats only)."""

    functions = {"cdf": cdf, "sf": sf, "ppf": ppf}
    operands = (np.asarray(point, dtype=np.float64), *(np.asarray(v) for v in parameters.values()))
    arrays = np.broadcast_arrays(*operands)
    names = tuple(parameters)
    out = np.empty(arrays[0].shape, dtype=np.float64)
    for index in np.ndindex(*arrays[0].shape):
        values = {name: float(arrays[1 + i][index]) for i, name in enumerate(names)}
        result = functions[operation](family, float(arrays[0][index]), **values)
        assert type(result) is float
        out[index] = result
    return out


def _ulp_distance(got: np.ndarray, want: np.ndarray) -> np.ndarray:
    """Distance in last-place units of the larger magnitude; equal values give 0."""

    scale = np.spacing(np.maximum(np.abs(got), np.abs(want)))
    with np.errstate(invalid="ignore"):
        distance = np.abs(got - want) / np.where(scale == 0.0, np.spacing(0.0), scale)
    return np.where(got == want, 0.0, distance)


def _assert_within_budget(
    case: unittest.TestCase, got: np.ndarray, want: np.ndarray, *, exact: bool = False
) -> None:
    """Assert the ADR-0025 equivalence class of one array result against its reference."""

    if exact:
        np.testing.assert_array_equal(got, want)
        return
    worst = float(np.max(_ulp_distance(got, want), initial=0.0))
    case.assertLessEqual(worst, ULP_BUDGET, f"worst ulp distance {worst}")


class KernelConstantParityTests(unittest.TestCase):
    def test_the_vectorized_constants_are_the_scalar_kernels_constants(self) -> None:
        # The vectorized kernels mirror the scalar algorithms; a duplicated
        # constant that drifts would silently change results, so the two copies
        # are pinned equal here.
        pairs = (
            (vec._SQRT_TWO, distributions._SQRT_TWO),
            (vec._SQRT_TWO_PI, distributions._SQRT_TWO_PI),
            (vec._GAMMA_FPMIN, distributions._GAMMA_FPMIN),
            (vec._GAMMA_EPS, distributions._GAMMA_EPS),
            (vec._GAMMA_MAXIT, distributions._GAMMA_MAXIT),
            (vec._STABLE_PREFACTOR_SHAPE, distributions._STABLE_PREFACTOR_SHAPE),
            (vec._TINY_POSITIVE, distributions._TINY_POSITIVE),
        )
        for got, want in pairs:
            with self.subTest(got=got):
                self.assertEqual(got, want)
        for name in ("_ACKLAM_A", "_ACKLAM_B", "_ACKLAM_C", "_ACKLAM_D"):
            with self.subTest(name=name):
                self.assertEqual(getattr(vec, name), getattr(distributions, name))


class GammaCdfSfParityTests(unittest.TestCase):
    def test_gamma_cdf_and_sf_match_the_scalar_reference_on_a_wide_grid(self) -> None:
        shapes = np.array(_GAMMA_SHAPES)
        scales = np.array(_GAMMA_SCALES)
        points = np.array(_GAMMA_POINTS)
        for shape, scale in ((s, sc) for s in shapes for sc in scales):
            with self.subTest(shape=float(shape), scale=float(scale)):
                point = points
                got_cdf = cdf("gamma", point, shape=float(shape), scale=float(scale))
                got_sf = sf("gamma", point, shape=float(shape), scale=float(scale))
                want_cdf = _scalar_reference(
                    "cdf", FamilyId.GAMMA, point, {"shape": float(shape), "scale": float(scale)}
                )
                want_sf = _scalar_reference(
                    "sf", FamilyId.GAMMA, point, {"shape": float(shape), "scale": float(scale)}
                )
                self.assertEqual(got_cdf.dtype, np.float64)
                _assert_within_budget(self, got_cdf, want_cdf)
                _assert_within_budget(self, got_sf, want_sf)
                # The saturation outside the support is exact for both paths.
                off = point <= 0.0
                self.assertTrue(np.all(got_cdf[off] == 0.0))
                self.assertTrue(np.all(got_sf[off] == 1.0))

    def test_gamma_cdf_and_sf_accept_array_parameters_by_broadcast(self) -> None:
        point = np.array([[0.5], [2.0], [8.0]])
        parameters = {"shape": np.array([0.5, 2.0, 20.0]), "scale": np.array([1.0, 0.5, 3.0])}
        got = cdf("gamma", point, **parameters)
        want = _scalar_reference("cdf", FamilyId.GAMMA, point, parameters)
        self.assertEqual(got.shape, (3, 3))
        _assert_within_budget(self, got, want)

    def test_an_empty_gamma_array_stays_empty(self) -> None:
        empty = np.array([])
        for operation, function in (("cdf", cdf), ("sf", sf), ("ppf", ppf)):
            with self.subTest(operation=operation):
                result = function("gamma", empty, shape=2.0, scale=1.0)
                self.assertEqual((result.dtype, result.shape), (np.float64, (0,)))


class GammaPpfParityTests(unittest.TestCase):
    def test_gamma_ppf_matches_the_scalar_reference_on_a_wide_grid(self) -> None:
        for shape, scale in ((0.5, 1.0), (2.0, 1.0), (20.0, 1.0), (2.0, 1e-3), (2.0, 1e6)):
            for probability in _PROBABILITIES:
                with self.subTest(shape=shape, scale=scale, q=probability):
                    point = np.array([probability])
                    got = ppf("gamma", point, shape=shape, scale=scale)
                    want = _scalar_reference(
                        "ppf", FamilyId.GAMMA, point, {"shape": shape, "scale": scale}
                    )
                    _assert_within_budget(self, got, want)

    def test_the_zero_quantile_result_agrees_with_the_scalar_kernel(self) -> None:
        # A tiny shape makes the CDF at the smallest subnormal already reach the
        # probability, and the scalar kernel answers 0.0; the array kernel must.
        point = np.array([1e-300, 0.5, 1.0 - 1e-9])
        got = ppf("gamma", point, shape=0.5, scale=1.0)
        want = _scalar_reference("ppf", FamilyId.GAMMA, point, {"shape": 0.5, "scale": 1.0})
        _assert_within_budget(self, got, want)
        self.assertEqual(got[0], 0.0)


class NormalCdfSfParityTests(unittest.TestCase):
    def test_normal_cdf_and_sf_stay_bit_identical_to_the_scalar_reference(self) -> None:
        # erfc is mapped to math.erfc and the surrounding arithmetic is exactly
        # rounded, so these results keep the wrapped kernel's bit-for-bit guarantee.
        for mu, sigma in ((-3.0, 0.05), (0.0, 1.0), (2.5, 7.0)):
            with self.subTest(mu=mu, sigma=sigma):
                z = np.array([-40.0, -8.0, -1.0, 0.0, 0.5, 1.0, 8.0, 40.0])
                point = mu + sigma * z
                got_cdf = cdf("normal", point, mu=mu, sigma=sigma)
                got_sf = sf("normal", point, mu=mu, sigma=sigma)
                want_cdf = _scalar_reference(
                    "cdf", FamilyId.NORMAL, point, {"mu": mu, "sigma": sigma}
                )
                want_sf = _scalar_reference(
                    "sf", FamilyId.NORMAL, point, {"mu": mu, "sigma": sigma}
                )
                _assert_within_budget(self, got_cdf, want_cdf, exact=True)
                _assert_within_budget(self, got_sf, want_sf, exact=True)


class NormalPpfParityTests(unittest.TestCase):
    def test_normal_ppf_matches_the_scalar_reference_across_the_acklam_branches(self) -> None:
        for mu, sigma in ((-2.0, 0.5), (0.0, 1.0), (3.0, 7.0)):
            for probability in _PROBABILITIES:
                with self.subTest(mu=mu, sigma=sigma, q=probability):
                    point = np.array([probability])
                    got = ppf("normal", point, mu=mu, sigma=sigma)
                    want = _scalar_reference(
                        "ppf", FamilyId.NORMAL, point, {"mu": mu, "sigma": sigma}
                    )
                    _assert_within_budget(self, got, want)


class LognormalParityTests(unittest.TestCase):
    def test_lognormal_cdf_and_sf_match_the_scalar_reference(self) -> None:
        for mu_log, sigma_log in ((-1.0, 0.3), (0.0, 1.0), (2.0, 2.5)):
            with self.subTest(mu_log=mu_log, sigma_log=sigma_log):
                point = np.array([0.0, -1.0, 1e-8, 1e-3, 0.5, 1.0, 2.0, 10.0, 1e3, 1e6])
                parameters = {"mu_log": mu_log, "sigma_log": sigma_log}
                got_cdf = cdf("lognormal", point, **parameters)
                got_sf = sf("lognormal", point, **parameters)
                want_cdf = _scalar_reference("cdf", FamilyId.LOGNORMAL, point, parameters)
                want_sf = _scalar_reference("sf", FamilyId.LOGNORMAL, point, parameters)
                _assert_within_budget(self, got_cdf, want_cdf)
                _assert_within_budget(self, got_sf, want_sf)
                off = point <= 0.0
                self.assertTrue(np.all(got_cdf[off] == 0.0))
                self.assertTrue(np.all(got_sf[off] == 1.0))

    def test_lognormal_ppf_matches_the_scalar_reference(self) -> None:
        for mu_log, sigma_log in ((-1.0, 0.3), (0.0, 1.0), (2.0, 2.5)):
            for probability in _PROBABILITIES:
                with self.subTest(mu_log=mu_log, sigma_log=sigma_log, q=probability):
                    point = np.array([probability])
                    got = ppf("lognormal", point, mu_log=mu_log, sigma_log=sigma_log)
                    want = _scalar_reference(
                        "ppf", FamilyId.LOGNORMAL, point, {"mu_log": mu_log, "sigma_log": sigma_log}
                    )
                    _assert_within_budget(self, got, want)


class NativeTableShapeTests(unittest.TestCase):
    def test_every_moved_operation_returns_float64_of_the_broadcast_shape(self) -> None:
        point = np.array([[0.25, 0.5, 0.75], [0.1, 0.5, 0.9]])
        parameters = {"shape": np.array([[0.5], [2.0]]), "scale": 1.5}
        for operation, function in ((Operation.CDF, cdf), (Operation.SF, sf)):
            with self.subTest(operation=operation.value):
                result = function("gamma", point, **parameters)
                self.assertEqual((result.dtype, result.shape), (np.float64, (2, 3)))
        with self.subTest(operation=Operation.PPF.value):
            result = ppf("gamma", point, **parameters)
            self.assertEqual((result.dtype, result.shape), (np.float64, (2, 3)))

    def test_the_moved_families_are_native_for_cdf_sf_ppf_and_not_for_logpdf(self) -> None:
        moved = {FamilyId.NORMAL, FamilyId.LOGNORMAL, FamilyId.GAMMA}
        for table in (vec.NATIVE_CDF, vec.NATIVE_SF, vec.NATIVE_PPF):
            self.assertTrue(moved <= set(table))
        self.assertFalse(moved & set(vec.NATIVE_LOGPDF))


class ConvergenceBudgetTests(unittest.TestCase):
    """The budget-exhaustion raises mirror the scalar kernels' own messages.

    With the production budgets the expansions converge for every valid input,
    so the tests shrink the iteration budget by patch and pin that the array
    kernel raises exactly what the scalar kernel raises on the same input.
    """

    def test_the_series_budget_exhaustion_raises_the_scalar_message(self) -> None:
        # ``value = 2.0 < shape + 1 = 3.5`` takes the series branch and needs
        # more than two iterations to converge.
        point = np.array([2.0])
        parameters = {"shape": 2.5, "scale": 1.0}
        with mock.patch.object(vec, "_GAMMA_MAXIT", 2):
            with self.assertRaises(ArithmeticError) as array_raised:
                cdf("gamma", point, **parameters)
        with mock.patch.object(distributions, "_GAMMA_MAXIT", 2):
            with self.assertRaises(ArithmeticError) as scalar_raised:
                cdf("gamma", 2.0, **parameters)
        self.assertEqual(str(array_raised.exception), str(scalar_raised.exception))
        self.assertEqual(str(array_raised.exception), "gamma series expansion failed to converge")

    def test_the_continued_fraction_budget_exhaustion_raises_the_scalar_message(self) -> None:
        # ``value = 10.0 >= shape + 1 = 1.5`` takes the continued-fraction branch.
        point = np.array([10.0])
        parameters = {"shape": 0.5, "scale": 1.0}
        with mock.patch.object(vec, "_GAMMA_MAXIT", 2):
            with self.assertRaises(ArithmeticError) as array_raised:
                sf("gamma", point, **parameters)
        with mock.patch.object(distributions, "_GAMMA_MAXIT", 2):
            with self.assertRaises(ArithmeticError) as scalar_raised:
                sf("gamma", 10.0, **parameters)
        self.assertEqual(str(array_raised.exception), str(scalar_raised.exception))
        self.assertEqual(
            str(array_raised.exception), "gamma continued fraction failed to converge"
        )

    def test_the_bracket_budget_exhaustion_raises_the_scalar_message(self) -> None:
        point = np.array([0.5])
        with mock.patch.object(vec, "_BRACKET_MAXIT", 0):
            with self.assertRaises(ArithmeticError) as raised:
                ppf("gamma", point, shape=2.0, scale=1.0)
        self.assertEqual(str(raised.exception), "unable to bracket distribution quantile")


if __name__ == "__main__":
    unittest.main()
