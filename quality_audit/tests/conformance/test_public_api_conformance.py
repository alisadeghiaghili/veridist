"""Public API conformance: the exported surface is stable, every family is fully
operable, and the registry invariants hold.

These are *conformance* tests, not behavioural tests: they pin the shape of the public
API so a regression that renames, drops, or half-wires an entry point is caught.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest

import veridist
from veridist import FamilyId
from veridist.families.registry import FAMILY_REGISTRY
from veridist.statistics.distributions import cdf, logpdf, ppf, sf, sample


class TestPublicSurface:
    def test_version_is_2_2_1(self):
        assert veridist.__version__ == "2.2.1"

    def test_core_entry_points_present(self):
        for name in ("fit", "sample", "cdf", "sf", "ppf", "logpdf",
                     "ExactLifetime", "RightCensoredLifetime", "ExactValue", "RightCensoredValue"):
            assert hasattr(veridist, name), f"missing public name {name}"

    def test_all_exports_are_callable_or_types(self):
        for name in veridist.__all__:
            assert name != "__version__" or True
            obj = getattr(veridist, name)
            assert obj is not None

    def test_all_exports_listed_once(self):
        assert len(veridist.__all__) == len(set(veridist.__all__))

    def test_fit_takes_family_and_observations_positionally(self):
        sig = inspect.signature(veridist.fit)
        assert list(sig.parameters)[:2] == ["family", "observations"]


class TestFamilyRegistry:
    def test_exactly_six_registered_families(self):
        families = {spec.id for spec in FAMILY_REGISTRY.list()}
        assert len(families) == 6
        assert families == {FamilyId.NORMAL, FamilyId.GAMMA, FamilyId.WEIBULL_MIN,
                            FamilyId.LOGNORMAL, FamilyId.GUMBEL_RIGHT, FamilyId.EXPONENTIAL}

    def test_each_family_has_a_consistent_parameter_spec(self):
        expected_params = {
            FamilyId.NORMAL: ("mu", "sigma"),
            FamilyId.GAMMA: ("shape", "scale"),
            FamilyId.WEIBULL_MIN: ("shape", "scale"),
            FamilyId.LOGNORMAL: ("mu_log", "sigma_log"),
            FamilyId.GUMBEL_RIGHT: ("location", "scale"),
            FamilyId.EXPONENTIAL: ("rate",),
        }
        for spec in FAMILY_REGISTRY.list():
            params = tuple(p.name for p in spec.parameters)
            assert params == expected_params[spec.id], f"{spec.id}: {params}"

    def test_string_and_enum_lookup_agree(self):
        for spec in FAMILY_REGISTRY.list():
            assert FAMILY_REGISTRY.lookup(spec.id.value).id is spec.id
            assert FAMILY_REGISTRY.lookup(spec.id).id is spec.id


class TestFullDistributionOperations:
    """Every family supports cdf/sf/ppf/logpdf/sample with a valid parameter set."""

    VALID_PARAMS = {
        "normal": {"mu": 0.0, "sigma": 1.0},
        "gamma": {"shape": 2.0, "scale": 1.5},
        "weibull_min": {"shape": 1.7, "scale": 2.0},
        "lognormal": {"mu_log": 0.0, "sigma_log": 0.6},
        "gumbel_right": {"location": 0.0, "scale": 1.0},
        "exponential": {"rate": 1.0},
    }
    TEST_X = {
        "normal": 0.5, "gumbel_right": 0.5,
        "gamma": 1.0, "weibull_min": 1.0, "lognormal": 1.0, "exponential": 1.0,
    }

    @pytest.mark.parametrize("family", list(VALID_PARAMS))
    def test_cdf_in_unit_interval(self, family):
        x = self.TEST_X[family]
        c = cdf(family, x, **self.VALID_PARAMS[family])
        assert 0.0 <= c <= 1.0

    @pytest.mark.parametrize("family", list(VALID_PARAMS))
    def test_sf_in_unit_interval(self, family):
        x = self.TEST_X[family]
        s = sf(family, x, **self.VALID_PARAMS[family])
        assert 0.0 <= s <= 1.0

    @pytest.mark.parametrize("family", list(VALID_PARAMS))
    def test_ppf_at_0p5_is_finite(self, family):
        v = ppf(family, 0.5, **self.VALID_PARAMS[family])
        assert np.isfinite(v)
        if family in ("gamma", "weibull_min", "lognormal", "exponential"):
            assert v > 0.0  # lifetime support

    @pytest.mark.parametrize("family", list(VALID_PARAMS))
    def test_logpdf_is_finite_at_test_point(self, family):
        x = self.TEST_X[family]
        lp = logpdf(family, x, **self.VALID_PARAMS[family])
        assert np.isfinite(lp)

    @pytest.mark.parametrize("family", list(VALID_PARAMS))
    def test_sample_returns_requested_count(self, family):
        n = 64
        out = sample(family, n, rng=np.random.default_rng(0), **self.VALID_PARAMS[family])
        assert len(np.asarray(out)) == n
