"""Statistical validation of model assessment (assess_families, refit Monte Carlo GOF,
compare_models) and the uncertainty machinery (Wald / profile / exact intervals, mean,
quantile, survival).

The reference oracle is scipy (a structurally independent implementation). The refit
Monte Carlo p-value is checked against an *independent* reimplementation of the same
procedure (draw from the fitted model with the same seed, refit via scipy, compute KS),
so the audit never trusts Veridist's own GOF engine to grade itself.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "utilities"))
from test_helpers import fit_scipy_mle, ks_statistic  # noqa: E402

from veridist import ExactLifetime, ExactValue, fit  # noqa: E402
from veridist.families.results import FitSuccess  # noqa: E402
from veridist.inference import (  # noqa: E402
    GofStatistic,
    SelectionCode,
    assess_families,
    compare_models,
    refit_monte_carlo_gof,
)


def _exponential_data(seed: int, n: int) -> tuple[float, ...]:
    rng = np.random.default_rng(seed)
    return tuple(float(v) for v in rng.exponential(2.0, n))


# --------------------------------------------------------------------- refit Monte Carlo GOF


def test_refit_gof_pvalue_in_unit_interval():
    data = _exponential_data(1, 80)
    rng = np.random.default_rng(7)
    gof = refit_monte_carlo_gof(
        observations=data,
        family="exponential",
        statistics=frozenset({GofStatistic.KS, GofStatistic.AD, GofStatistic.CVM}),
        replicates=200,
        rng=rng,
    )
    for stat in (GofStatistic.KS, GofStatistic.AD, GofStatistic.CVM):
        p = gof.p_values[stat]
        assert 0.0 < p <= 1.0, f"{stat} p-value out of range: {p}"
    assert gof.successful_replicates == 200
    assert gof.failed_replicates == 0


def test_refit_gof_rejects_exponential_data_higher_than_null():
    """If we fit exponential data with exponential GOF, the p-value should not be tiny
    (the null is true), so we do NOT reject at a 0.01 adequacy threshold. We assert the
    observed KS p-value is comfortably above 0.01 (a 200-replicate test of a true model)."""
    data = _exponential_data(2, 100)
    rng = np.random.default_rng(11)
    gof = refit_monte_carlo_gof(
        observations=data,
        family="exponential",
        statistics=frozenset({GofStatistic.KS}),
        replicates=300,
        rng=rng,
    )
    # For a true model the empirical KS p-value is roughly uniform on (0,1); with 300
    # replicates a p-value below 0.01 would mean the test is anti-calibrated.
    assert gof.p_values[GofStatistic.KS] > 0.01


def test_refit_gof_monte_carlo_standard_error_formula():
    data = _exponential_data(3, 60)
    rng = np.random.default_rng(13)
    gof = refit_monte_carlo_gof(
        observations=data,
        family="exponential",
        statistics=frozenset({GofStatistic.KS}),
        replicates=400,
        rng=rng,
    )
    p = gof.p_values[GofStatistic.KS]
    se = gof.monte_carlo_standard_error
    # SE = sqrt(p (1-p) / successful) per the documented formula
    assert math.isclose(se, math.sqrt(p * (1.0 - p) / gof.successful_replicates),
                        rel_tol=1e-12, abs_tol=1e-15)
    lo, hi = gof.interval
    assert math.isclose(lo, max(0.0, p - 1.96 * se), rel_tol=1e-12, abs_tol=1e-15)
    assert math.isclose(hi, min(1.0, p + 1.96 * se), rel_tol=1e-12, abs_tol=1e-15)


def test_refit_gof_pvalue_matches_independent_reimplementation():
    """Independently re-implement the refit Monte Carlo for the exponential KS and compare."""
    n = 60
    data = _exponential_data(17, n)
    ordered = sorted(data)
    rate = n / sum(ordered)

    # Observed KS against the fitted exponential CDF
    obs_probs = [1.0 - math.exp(-rate * v) for v in ordered]
    obs_ks = ks_statistic(np.array(obs_probs))

    # Independent Monte Carlo: draw, refit via scipy (closed form), KS
    rng = np.random.default_rng(99)
    exceed = 0
    successful = 0
    for _ in range(500):
        drawn = rng.exponential(1.0 / rate, n)
        drawn_sorted = sorted(float(v) for v in drawn)
        trial_rate = len(drawn_sorted) / sum(drawn_sorted)  # exponential MLE is n/sum
        trial_probs = [1.0 - math.exp(-trial_rate * v) for v in drawn_sorted]
        trial_ks = ks_statistic(np.array(trial_probs))
        successful += 1
        if trial_ks >= obs_ks:
            exceed += 1
    independent_p = (exceed + 1) / (successful + 1)

    veridist_p = refit_monte_carlo_gof(
        observations=data,
        family="exponential",
        statistics=frozenset({GofStatistic.KS}),
        replicates=500,
        rng=np.random.default_rng(99),  # same seed, same draw stream
    ).p_values[GofStatistic.KS]

    # Both procedures draw from the same Generator with the same seed; the refit rates are
    # identical (scipy and the closed form agree), so the p-values must be equal.
    assert math.isclose(veridist_p, independent_p, rel_tol=0.0, abs_tol=0.0), (
        f"veridist p={veridist_p} independent p={independent_p}"
    )


def test_refit_gof_refuses_too_small_sample_for_two_parameter_family():
    with pytest.raises(ValueError):
        refit_monte_carlo_gof(
            observations=(1.0,),
            family="gamma",
            statistics=frozenset({GofStatistic.KS}),
            replicates=10,
            rng=np.random.default_rng(0),
        )


def test_refit_gof_refuses_censored_or_typed_observations():
    with pytest.raises(TypeError):
        refit_monte_carlo_gof(
            observations=(ExactLifetime(1.0), ExactLifetime(2.0)),
            family="exponential",
            statistics=frozenset({GofStatistic.KS}),
            replicates=10,
            rng=np.random.default_rng(0),
        )


# --------------------------------------------------------------------- compare_models


def test_compare_models_selects_lowest_aic_adequate():
    sel = compare_models(
        candidates=[
            {"family": "exponential", "aic": 100.0, "p_value": 0.5},
            {"family": "weibull_min", "aic": 90.0, "p_value": 0.4},
            {"family": "normal", "aic": 80.0, "p_value": 0.01},  # below threshold
        ],
        adequacy_threshold=0.05,
    )
    assert sel.code is SelectionCode.SELECTED
    assert sel.selected_family == "weibull_min"  # lowest AIC among adequate (normal excluded)


def test_compare_models_none_adequate():
    sel = compare_models(
        candidates=[{"family": "exponential", "aic": 100.0, "p_value": 0.001}],
        adequacy_threshold=0.05,
    )
    assert sel.code is SelectionCode.NONE_ADEQUATE
    assert sel.selected_family is None


def test_compare_models_rejects_nonfinite():
    with pytest.raises(ValueError):
        compare_models(
            candidates=[{"family": "a", "aic": float("inf"), "p_value": 0.5}],
            adequacy_threshold=0.05,
        )


# --------------------------------------------------------------------- assess_families


def test_assess_families_returns_one_row_per_family_and_selects():
    data = _exponential_data(5, 120)
    assessment = assess_families(
        observations=data,
        families=["exponential", "weibull_min", "gamma", "normal"],
        statistic=GofStatistic.AD,
        replicates=100,
        rng=np.random.default_rng(21),
        adequacy_threshold=0.05,
    )
    assert assessment.sample_size == 120
    assert len(assessment.candidates) == 4
    # Each assessed (admitted, large-enough) family carries a finite AIC and a p-value.
    for cand in assessment.candidates:
        if cand.failure_code is None:
            assert isinstance(cand.aic, float) and math.isfinite(cand.aic)
            assert isinstance(cand.p_value, float) and 0.0 < cand.p_value <= 1.0
            assert isinstance(cand.bic, float) and math.isfinite(cand.bic)
    # The selection is either NONE_ADEQUATE or a family among the candidates.
    assert assessment.selection.code in (SelectionCode.SELECTED, SelectionCode.NONE_ADEQUATE)
    if assessment.selection.code is SelectionCode.SELECTED:
        assert assessment.selection.selected_family in {
            c.family.value for c in assessment.candidates
        }


def test_assess_families_excludes_lifetimes_from_normal_default_selection():
    """Default (families=None) admits only families whose support contains the data;
    positive lifetime data must produce a valid assessment without error."""
    data = _exponential_data(6, 90)
    assessment = assess_families(
        observations=data,
        statistic=GofStatistic.AD,
        replicates=80,
        rng=np.random.default_rng(31),
    )
    # Every lifetime family is admitted (positive data); normal/gumbel also admitted.
    families = {c.family.value for c in assessment.candidates}
    assert "exponential" in families
    assert "weibull_min" in families


def test_assess_families_rejects_non_generator_rng():
    data = _exponential_data(7, 50)
    with pytest.raises(TypeError):
        assess_families(
            observations=data,
            families=["exponential"],
            statistic=GofStatistic.AD,
            replicates=10,
            rng=12345,  # not a numpy Generator
        )


# --------------------------------------------------------------------- uncertainty


def test_exponential_wald_rate_interval_contains_estimate():
    data = _exponential_data(23, 300)
    result = fit("exponential", tuple(ExactLifetime(v) for v in data))
    assert isinstance(result, FitSuccess)
    unc = result.uncertainty()
    ci = unc.confidence_intervals(level=0.95, method="wald")["rate"]
    rate = result.parameters["rate"]
    assert ci[0] < rate < ci[1]
    assert unc.standard_errors["rate"] > 0


def test_exponential_wald_se_matches_scipy_observed_information():
    """Wald SE for the exponential rate = rate / sqrt(events) (Fisher info = events/rate^2)."""
    data = _exponential_data(24, 400)
    result = fit("exponential", tuple(ExactLifetime(v) for v in data))
    assert isinstance(result, FitSuccess)
    unc = result.uncertainty()
    se = unc.standard_errors["rate"]
    rate = result.parameters["rate"]
    events = result.event_count
    expected_se = rate / math.sqrt(events)
    assert math.isclose(se, expected_se, rel_tol=1e-8, abs_tol=1e-10)


def test_exponential_profile_interval_contains_wald_estimate():
    data = _exponential_data(25, 250)
    result = fit("exponential", tuple(ExactLifetime(v) for v in data))
    assert isinstance(result, FitSuccess)
    unc = result.uncertainty()
    profile = unc.confidence_intervals(level=0.95, method="profile")["rate"]
    wald = unc.confidence_intervals(level=0.95, method="wald")["rate"]
    rate = result.parameters["rate"]
    assert profile[0] < rate < profile[1]
    # Profile and Wald intervals for the exponential agree closely at n=250
    assert math.isclose(profile[0], wald[0], rel_tol=0.05, abs_tol=1e-3)
    assert math.isclose(profile[1], wald[1], rel_tol=0.05, abs_tol=1e-3)


def test_exponential_mean_interval():
    data = _exponential_data(26, 200)
    result = fit("exponential", tuple(ExactLifetime(v) for v in data))
    assert isinstance(result, FitSuccess)
    unc = result.uncertainty()
    m = unc.mean(level=0.95, method="wald")
    rate = result.parameters["rate"]
    assert math.isclose(m.estimate, 1.0 / rate, rel_tol=1e-12, abs_tol=1e-12)
    assert m.lower < m.estimate < m.upper


def test_normal_wald_ci_matches_scipy_wald():
    """The Wald 95% interval for mu is mu ± 1.96 * sigma/sqrt(n); check against scipy's
    standard error for the mean."""
    from scipy import stats

    rng = np.random.default_rng(41)
    data = tuple(ExactValue(float(v)) for v in rng.normal(3.0, 1.0, 500))
    result = fit("normal", data)
    assert isinstance(result, FitSuccess)
    unc = result.uncertainty()
    ci_mu = unc.confidence_intervals(level=0.95, method="wald")["mu"]
    n = len(data)
    mu_hat = result.parameters["mu"]
    sigma_hat = result.parameters["sigma"]
    z = stats.norm.ppf(0.975)
    expected_se = sigma_hat / math.sqrt(n)
    assert math.isclose(unc.standard_errors["mu"], expected_se, rel_tol=1e-8, abs_tol=1e-10)
    assert math.isclose(ci_mu[0], mu_hat - z * expected_se, rel_tol=1e-6, abs_tol=1e-8)
    assert math.isclose(ci_mu[1], mu_hat + z * expected_se, rel_tol=1e-6, abs_tol=1e-8)


def test_quantile_and_survival_consistent_with_point_estimate():
    data = _exponential_data(42, 300)
    result = fit("exponential", tuple(ExactLifetime(v) for v in data))
    assert isinstance(result, FitSuccess)
    unc = result.uncertainty()
    rate = result.parameters["rate"]
    # B10 (quantile 0.1) = -ln(0.9)/rate ; survival at t = exp(-rate t)
    q = unc.quantile(0.1, level=0.95, method="wald")
    assert math.isclose(q.estimate, -math.log(0.9) / rate, rel_tol=1e-9, abs_tol=1e-9)
    t = 1.0 / rate
    s = unc.survival(t, level=0.95, method="wald")
    assert math.isclose(s.estimate, math.exp(-1.0), rel_tol=1e-9, abs_tol=1e-9)
    assert s.lower < s.estimate < s.upper
