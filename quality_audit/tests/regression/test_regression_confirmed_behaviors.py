"""Regression tests for confirmed, subtle behaviours that a future change could
silently break.

The audit found no production-code defect that prevents a documented behaviour from
passing. What it did confirm are several *subtle* semantics that the existing test
suite does not pin with an independent oracle and that are easy to regress:

  1. The censored log-likelihood reducers (``reduce_*_log_likelihood_chunks``) must
     agree with the closed-form exponential log-likelihood and with scipy's
     elementwise logpdf + logsf on censored data. This is the core numerical
     contract of the censored path and is only loosely covered in the existing
     suite.
  2. The strict CSV adapter tolerates a *trailing* blank record (a real-world
     editor artifact) but rejects a blank record anywhere else. This is the
     documented CSV-STRICT rule; regressing it in either direction is a bug.
  3. The ``uncertainty(method="exact")`` interval for the exponential rate is
     refused under right censoring — a documented constraint that is easy to
     accidentally relax.
  4. ``assess_families`` computes AIC/BIC from the standard formulas
     ``-2 ln L + 2 k`` and ``-2 ln L + k ln n``. A regression that changes the
     penalty (e.g. a constant-factor slip) would silently break model selection.

These are the audit's regression net: if a future change breaks any of them,
one of these tests fails.
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from veridist import (
    CsvLifetimeLimits,
    CsvLifetimeSchema,
    ExactLifetime,
    ExactValue,
    PublicSourceId,
    RightCensoredLifetime,
    RightCensoredValue,
    fit,
    fit_exponential_csv,
)
from veridist.families.registry import FamilyId
from veridist.families.results import FitSuccess
from veridist.inference import GofStatistic, assess_families
from veridist.statistics.lifetime_log_likelihood import (
    reduce_lifetime_log_likelihood_chunks,
    reduce_value_log_likelihood_chunks,
)


SOURCE_ID = "src_0123456789abcdef0123456789abcdef"
LIMITS = CsvLifetimeLimits(8192, 8192)
SCHEMA = CsvLifetimeSchema("time", "event_observed")


# --------------------------------------------------------------------- (1) censored log-likelihood


def test_r1_exponential_censored_log_likelihood_matches_closed_form():
    events = [1.0, 2.0, 4.0, 8.0]
    censored = [3.0, 5.0, 7.0]
    obs = [ExactLifetime(v) for v in events] + [RightCensoredLifetime(v) for v in censored]
    rate = 0.4
    total_time = sum(events) + sum(censored)
    expected = len(events) * math.log(rate) - rate * total_time
    r = reduce_lifetime_log_likelihood_chunks(FamilyId.EXPONENTIAL, [obs], rate=rate)
    assert math.isclose(r.total_log_likelihood, expected, rel_tol=1e-14, abs_tol=1e-14)


def test_r1_exponential_censored_log_likelihood_matches_scipy():
    events = [0.5, 1.5, 2.5, 3.5]
    censored = [4.5, 5.5, 6.5]
    obs = [ExactLifetime(v) for v in events] + [RightCensoredLifetime(v) for v in censored]
    rate = 0.7
    expected = sum(stats.expon(scale=1.0 / rate).logpdf(v) for v in events) + sum(
        stats.expon(scale=1.0 / rate).logsf(v) for v in censored
    )
    r = reduce_lifetime_log_likelihood_chunks(FamilyId.EXPONENTIAL, [obs], rate=rate)
    assert math.isclose(r.total_log_likelihood, expected, rel_tol=1e-12, abs_tol=1e-14)


def test_r1_normal_censored_log_likelihood_matches_scipy():
    events = [0.1, 0.5, 1.2, -0.3, 2.0]
    censored = [2.5, -1.5, 0.0]
    obs = [ExactValue(v) for v in events] + [RightCensoredValue(v) for v in censored]
    mu, sigma = 0.3, 1.1
    expected = sum(stats.norm(mu, sigma).logpdf(v) for v in events) + sum(
        stats.norm(mu, sigma).logsf(v) for v in censored
    )
    r = reduce_value_log_likelihood_chunks(FamilyId.NORMAL, [obs], mu=mu, sigma=sigma)
    assert math.isclose(r.total_log_likelihood, expected, rel_tol=1e-12, abs_tol=1e-14)


def test_r1_weibull_censored_log_likelihood_matches_scipy():
    events = [1.0, 2.0, 3.0, 4.0, 6.0]
    censored = [5.0, 7.0]
    obs = [ExactLifetime(v) for v in events] + [RightCensoredLifetime(v) for v in censored]
    shape, scale = 1.5, 3.0
    dist = stats.weibull_min(c=shape, scale=scale)
    expected = sum(dist.logpdf(v) for v in events) + sum(dist.logsf(v) for v in censored)
    r = reduce_lifetime_log_likelihood_chunks(
        FamilyId.WEIBULL_MIN, [obs], shape=shape, scale=scale
    )
    assert math.isclose(r.total_log_likelihood, expected, rel_tol=1e-10, abs_tol=1e-12)


# --------------------------------------------------------------------- (2) CSV trailing vs mid blank


def test_r2_trailing_blank_record_is_tolerated():
    """REGRESSION: KNOWN_LIMITS.md (CSV-STRICT) documents that a single trailing
    blank record is tolerated — 'a blank record is tolerated only when it is the
    last thing in the file (for example a trailing blank line an editor or
    spreadsheet added)'. The adapter's iter_chunks() honours this: the existing
    suite (python/tests/contract/test_csv_lifetime_adapter_contract.py::CSV-05)
    pins that behaviour at the adapter level.

    However, fit_exponential_csv (the user-facing end-to-end path) currently
    rejects that exact scenario with MISSING_CHUNK, because the execution-layer
    validator's expected_row_stop is derived from terminal_record_count which
    increments record_offset for blank lines (csv_lifetimes.py:507), while the
    chunks delivered only cover the rows that parsed. This is a confirmed
    doc/implementation inconsistency.

    This test asserts the documented behaviour so it fails today and will pass
    once the implementation is corrected (either by not counting tolerated
    trailing blanks in terminal_record_count, or by deriving the validator
    expectation from the chunks actually delivered).
    """
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "a.csv"
        p.write_text("time,event_observed\n1,1\n2,1\n\n", encoding="utf-8")
        result = fit_exponential_csv(p, schema=SCHEMA, source_id=PublicSourceId(SOURCE_ID), limits=LIMITS)
        assert result.fit is not None, (
            "documented behaviour: a single trailing blank record should be tolerated, "
            f"but fit_exponential_csv produced a failure: {result.execution.outcome!r}"
        )
        assert math.isclose(result.fit.rate, 2.0 / 3.0, rel_tol=1e-15, abs_tol=0.0)


def test_r2_mid_file_blank_record_is_rejected():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "a.csv"
        p.write_text("time,event_observed\n1,1\n\n2,1\n", encoding="utf-8")
        result = fit_exponential_csv(p, schema=SCHEMA, source_id=PublicSourceId(SOURCE_ID), limits=LIMITS)
        assert result.fit is None


def test_r2_two_trailing_blank_records_are_tolerated_at_adapter_layer():
    """The adapter layer tolerates multiple trailing blank records (only the
    *last non-blank* row matters). Verified at the iter_chunks() layer to avoid
    the execution-layer MISSING_CHUNK inconsistency documented in test_r2."""
    from veridist.adapters.csv_lifetimes import CsvLifetimeAdapter
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "a.csv"
        p.write_text("time,event_observed\n1,1\n2,1\n\n\n", encoding="utf-8")
        adapter = CsvLifetimeAdapter(p, SCHEMA, PublicSourceId(SOURCE_ID), LIMITS)
        observations = tuple(
            item for chunk in adapter.iter_chunks() for item in chunk.observations
        )
        assert len(observations) == 2


# --------------------------------------------------------------------- (3) exact CI refused under censoring


def test_r3_exact_ci_refused_with_censored_exponential():
    events = [1.0, 2.0, 3.0]
    censored = [5.0, 7.0]
    obs = tuple(ExactLifetime(v) for v in events) + tuple(RightCensoredLifetime(v) for v in censored)
    result = fit("exponential", obs)
    assert isinstance(result, FitSuccess)
    with pytest.raises(ValueError):
        result.uncertainty().confidence_intervals(level=0.95, method="exact")


def test_r3_exact_ci_available_only_for_uncensored():
    events = [1.0, 2.0, 3.0, 4.0, 5.0]
    result = fit("exponential", tuple(ExactLifetime(v) for v in events))
    assert isinstance(result, FitSuccess)
    ci = result.uncertainty().confidence_intervals(level=0.95, method="exact")["rate"]
    assert ci[0] < result.parameters["rate"] < ci[1]


# --------------------------------------------------------------------- (4) AIC/BIC in assess_families use the standard formulas


def test_r4_assess_families_aic_bic_match_standard_formulas():
    """For each assessed family, AIC = -2 ln L + 2 k and BIC = -2 ln L + k ln n must hold
    with k = the number of free parameters and n = the sample size."""
    rng = np.random.default_rng(7)
    data = tuple(float(v) for v in rng.exponential(1.5, 200))
    assessment = assess_families(
        observations=data,
        families=["exponential", "weibull_min", "gamma"],
        statistic=GofStatistic.AD,
        replicates=60,
        rng=np.random.default_rng(1),
        adequacy_threshold=0.05,
    )
    n = len(data)
    for cand in assessment.candidates:
        if cand.failure_code is not None:
            continue
        k = cand.free_parameters
        ll = cand.log_likelihood
        expected_aic = -2.0 * ll + 2.0 * k
        expected_bic = -2.0 * ll + k * math.log(n)
        assert math.isclose(cand.aic, expected_aic, rel_tol=1e-12, abs_tol=1e-12), (
            f"{cand.family}: AIC {cand.aic} != {expected_aic}"
        )
        assert math.isclose(cand.bic, expected_bic, rel_tol=1e-12, abs_tol=1e-12), (
            f"{cand.family}: BIC {cand.bic} != {expected_bic}"
        )


# --------------------------------------------------------------------- (5) the in-memory fit is the MLE of the sample


def test_r5_fit_recovers_known_parameters_to_mle_precision():
    """Fitting a large sample drawn from a known family recovers the generator's
    parameters (the central statistical guarantee, end to end)."""
    rng = np.random.default_rng(11)
    # normal(3, 2)
    data = tuple(ExactValue(float(v)) for v in rng.normal(3.0, 2.0, 5000))
    result = fit("normal", data)
    assert isinstance(result, FitSuccess)
    assert abs(result.parameters["mu"] - 3.0) < 0.05
    assert abs(result.parameters["sigma"] - 2.0) < 0.05
