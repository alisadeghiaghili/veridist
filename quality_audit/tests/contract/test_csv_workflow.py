"""CSV workflow: strict sequential ingestion, exponential rate-only fit, encoding and
malformed-record handling, and path-non-leakage.

The CSV adapter is the only user-facing ingestion path that reads a file directly. Its
documented contract (adapters/csv_lifetimes.py): exact header, UTF-8, no type inference,
single pass, no path in the public outcome. ``fit_exponential_csv`` is the rate-only
entry point (it reduces to the exponential fit; no other family is exposed via CSV).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from veridist import (
    CsvLifetimeLimits,
    CsvLifetimeSchema,
    ExponentialSourceFitResult,
    PublicSourceId,
    fit_exponential_csv,
)
from veridist.engine.outcome import CompleteOutcome, FailedOutcome

SOURCE_ID = "src_0123456789abcdef0123456789abcdef"
LIMITS = CsvLifetimeLimits(4096, 4096)
SCHEMA = CsvLifetimeSchema("time", "event_observed")


def _fit(csv_text: str, path: Path):
    path.write_bytes(csv_text.encode("utf-8"))
    return fit_exponential_csv(path, schema=SCHEMA, source_id=PublicSourceId(SOURCE_ID), limits=LIMITS)


class TestCsvSuccess:
    def test_uncensored_rate_is_closed_form(self, tmp_path):
        # rate = events / total_time = 3 / (1+2+3) = 0.5
        result = _fit("time,event_observed\n1,1\n2,1\n3,1\n", tmp_path / "a.csv")
        assert isinstance(result, ExponentialSourceFitResult)
        assert isinstance(result.execution.outcome, CompleteOutcome)
        assert result.fit is not None
        assert abs(result.fit.rate - 0.5) < 1e-15

    def test_censored_rows_count_as_time_not_events(self, tmp_path):
        # events=2, times=1,2 (event) + 5,7 (censored); total_time=15; rate=2/15
        result = _fit(
            "time,event_observed\n1,1\n2,1\n5,0\n7,0\n", tmp_path / "a.csv"
        )
        assert result.fit is not None
        assert abs(result.fit.rate - 2.0 / 15.0) < 1e-15
        assert result.execution.provenance.execution.passes.actual_pass_count == 1

    def test_str_path_accepted(self, tmp_path):
        p = tmp_path / "a.csv"
        p.write_text("time,event_observed\n2,1\n", encoding="utf-8")
        result = fit_exponential_csv(
            str(p), schema=SCHEMA, source_id=PublicSourceId(SOURCE_ID), limits=LIMITS
        )
        assert result.fit is not None
        assert abs(result.fit.rate - 0.5) < 1e-15


class TestCsvEncoding:
    def test_truly_invalid_utf8_bytes(self, tmp_path):
        # 0xE9 alone is not a valid UTF-8 continuation/lead sequence: forces a decode failure.
        p = tmp_path / "bad.csv"
        p.write_bytes(b"time,event_observed\n1,1\n" + bytes([0xE9]) + b"\n")
        result = fit_exponential_csv(p, schema=SCHEMA, source_id=PublicSourceId(SOURCE_ID), limits=LIMITS)
        assert result.fit is None
        assert isinstance(result.execution.outcome, FailedOutcome)


class TestCsvMalformed:
    def test_blank_record_rejected(self, tmp_path):
        """A mid-file blank record is rejected (the trailing-only tolerance is
        documented in KNOWN_LIMITS.md; see the regression test for the trailing
        case, which exposes a doc/impl inconsistency at the fit_exponential_csv
        execution layer)."""
        result = _fit("time,event_observed\n1,1\n\n2,1\n", tmp_path / "a.csv")
        assert result.fit is None
        assert isinstance(result.execution.outcome, FailedOutcome)

    def test_missing_header_rejected(self, tmp_path):
        result = _fit("1,1\n2,1\n", tmp_path / "a.csv")
        assert result.fit is None

    def test_wrong_header_names_rejected(self, tmp_path):
        result = _fit("duration,alive\n1,1\n", tmp_path / "a.csv")
        assert result.fit is None

    def test_duplicate_header_rejected(self, tmp_path):
        result = _fit("time,time\n1,1\n", tmp_path / "a.csv")
        assert result.fit is None

    def test_extra_column_rejected(self, tmp_path):
        result = _fit("time,event_observed,extra\n1,1,1\n", tmp_path / "a.csv")
        assert result.fit is None

    def test_negative_time_rejected(self, tmp_path):
        result = _fit("time,event_observed\n-1,1\n", tmp_path / "a.csv")
        assert result.fit is None

    def test_non_numeric_time_rejected(self, tmp_path):
        result = _fit("time,event_observed\nabc,1\n", tmp_path / "a.csv")
        assert result.fit is None

    def test_bad_event_token_rejected(self, tmp_path):
        # the event column must be exactly 0 or 1
        result = _fit("time,event_observed\n1,2\n", tmp_path / "a.csv")
        assert result.fit is None

    def test_no_events_is_a_typed_fit_failure_not_a_zero_rate(self, tmp_path):
        # all censored: 0 events -> the exponential fit cannot estimate a rate. The pass
        # completes cleanly (the CSV is well-formed) but the fit is a typed failure.
        result = _fit("time,event_observed\n5,0\n7,0\n", tmp_path / "a.csv")
        assert isinstance(result.execution.outcome, CompleteOutcome)
        assert result.fit is not None
        assert "NO_OBSERVED_EVENTS" in str(result.fit.code)
        assert result.fit.event_count == 0


class TestCsvPathNonLeakage:
    def test_public_outcome_does_not_carry_the_path(self, tmp_path):
        sentinel = "this-sentinel-path-must-not-appear"
        p = tmp_path / f"{sentinel}.csv"
        result = fit_exponential_csv(
            p, schema=SCHEMA, source_id=PublicSourceId(SOURCE_ID), limits=LIMITS
        )
        # even on failure (file is missing) the path must not leak
        assert sentinel not in repr(result)
        assert sentinel not in repr(result.execution)

    def test_missing_file_is_typed_failure(self):
        result = fit_exponential_csv(
            Path("no-such-file-xyz.csv"),
            schema=SCHEMA, source_id=PublicSourceId(SOURCE_ID), limits=LIMITS,
        )
        assert result.fit is None
        assert isinstance(result.execution.outcome, FailedOutcome)


class TestCsvLimitsContract:
    def test_limits_must_cover_one_chunk(self):
        with pytest.raises(ValueError):
            CsvLifetimeLimits(4096, 1024)  # inflight < chunk

    def test_limits_must_be_positive_integers(self):
        with pytest.raises((ValueError, TypeError)):
            CsvLifetimeLimits(0, 0)

    def test_schema_columns_must_differ(self):
        with pytest.raises(ValueError):
            CsvLifetimeSchema("time", "time")

    def test_schema_columns_must_be_nonempty(self):
        with pytest.raises(ValueError):
            CsvLifetimeSchema("", "event_observed")
