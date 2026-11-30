"""Scale-engine validation: the bit-identical reproducibility contract and the
in-memory <-> scale equivalence.

The documented contract (scale/_fit.py): the estimate, the canonical state and its
digest are identical for every choice of batch size, partition layout, executor,
worker count, spool or resume point within one numeric environment. These tests
exercise that contract and cross-check scale fits against the in-memory ``fit`` and
against scipy MLE on the same data.
"""

from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "utilities"))
from test_helpers import fit_scipy_mle  # noqa: E402

from veridist import scale  # noqa: E402
from veridist.families.results import FitFailure, FitSuccess  # noqa: E402

N = 2_000


def _exponential(seed: int) -> np.ndarray:
    return np.random.default_rng(seed).exponential(2.0, N) + 1e-9


def _weibull(seed: int, c: float, s: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.weibull(c, N) * s + 1e-9


# --------------------------------------------------------------------- in-memory equivalence


@pytest.mark.parametrize("family,data_fn", [
    ("exponential", lambda: _exponential(1)),
    ("normal", lambda: np.random.default_rng(2).normal(0.0, 1.0, N)),
    ("gamma", lambda: np.random.default_rng(3).gamma(2.0, 1.5, N) + 1e-9),
    ("lognormal", lambda: np.random.default_rng(4).lognormal(0.0, 0.7, N) + 1e-9),
    ("weibull_min", lambda: _weibull(5, 1.6, 40.0)),
    ("gumbel_right", lambda: np.random.default_rng(6).gumbel(0.0, 1.0, N)),
])
def test_scale_fit_equals_in_memory_fit(family, data_fn):
    """The scale fit of a family on data must give the same parameters as the
    in-memory ``veridist.fit`` on the identical observations."""
    import veridist

    data = np.asarray(data_fn(), dtype=np.float64)
    scale_result = scale.fit(scale.NumpySource(data, partition_rows=500), family)
    assert isinstance(scale_result.fit, FitSuccess), f"{family} scale fit failed: {scale_result.fit!r}"

    obs_type = veridist.ExactLifetime if family in (
        "exponential", "gamma", "weibull_min", "lognormal") else veridist.ExactValue
    memory_result = veridist.fit(family, tuple(obs_type(float(v)) for v in data))
    assert isinstance(memory_result, FitSuccess), f"{family} in-memory fit failed"

    # One-pass families (normal/exponential) have an exact sufficient-statistic estimator,
    # so the scale and in-memory results are bit-identical. Multi-pass families (gamma,
    # weibull_min, gumbel_right) use iterative optimizers with different summation orders
    # in the two engines, so they agree to ~1e-7 relative (both converge to the same MLE).
    bit_exact = family in ("normal", "exponential")
    for name, expected in memory_result.parameters.items():
        got = scale_result.fit.parameters[name]
        assert math.isclose(got, expected, rel_tol=0.0 if bit_exact else 1e-7,
                            abs_tol=0.0 if bit_exact else 1e-9), (
            f"{family}.{name}: scale={got!r} memory={expected!r}"
        )


@pytest.mark.parametrize("family,data", [
    ("exponential", _exponential(11)),
    ("gamma", np.random.default_rng(12).gamma(2.0, 1.5, N) + 1e-9),
    ("weibull_min", _weibull(13, 1.7, 10.0)),
    ("lognormal", np.random.default_rng(14).lognormal(0.3, 0.6, N) + 1e-9),
    ("normal", np.random.default_rng(15).normal(1.0, 2.0, N)),
    ("gumbel_right", np.random.default_rng(16).gumbel(0.5, 1.2, N)),
])
def test_scale_fit_parameters_match_scipy_mle(family, data):
    """The scale MLE must agree with an independent scipy MLE on the same data."""
    scale_result = scale.fit(scale.NumpySource(np.asarray(data, dtype=np.float64)), family)
    assert isinstance(scale_result.fit, FitSuccess)
    ref = fit_scipy_mle(family, np.asarray(data, dtype=np.float64))
    assert set(ref) == set(scale_result.fit.parameters)
    # Three independent optimizers (scipy, in-memory, scale) of the same MLE agree to
    # ~1e-6 relative on well-conditioned data; use 1e-5 relative to stay honest.
    for name, expected in ref.items():
        got = scale_result.fit.parameters[name]
        assert math.isclose(got, expected, rel_tol=1e-5, abs_tol=1e-6), (
            f"{family}.{name}: scale={got!r} scipy={expected!r}"
        )


# --------------------------------------------------------------------- batch / partition invariance


def test_batch_size_invariance():
    # Use a one-pass family (exponential) where the documented contract is bit-identical
    # across partition layout: the estimate AND the canonical state digest must match.
    data = _exponential(21)
    base = scale.fit(scale.NumpySource(data, partition_rows=1000), "exponential")
    for part in (100, 333, 5000):
        other = scale.fit(scale.NumpySource(data, partition_rows=part), "exponential")
        assert other.fit.parameters == base.fit.parameters, f"batch {part} differs"
        assert other.scale.state is not None and base.scale.state is not None
        assert other.scale.state.digest_sha256 == base.scale.state.digest_sha256, (
            f"digest differs at {part}"
        )


def test_max_rows_does_not_change_estimate():
    data = _exponential(22)
    base = scale.fit(scale.NumpySource(data, partition_rows=250), "exponential")
    for max_rows in (16, 1000):
        other = scale.fit(scale.NumpySource(data, partition_rows=250), "exponential", max_rows=max_rows)
        assert other.fit.parameters == base.fit.parameters, f"max_rows {max_rows} changes estimate"


# --------------------------------------------------------------------- executor invariance


def test_executor_invariance_serial_vs_threaded():
    """The documented contract: the executor changes neither the result nor the state.

    For the one-pass normal family the state digest is bit-identical. For the multi-pass
    weibull we check both (a) the digest is identical across executors and (b) the
    estimates agree to optimizer tolerance (the contract is that the *state* is unchanged,
    which fixes the estimate)."""
    # one-pass: bit-exact state across executor choice
    nexp = _exponential(23)
    serial = scale.fit(scale.NumpySource(nexp, partition_rows=400), "exponential")
    threaded = scale.fit(
        scale.NumpySource(nexp, partition_rows=400), "exponential", executor=scale.ThreadExecutor(4)
    )
    assert threaded.fit.parameters == serial.fit.parameters
    assert threaded.scale.state.digest_sha256 == serial.scale.state.digest_sha256
    # The default (None) executor records no execution provenance; an explicit
    # ThreadExecutor records executor="threads".
    assert serial.scale.execution is None
    assert threaded.scale.execution is not None
    assert threaded.scale.execution.executor == "threads"

    # multi-pass: same state digest under different executors
    data = _weibull(24, 1.4, 12.0)
    serial_w = scale.fit(scale.NumpySource(data, partition_rows=700), "weibull_min")
    threaded_w = scale.fit(
        scale.NumpySource(data, partition_rows=700), "weibull_min", executor=scale.ThreadExecutor(3)
    )
    assert threaded_w.scale.state.digest_sha256 == serial_w.scale.state.digest_sha256
    for name, expected in serial_w.fit.parameters.items():
        got = threaded_w.fit.parameters[name]
        assert math.isclose(got, expected, rel_tol=1e-7, abs_tol=1e-9), f"weibull {name} differs"


# --------------------------------------------------------------------- backend equivalence (numpy / parquet / polars / duckdb)


def test_backend_equivalence_numpy_parquet_polars_duckdb():
    """The same data read through four backends must give bit-identical parameters and digests."""
    data = _exponential(24)
    reference = scale.fit(scale.NumpySource(data, partition_rows=500), "exponential")

    results = {"numpy": reference}
    with tempfile.TemporaryDirectory() as d:
        # parquet
        import pyarrow as pa
        import pyarrow.parquet as pq

        pq.write_table(pa.table({"x": data}), Path(d) / "t.parquet")
        results["parquet"] = scale.fit(
            scale.ParquetSource(Path(d) / "t.parquet", "x"), "exponential"
        )
        # polars
        polars = pytest.importorskip("polars")
        results["polars"] = scale.fit(
            scale.PolarsSource(polars.DataFrame({"x": data.tolist()}), "x"), "exponential"
        )
        # duckdb
        duckdb = pytest.importorskip("duckdb")
        conn = duckdb.connect()
        rel = conn.from_arrow(pa.table({"x": data}))
        results["duckdb"] = scale.fit(scale.DuckDBSource(rel, "x"), "exponential")

    for name, res in results.items():
        assert isinstance(res.fit, FitSuccess), f"{name} backend fit failed"
        # exponential is one-pass with an exact estimator: bit-identical across backends
        assert res.fit.parameters == reference.fit.parameters, f"{name} parameters differ"
        assert res.scale.state.digest_sha256 == reference.scale.state.digest_sha256, (
            f"{name} state digest differs from numpy"
        )
        assert res.scale.source_kind == name


# --------------------------------------------------------------------- checkpoint / resume


def test_checkpoint_resume_reads_no_partitions_and_matches():
    data = _weibull(25, 1.3, 8.0)
    source = scale.NumpySource(data, partition_rows=300)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "job.sqlite"
        first = scale.fit(source, "weibull_min", checkpoint=path, resume=True)
        assert isinstance(first.fit, FitSuccess)
        again = scale.fit(
            source, "weibull_min", checkpoint=scale.SQLitePartitionStore(path), resume=True
        )
        assert again.fit.parameters == first.fit.parameters
        assert again.scale.checkpoint is not None
        assert (again.scale.checkpoint.resumed, again.scale.checkpoint.read_partitions) == (True, 0)


def test_checkpoint_refuses_foreign_job():
    data = _weibull(26, 1.3, 8.0)
    source = scale.NumpySource(data, partition_rows=300)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "job.sqlite"
        scale.fit(source, "normal", checkpoint=path, resume=True)
        with pytest.raises(scale.ScaleCheckpointError) as exc:
            scale.fit(source, "gamma", checkpoint=path, resume=True)
        assert exc.value.code is scale.ScaleCheckpointErrorCode.JOB_MISMATCH


def test_checkpoint_resume_fresh_vs_resumed_flag():
    """A first checkpointed run reports resumed=False; an identical re-run reports
    resumed=True and reads zero partitions (the documented continue semantics)."""
    data = _exponential(27)
    source = scale.NumpySource(data, partition_rows=200)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "job.sqlite"
        first = scale.fit(source, "normal", checkpoint=path, resume=True)
        assert first.scale.checkpoint is not None
        assert first.scale.checkpoint.resumed is False
        second = scale.fit(
            source, "normal", checkpoint=scale.SQLitePartitionStore(path), resume=True
        )
        assert second.scale.checkpoint.resumed is True
        assert second.scale.checkpoint.read_partitions == 0
        assert second.fit.parameters == first.fit.parameters


# --------------------------------------------------------------------- spool


def test_single_use_source_needs_spool_and_spool_changes_nothing():
    import pyarrow as pa

    data = _weibull(28, 1.5, 12.0)
    table = pa.table({"x": data})
    reader = pa.RecordBatchReader.from_batches(table.schema, table.to_batches(300))
    # without a spool, a single-use source is refused before any read
    with pytest.raises(scale.ScaleSourceError) as exc:
        scale.fit(scale.ArrowSource(reader, "x"), "weibull_min")
    assert exc.value.code is scale.ScaleSourceErrorCode.SPOOL_REQUIRED

    # with a spool it succeeds and matches the numpy reference
    reference = scale.fit(scale.NumpySource(data, partition_rows=500), "weibull_min")
    reader2 = pa.RecordBatchReader.from_batches(table.schema, table.to_batches(300))
    with tempfile.TemporaryDirectory() as d:
        policy = scale.ScaleSpoolPolicy(max_bytes=10_000_000, directory=d)
        spooled = scale.fit(scale.ArrowSource(reader2, "x"), "weibull_min", spool=policy)
    assert spooled.fit.parameters == reference.fit.parameters
    assert spooled.scale.spool is not None
    assert spooled.scale.spool.row_count == N
    # the spool directory must be cleaned up: a well-behaved cleanup removes the whole
    # private directory; at minimum no spool file may remain.
    remaining = list(Path(d).iterdir()) if Path(d).exists() else []
    assert remaining == [], f"spool directory left contents: {remaining}"


# --------------------------------------------------------------------- typed refusals / failures


def test_negative_value_is_a_fit_failure_for_gamma_but_refusal_for_exponential():
    neg = np.array([-1.0, 2.0, 3.0, 4.0])
    # gamma/lognormal/weibull report INVALID_SUPPORT as a FitFailure value
    failure = scale.fit(scale.NumpySource(neg), "gamma").fit
    assert isinstance(failure, FitFailure)
    # exponential on a non-positive time is a state refusal (raised)
    with pytest.raises(scale.ScaleStateError) as exc:
        scale.fit(scale.NumpySource(np.array([1.0, -0.5, 2.0])), "exponential")
    assert exc.value.code is scale.ScaleStateErrorCode.VALUE_OUT_OF_SUPPORT


def test_pass_budget_below_plan_is_refused():
    with pytest.raises(scale.PassBudgetError) as exc:
        scale.fit(scale.NumpySource(np.arange(1.0, 50.0)), "weibull_min", pass_budget=2)
    assert exc.value.code.value == "PASS_BUDGET_INSUFFICIENT"


def test_source_dtype_refusals():
    with pytest.raises(scale.ScaleSourceError) as exc:
        scale.NumpySource(np.array(["a", "b"]))
    assert exc.value.code is scale.ScaleSourceErrorCode.UNSUPPORTED_DTYPE
    # NaN is refused at the value-policy layer (when the column is read), not at
    # construction time: the source accepts the array but the fit is a typed refusal.
    with pytest.raises(scale.ScaleSourceError) as exc:
        scale.fit(scale.NumpySource(np.array([1.0, float("nan"), 2.0])), "exponential")
    assert exc.value.code is scale.ScaleSourceErrorCode.NAN_VALUE


def test_non_source_argument_refused():
    with pytest.raises(TypeError):
        scale.fit([1.0, 2.0, 3.0], "exponential")  # not a Source
