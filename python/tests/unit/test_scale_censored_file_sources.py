"""Right-censored fits from file and frame sources (WP-1, slice 2).

The censored vertical of slice 1 reaches every bundled source: a source that
names a ``status_column`` (0 = independent right censoring, 1 = exact event)
yields ``(times, status)`` batch pairs, the exponential fit takes the
censored vertical and every other family is refused with
``CENSORED_FIT_UNAVAILABLE``. The folded state — and therefore the estimate,
its uncertainty and the provenance digest — is the bit-identical one of the
same values read through ``NumpySource``.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from tests.unit.scale_arrow_fixtures import failing_reader
from veridist.families.exponential import ExponentialFitSuccess
from veridist.scale import NumpySource, ProcessExecutor, ThreadExecutor, fit
from veridist.scale._arrow import ArrowSource, ParquetSource
from veridist.scale._duckdb import DuckDBSource
from veridist.scale._errors import (
    ScaleSourceError,
    ScaleSourceErrorCode,
    ScaleStateError,
    ScaleStateErrorCode,
)
from veridist.scale._polars import PolarsSource

TIMES: tuple[float, ...] = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
STATUS: tuple[int, ...] = (1, 0, 1, 0, 1, 0)
"""Three events at 1, 3 and 5; right censoring at 2, 4 and 6: r = 3, tau = 21."""

GOLDEN_RATE = float(Fraction(3, 21))


def _table(times: tuple[float, ...] = TIMES, status: tuple[int, ...] = STATUS) -> pa.Table:
    return pa.table({"x": [float(value) for value in times], "s": list(status)})


def _write_parquet(
    root: str | os.PathLike[str],
    times: tuple[float, ...] = TIMES,
    status: tuple[int, ...] = STATUS,
    *,
    status_type: pa.DataType | None = None,
    row_group_size: int = 2,
) -> Path:
    path = Path(root) / "data.parquet"
    status_dtype = status_type if status_type is not None else pa.int64()
    schema = pa.schema([pa.field("x", pa.float64()), pa.field("s", status_dtype)])
    table = pa.Table.from_arrays(
        [
            pa.array([float(value) for value in times]),
            pa.array(list(status), type=status_dtype),
        ],
        schema=schema,
    )
    pq.write_table(table, path, row_group_size=row_group_size)
    return path


def _duckdb_pair(
    times: tuple[float, ...] = TIMES, status: tuple[int, ...] = STATUS
) -> tuple[Any, str]:
    connection = duckdb.connect()
    # The time literal is cast to DOUBLE: an uncast ``1.0`` is a DECIMAL, which
    # the value policy refuses (the statuses stay integers, which it accepts).
    listing = ", ".join(f"({time}::DOUBLE, {value})" for time, value in zip(times, status))
    return connection, f"select * from (values {listing}) t(x, s)"


class _PairAssertions(unittest.TestCase):
    """What every censored source must yield: ``(times, status)`` float64 pairs."""

    def assert_pairs(
        self,
        batches: list[Any],
        times: tuple[float, ...],
        status: tuple[int, ...],
    ) -> None:
        self.assertEqual(len(batches), 1)
        batch_times, batch_status = batches[0]
        self.assertIsInstance(batch_times, np.ndarray)
        self.assertIsInstance(batch_status, np.ndarray)
        self.assertEqual(batch_times.dtype, np.float64)
        self.assertEqual(batch_status.dtype, np.float64)
        np.testing.assert_array_equal(batch_times, np.array(times))
        np.testing.assert_array_equal(batch_status, np.array(status, dtype=np.float64))


class ArrowCensoredSourceTests(_PairAssertions):
    """``ArrowSource`` with ``status_column``: pairs, refusals and the golden fit."""

    def setUp(self) -> None:
        self.table = _table()

    def test_pairs_are_yielded_and_has_status_is_true(self) -> None:
        source = ArrowSource(self.table, "x", status_column="s")
        self.assertTrue(source.has_status)
        self.assert_pairs(list(source.batches(source.partitions()[0])), TIMES, STATUS)

    def test_an_exact_source_yields_plain_arrays(self) -> None:
        source = ArrowSource(self.table, "x")
        self.assertFalse(source.has_status)
        batch = next(iter(source.batches(source.partitions()[0])))
        self.assertIsInstance(batch, np.ndarray)

    def test_a_reader_source_is_censored_too(self) -> None:
        reader = pa.RecordBatchReader.from_batches(
            self.table.schema, self.table.to_batches()
        )
        source = ArrowSource(reader, "x", status_column="s")
        self.assertTrue(source.has_status)
        self.assert_pairs(list(source.batches(source.partitions()[0])), TIMES, STATUS)

    def test_a_missing_status_column_is_refused(self) -> None:
        with self.assertRaises(ScaleSourceError) as caught:
            ArrowSource(self.table, "x", status_column="missing")
        self.assertIs(caught.exception.code, ScaleSourceErrorCode.COLUMN_NOT_FOUND)

    def test_the_status_column_must_differ_from_the_column(self) -> None:
        with self.assertRaises(ValueError):
            ArrowSource(self.table, "x", status_column="x")

    def test_a_status_column_that_is_not_a_name_is_a_type_error(self) -> None:
        for bad in ("", 5, object()):  # type: ignore[arg-type]
            with self.subTest(bad=type(bad).__name__):
                with self.assertRaises(TypeError):
                    ArrowSource(self.table, "x", status_column=bad)  # type: ignore[arg-type]

    def test_null_statuses_are_refused_by_the_value_policy(self) -> None:
        nulls = pa.table({"x": [1.0, 2.0], "s": pa.array([1, None], type=pa.int64())})
        source = ArrowSource(nulls, "x", status_column="s")
        with self.assertRaises(ScaleSourceError) as caught:
            list(source.batches(source.partitions()[0]))
        self.assertIs(caught.exception.code, ScaleSourceErrorCode.NULL_VALUE)

    def test_a_failing_stream_is_unreadable_and_keeps_no_detail(self) -> None:
        table = pa.table({"x": [1.0, 2.0], "s": [1, 0]})
        reader = failing_reader(table.schema, table.to_batches())
        source = ArrowSource(reader, "x", status_column="s")
        (partition,) = source.partitions()
        iterator = source.batches(partition)
        times, statuses = next(iterator)
        self.assertEqual(times.tolist(), [1.0, 2.0])
        self.assertEqual(statuses.tolist(), [1.0, 0.0])
        with self.assertRaises(ScaleSourceError) as context:
            next(iterator)
        self.assertIs(context.exception.code, ScaleSourceErrorCode.SOURCE_UNREADABLE)
        self.assertEqual(str(context.exception), "SOURCE_UNREADABLE")
        self.assertIsInstance(context.exception.__cause__, pa.ArrowException)

    def test_the_golden_fit_matches_the_numpy_fit(self) -> None:
        result = fit(ArrowSource(self.table, "x", status_column="s"), "exponential")
        base = fit(NumpySource(np.array(TIMES), status=np.array(STATUS)), "exponential")
        self.assertIsInstance(result.fit, ExponentialFitSuccess)
        self.assertEqual(result.fit.rate, GOLDEN_RATE)
        self.assertEqual(result.fit, base.fit)
        self.assertEqual(result.scale.state.digest_sha256, base.scale.state.digest_sha256)


class ParquetCensoredSourceTests(_PairAssertions):
    """``ParquetSource`` with ``status_column``: pairs, fingerprints and the fit."""

    def setUp(self) -> None:
        self._directory = tempfile.TemporaryDirectory()
        self.addCleanup(self._directory.cleanup)
        self.root = Path(self._directory.name)
        self.path = _write_parquet(self.root)

    def test_pairs_are_yielded_per_row_group(self) -> None:
        source = ParquetSource(self.path, "x", status_column="s")
        self.assertTrue(source.has_status)
        partitions = source.partitions()
        self.assertGreater(len(partitions), 1)
        batches = list(source.batches(partitions[0], max_rows=10))
        self.assertEqual(sum(len(times) for times, _ in batches), partitions[0].rows)
        for batch_times, batch_status in batches:
            self.assertEqual(batch_times.dtype, np.float64)
            self.assertEqual(batch_status.dtype, np.float64)

    def test_the_fingerprint_covers_the_status_column(self) -> None:
        exact = ParquetSource(self.path, "x")
        censored = ParquetSource(self.path, "x", status_column="s")
        for exact_part, censored_part in zip(exact.partitions(), censored.partitions()):
            self.assertNotEqual(exact_part.fingerprint, censored_part.fingerprint)
            self.assertEqual(exact_part.rows, censored_part.rows)

    def test_a_changed_status_column_moves_the_fingerprint(self) -> None:
        # A status whose statistics differ (all events: min = max = 1 against a
        # mix of 0s and 1s) changes the canonical record of every partition, so
        # the METADATA fingerprint moves even with the modification time pinned.
        other = Path(self._directory.name) / "other"
        other.mkdir()
        changed = _write_parquet(other, status=(1, 1, 1, 1, 1, 1))
        first = ParquetSource(self.path, "x", status_column="s").partitions()
        second = ParquetSource(changed, "x", status_column="s").partitions()
        stat = os.stat(self.path)
        os.utime(changed, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        self.assertNotEqual(
            [part.fingerprint for part in first],
            [part.fingerprint for part in second],
        )

    def test_the_content_level_hashes_the_status_column_too(self) -> None:
        metadata = ParquetSource(self.path, "x", status_column="s")
        content = ParquetSource(self.path, "x", status_column="s", content_hash=True)
        self.assertEqual(content.partitions()[0].fingerprint_level.value, "content")
        self.assertNotEqual(
            [part.fingerprint for part in metadata.partitions()],
            [part.fingerprint for part in content.partitions()],
        )

    def test_status_dtypes_the_value_policy_accepts(self) -> None:
        for status_type in (pa.int8(), pa.int32(), pa.float32(), pa.float64()):
            with self.subTest(status_type=str(status_type)):
                root = Path(self._directory.name) / f"dtype-{status_type}"
                root.mkdir()
                # One row group, so the first partition holds every row.
                path = _write_parquet(root, status_type=status_type, row_group_size=6)
                source = ParquetSource(path, "x", status_column="s")
                self.assert_pairs(list(source.batches(source.partitions()[0])), TIMES, STATUS)

    def test_a_missing_status_column_is_refused(self) -> None:
        source = ParquetSource(self.path, "x", status_column="missing")
        with self.assertRaises(ScaleSourceError) as caught:
            source.partitions()
        self.assertIs(caught.exception.code, ScaleSourceErrorCode.COLUMN_NOT_FOUND)

    def test_the_status_column_must_differ_from_the_column(self) -> None:
        with self.assertRaises(ValueError):
            ParquetSource(self.path, "x", status_column="x")

    def test_the_golden_fit_matches_the_numpy_fit(self) -> None:
        result = fit(ParquetSource(self.path, "x", status_column="s"), "exponential")
        base = fit(NumpySource(np.array(TIMES), status=np.array(STATUS)), "exponential")
        self.assertIsInstance(result.fit, ExponentialFitSuccess)
        self.assertEqual(result.fit.rate, GOLDEN_RATE)
        self.assertEqual(result.fit, base.fit)
        self.assertEqual(result.scale.state.digest_sha256, base.scale.state.digest_sha256)

    def test_a_status_outside_zero_one_is_a_state_refusal(self) -> None:
        root = Path(self._directory.name) / "bad-status"
        root.mkdir()
        path = _write_parquet(root, status=(1, 0, 2, 0, 1, 0))
        with self.assertRaises(ScaleStateError) as caught:
            fit(ParquetSource(path, "x", status_column="s"), "exponential")
        self.assertIs(caught.exception.code, ScaleStateErrorCode.STATUS_VALUE_INVALID)

    def test_checkpoint_resume_is_bit_identical(self) -> None:
        store = os.path.join(self._directory.name, "checkpoint.sqlite")
        first = fit(
            ParquetSource(self.path, "x", status_column="s"),
            "exponential",
            checkpoint=store,
        )
        second = fit(
            ParquetSource(self.path, "x", status_column="s"),
            "exponential",
            checkpoint=store,
            resume=True,
        )
        self.assertEqual(second.fit, first.fit)
        self.assertEqual(
            second.scale.state.digest_sha256, first.scale.state.digest_sha256
        )


class PolarsCensoredSourceTests(_PairAssertions):
    """``PolarsSource`` with ``status_column``: frames and plans both censor."""

    def test_a_dataframe_source_is_censored(self) -> None:
        frame = pl.DataFrame({"x": list(TIMES), "s": list(STATUS)})
        source = PolarsSource(frame, "x", status_column="s")
        self.assertTrue(source.has_status)
        self.assert_pairs(list(source.batches(source.partitions()[0])), TIMES, STATUS)

    def test_a_lazy_frame_source_is_censored(self) -> None:
        frame = pl.LazyFrame({"x": list(TIMES), "s": list(STATUS)})
        source = PolarsSource(frame, "x", status_column="s")
        self.assert_pairs(list(source.batches(source.partitions()[0])), TIMES, STATUS)

    def test_a_missing_status_column_is_refused(self) -> None:
        with self.assertRaises(ScaleSourceError) as caught:
            PolarsSource(pl.DataFrame({"x": list(TIMES)}), "x", status_column="s")
        self.assertIs(caught.exception.code, ScaleSourceErrorCode.COLUMN_NOT_FOUND)

    def test_the_status_column_must_differ_from_the_column(self) -> None:
        frame = pl.DataFrame({"x": list(TIMES), "s": list(STATUS)})
        with self.assertRaises(ValueError):
            PolarsSource(frame, "x", status_column="x")

    def test_the_golden_fit_matches_the_numpy_fit(self) -> None:
        frame = pl.DataFrame({"x": list(TIMES), "s": list(STATUS)})
        base = fit(NumpySource(np.array(TIMES), status=np.array(STATUS)), "exponential")
        for candidate in (frame, frame.lazy()):
            with self.subTest(lazy=isinstance(candidate, pl.LazyFrame)):
                result = fit(PolarsSource(candidate, "x", status_column="s"), "exponential")
                self.assertIsInstance(result.fit, ExponentialFitSuccess)
                self.assertEqual(result.fit.rate, GOLDEN_RATE)
                self.assertEqual(result.fit, base.fit)
                self.assertEqual(
                    result.scale.state.digest_sha256, base.scale.state.digest_sha256
                )


class DuckDBCensoredSourceTests(_PairAssertions):
    """``DuckDBSource`` with ``status_column``: relations and queries censor."""

    def test_a_query_source_is_censored(self) -> None:
        source = DuckDBSource(_duckdb_pair(), "x", status_column="s")
        self.assertTrue(source.has_status)
        self.assert_pairs(list(source.batches(source.partitions()[0])), TIMES, STATUS)

    def test_a_relation_source_is_censored(self) -> None:
        connection, sql = _duckdb_pair()
        relation = connection.sql(sql)
        source = DuckDBSource(relation, "x", status_column="s")
        self.assert_pairs(list(source.batches(source.partitions()[0])), TIMES, STATUS)

    def test_a_missing_status_column_is_refused(self) -> None:
        connection = duckdb.connect()
        with self.assertRaises(ScaleSourceError) as caught:
            DuckDBSource(connection.sql("select 1.0::double as x"), "x", status_column="s")
        self.assertIs(caught.exception.code, ScaleSourceErrorCode.COLUMN_NOT_FOUND)

    def test_the_status_column_must_differ_from_the_column(self) -> None:
        with self.assertRaises(ValueError):
            DuckDBSource(_duckdb_pair(), "x", status_column="x")

    def test_the_golden_fit_matches_the_numpy_fit(self) -> None:
        result = fit(DuckDBSource(_duckdb_pair(), "x", status_column="s"), "exponential")
        base = fit(NumpySource(np.array(TIMES), status=np.array(STATUS)), "exponential")
        self.assertIsInstance(result.fit, ExponentialFitSuccess)
        self.assertEqual(result.fit.rate, GOLDEN_RATE)
        self.assertEqual(result.fit, base.fit)
        self.assertEqual(result.scale.state.digest_sha256, base.scale.state.digest_sha256)


class CensoredFileSourceCrossTests(unittest.TestCase):
    """One data set, every source: the folded state is the same state."""

    def test_every_source_folds_the_same_state(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = _write_parquet(Path(directory.name))
        base = fit(NumpySource(np.array(TIMES), status=np.array(STATUS)), "exponential")
        frame = pl.DataFrame({"x": list(TIMES), "s": list(STATUS)})
        sources = {
            "arrow": ArrowSource(_table(), "x", status_column="s"),
            "parquet": ParquetSource(path, "x", status_column="s"),
            "polars": PolarsSource(frame, "x", status_column="s"),
            "duckdb": DuckDBSource(_duckdb_pair(), "x", status_column="s"),
        }
        for kind, source in sources.items():
            with self.subTest(kind=kind):
                result = fit(source, "exponential")
                self.assertEqual(result.fit, base.fit)
                self.assertEqual(
                    result.scale.state.digest_sha256, base.scale.state.digest_sha256
                )
                self.assertEqual(result.scale.row_count, base.scale.row_count)

    def test_other_families_refuse_a_censored_file_source(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = _write_parquet(Path(directory.name))
        source = ParquetSource(path, "x", status_column="s")
        for family in ("normal", "gamma", "lognormal", "weibull_min", "gumbel_right"):
            with self.subTest(family=family):
                with self.assertRaises(ScaleSourceError) as caught:
                    fit(source, family)
                self.assertIs(
                    caught.exception.code, ScaleSourceErrorCode.CENSORED_FIT_UNAVAILABLE
                )

    def test_the_source_kind_and_state_tag_are_recorded(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = _write_parquet(Path(directory.name))
        result = fit(ParquetSource(path, "x", status_column="s"), "exponential")
        self.assertEqual(result.scale.source_kind, "parquet")
        self.assertIsNotNone(result.scale.state)
        self.assertEqual(result.scale.state.state_tag, "scale.exponential.censored")


class CensoredExecutorInvarianceTests(unittest.TestCase):
    """The executors fold the same state as the serial read (WP-1 exit: identity)."""

    def setUp(self) -> None:
        self._directory = tempfile.TemporaryDirectory()
        self.addCleanup(self._directory.cleanup)
        self.path = _write_parquet(Path(self._directory.name), row_group_size=2)

    def source(self) -> ParquetSource:
        return ParquetSource(self.path, "x", status_column="s")

    def test_threads_give_the_serial_result(self) -> None:
        base = fit(self.source(), "exponential")
        threaded = fit(self.source(), "exponential", executor=ThreadExecutor(2))
        self.assertEqual(threaded.fit, base.fit)
        self.assertEqual(
            threaded.scale.state.digest_sha256, base.scale.state.digest_sha256
        )
        self.assertEqual(threaded.scale.row_count, base.scale.row_count)

    def test_processes_give_the_serial_result(self) -> None:
        base = fit(self.source(), "exponential")
        parallel = fit(self.source(), "exponential", executor=ProcessExecutor(2))
        self.assertEqual(parallel.fit, base.fit)
        self.assertEqual(
            parallel.scale.state.digest_sha256, base.scale.state.digest_sha256
        )
        self.assertEqual(parallel.scale.row_count, base.scale.row_count)


if __name__ == "__main__":
    unittest.main()