"""Seeded property tests: a folded state depends on the values, not on how they are stored."""

from __future__ import annotations

import tempfile
import unittest
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pyarrow as pa

from tests.unit.scale_arrow_fixtures import StreamExporter, write_parquet
from tests.unit.scale_frame_fixtures import connect, sql_path
from tests.unit.scale_source_oracle import ListSource
from veridist.scale._arrow import ArrowSource, ParquetSource
from veridist.scale._duckdb import DuckDBSource
from veridist.scale._errors import ScaleSourceError, ScaleSourceErrorCode
from veridist.scale._one_pass import (
    ExponentialCensoredState,
    ExponentialState,
    GammaState,
    LognormalState,
    NormalState,
)
from veridist.scale._polars import PolarsSource
from veridist.scale._sources import NumpySource, Partition, fold, fold_partition

SIZE = 120
STATES = (ExponentialState, NormalState, GammaState, LognormalState)
MAX_ROWS = (7, 100_000)


def positive_values() -> np.ndarray:
    rng = np.random.default_rng(20261011)
    return np.exp2(rng.uniform(-30.0, 30.0, SIZE)) * rng.uniform(0.5, 1.5, SIZE)


def write_layout(
    root: Path, values: np.ndarray, sizes: list[int], row_group_size: int, nested: bool = False
) -> None:
    """Split ``values`` into consecutive files of the given sizes."""

    assert sum(sizes) == len(values)
    start = 0
    for index, size in enumerate(sizes):
        name = f"d{index % 3}/f{index:02d}.parquet" if nested else f"f{index:02d}.parquet"
        write_parquet(
            root / name, {"x": values[start : start + size]}, row_group_size=row_group_size
        )
        start += size


class RecordingSource:
    """Wraps a source and records every batch it hands out."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.seen: list[np.ndarray] = []

    def partitions(self) -> tuple[Partition, ...]:
        partitions: tuple[Partition, ...] = self.inner.partitions()
        return partitions

    def batches(self, partition: Partition, *, max_rows: int = 262144) -> Iterator[Any]:
        for batch in self.inner.batches(partition, max_rows=max_rows):
            self.seen.append(np.array(batch))
            yield batch


class LayoutInvarianceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.values = positive_values()
        cls._directory = tempfile.TemporaryDirectory()
        base = Path(cls._directory.name)
        rng = np.random.default_rng(7)
        permuted = cls.values[rng.permutation(SIZE)]
        layouts: dict[str, tuple[np.ndarray, list[int], int, bool]] = {
            "one file one group": (cls.values, [SIZE], SIZE, False),
            "one file small groups": (cls.values, [SIZE], 7, False),
            "five files": (cls.values, [24] * 5, 10, False),
            "uneven files permuted": (permuted, [1, 50, 3, 66], 16, False),
            "descending nested": (np.sort(cls.values)[::-1].copy(), [40, 40, 40], 13, True),
            "tiny files and groups": (cls.values, [1, 2, 117], 20, True),
        }
        cls.layouts: dict[str, Path] = {}
        for index, (name, (data, sizes, group, nested)) in enumerate(layouts.items()):
            root = base / f"layout{index}"
            write_layout(root, data, sizes, group, nested)
            cls.layouts[name] = root

    @classmethod
    def tearDownClass(cls) -> None:
        cls._directory.cleanup()

    def reference(self, state_type: type) -> bytes:
        return bytes(state_type.empty().update(self.values).to_bytes())

    def check(self, state_type: type, max_rows_options: tuple[int, ...]) -> None:
        expected = self.reference(state_type)
        self.assertEqual(fold(NumpySource(self.values), state_type).to_bytes(), expected)
        for name, root in self.layouts.items():
            for max_rows in max_rows_options:
                with self.subTest(layout=name, max_rows=max_rows):
                    state = fold(ParquetSource(root, "x"), state_type, max_rows=max_rows)
                    self.assertEqual(state.to_bytes(), expected)

    def test_exponential(self) -> None:
        self.check(ExponentialState, MAX_ROWS)

    def test_normal(self) -> None:
        self.check(NormalState, MAX_ROWS)

    def test_gamma(self) -> None:
        self.check(GammaState, MAX_ROWS)

    def test_lognormal(self) -> None:
        self.check(LognormalState, MAX_ROWS)

    def test_one_row_batches_give_the_same_state_for_every_family(self) -> None:
        root = self.layouts["five files"]
        for state_type in STATES:
            with self.subTest(state=state_type.__name__):
                state = fold(ParquetSource(root, "x"), state_type, max_rows=1)
                self.assertEqual(state.to_bytes(), self.reference(state_type))

    def test_the_fingerprint_level_does_not_change_the_state(self) -> None:
        expected = self.reference(NormalState)
        for name, root in self.layouts.items():
            with self.subTest(layout=name):
                source = ParquetSource(root, "x", content_hash=True)
                self.assertEqual(fold(source, NormalState, max_rows=64).to_bytes(), expected)

    def test_partition_states_merge_to_the_same_state_in_any_order(self) -> None:
        expected = self.reference(NormalState)
        source = ParquetSource(self.layouts["uneven files permuted"], "x")
        partitions = source.partitions()
        states = [fold_partition(source, p, NormalState, max_rows=9) for p in partitions]
        rng = np.random.default_rng(11)
        for _ in range(6):
            order = rng.permutation(len(states))
            merged = NormalState.empty()
            for index in order:
                merged = merged.merge(states[int(index)])
            self.assertEqual(merged.to_bytes(), expected)
        self.assertEqual(sum(state.count for state in states), SIZE)
        self.assertEqual(sum(p.rows or 0 for p in partitions), SIZE)

    def test_arrow_inputs_agree_with_the_array_and_parquet_sources(self) -> None:
        expected = self.reference(NormalState)
        table = pa.table({"x": self.values})
        pieces = pa.Table.from_batches(table.to_batches(max_chunksize=17))
        factories: dict[str, Callable[[], Any]] = {
            "table": lambda: table,
            "chunked table": lambda: pieces,
            "batch": lambda: table.to_batches()[0],
            "reader": lambda: pa.RecordBatchReader.from_stream(pieces),
            "exporter": lambda: StreamExporter(pieces),
        }
        for name, make in factories.items():
            for max_rows in (1, 13, 100_000):
                with self.subTest(input=name, max_rows=max_rows):
                    state = fold(ArrowSource(make(), "x"), NormalState, max_rows=max_rows)
                    self.assertEqual(state.to_bytes(), expected)

    def check_scans(self, make: Callable[[str], Any]) -> None:
        expected = self.reference(NormalState)
        for name, root in self.layouts.items():
            source = make(root.as_posix() + "/**/*.parquet")
            for max_rows in MAX_ROWS:
                with self.subTest(layout=name, max_rows=max_rows):
                    state = fold(source, NormalState, max_rows=max_rows)
                    self.assertEqual(state.to_bytes(), expected)

    def test_a_polars_scan_agrees_with_every_parquet_layout(self) -> None:
        self.check_scans(lambda pattern: PolarsSource(pl.scan_parquet(pattern), "x"))

    def test_a_duckdb_scan_agrees_with_every_parquet_layout(self) -> None:
        connection = connect()
        self.check_scans(
            lambda pattern: DuckDBSource(
                connection.sql(f"select x from read_parquet({sql_path(Path(pattern))})"), "x"
            )
        )

    def check_in_memory(self, sources: dict[str, Any]) -> None:
        expected = self.reference(NormalState)
        for kind, source in sources.items():
            for max_rows in (1, 13, 100_000):
                with self.subTest(source=kind, max_rows=max_rows):
                    state = fold(source, NormalState, max_rows=max_rows)
                    self.assertEqual(state.to_bytes(), expected)

    def test_polars_frames_agree_however_they_are_chunked(self) -> None:
        single = pl.DataFrame({"x": self.values})
        pieces = [self.values[start : start + 17] for start in range(0, SIZE, 17)]
        chunked = pl.concat([pl.DataFrame({"x": piece}) for piece in pieces], rechunk=False)
        self.assertGreater(chunked.n_chunks(), 1)
        self.check_in_memory(
            {
                "frame": PolarsSource(single, "x"),
                "chunked frame": PolarsSource(chunked, "x"),
                "lazy frame": PolarsSource(single.lazy(), "x"),
                "chunked lazy frame": PolarsSource(chunked.lazy(), "x"),
            }
        )

    def test_a_duckdb_relation_agrees_with_the_array(self) -> None:
        relation = connect().from_arrow(pa.table({"x": self.values}))
        self.check_in_memory({"relation": DuckDBSource(relation, "x")})

    def test_stored_types_that_widen_exactly_give_the_same_state_as_float64(self) -> None:
        rng = np.random.default_rng(3)
        ints = rng.integers(-(2**53), 2**53 + 1, SIZE)
        small = rng.integers(-(2**31), 2**31, SIZE).astype(np.int32)
        singles = rng.standard_normal(SIZE).astype(np.float32)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, data in (("i64", ints), ("i32", small), ("f32", singles)):
                write_parquet(root / f"{name}.parquet", {"x": data}, row_group_size=25)
                widened = data.astype(np.float64)
                expected = NormalState.empty().update(widened).to_bytes()
                with self.subTest(stored=name):
                    source = ParquetSource(root / f"{name}.parquet", "x")
                    self.assertEqual(fold(source, NormalState, max_rows=11).to_bytes(), expected)
                    self.assertEqual(fold(NumpySource(data), NormalState).to_bytes(), expected)

    def test_a_refused_batch_stops_the_fold_before_it_reaches_the_state(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_parquet(root / "f0.parquet", {"x": [1.0, 2.0, 3.0]}, row_group_size=3)
            write_parquet(root / "f1.parquet", {"x": [4.0, float("nan"), 6.0]}, row_group_size=3)
            write_parquet(root / "f2.parquet", {"x": [7.0, 8.0, 9.0]}, row_group_size=3)
            source = RecordingSource(ParquetSource(root, "x"))
            with self.assertRaises(ScaleSourceError) as context:
                fold(source, ExponentialState, max_rows=2)
            self.assertIs(context.exception.code, ScaleSourceErrorCode.NAN_VALUE)
            seen = [value for batch in source.seen for value in batch.tolist()]
            self.assertEqual(seen, [1.0, 2.0, 3.0])
            clean = fold(ParquetSource(root / "f0.parquet", "x"), ExponentialState)
            self.assertEqual(clean.count, 3)

    def test_a_listed_source_with_no_values_folds_to_the_empty_state(self) -> None:
        for state_type in STATES:
            self.assertEqual(fold(ListSource([[]]), state_type), state_type.empty())


class CensoredLayoutInvarianceTests(unittest.TestCase):
    """A censored folded state depends on the ``(time, status)`` pairs, not on storage."""

    SIZE = 120

    @classmethod
    def setUpClass(cls) -> None:
        rng = np.random.default_rng(20261011)
        cls.times = rng.exponential(2.5, size=cls.SIZE)
        cls.status = np.ones(cls.SIZE, dtype=np.int64)
        cls.status[::3] = 0
        cls._directory = tempfile.TemporaryDirectory()
        base = Path(cls._directory.name)
        order = np.random.default_rng(7).permutation(cls.SIZE)
        layouts: dict[str, tuple[np.ndarray, np.ndarray, list[int], int]] = {
            "one file one group": (cls.times, cls.status, [cls.SIZE], cls.SIZE),
            "one file small groups": (cls.times, cls.status, [cls.SIZE], 7),
            "five files": (cls.times, cls.status, [24] * 5, 10),
            "uneven files permuted": (cls.times[order], cls.status[order], [1, 50, 3, 66], 16),
            "tiny files and groups": (cls.times, cls.status, [1, 2, 117], 20),
        }
        cls.layouts: dict[str, Path] = {}
        for index, (name, (times, status, sizes, group)) in enumerate(layouts.items()):
            root = base / f"censored{index}"
            start = 0
            for file_index, size in enumerate(sizes):
                write_parquet(
                    root / f"f{file_index:02d}.parquet",
                    {"x": times[start : start + size], "s": status[start : start + size]},
                    row_group_size=group,
                )
                start += size
            cls.layouts[name] = root

    @classmethod
    def tearDownClass(cls) -> None:
        cls._directory.cleanup()

    def reference(self) -> bytes:
        source = NumpySource(self.times, status=self.status)
        return bytes(fold(source, ExponentialCensoredState).to_bytes())

    def test_every_layout_gives_the_same_state(self) -> None:
        expected = self.reference()
        for name, root in self.layouts.items():
            for max_rows in MAX_ROWS:
                with self.subTest(layout=name, max_rows=max_rows):
                    state = fold(
                        ParquetSource(root, "x", status_column="s"),
                        ExponentialCensoredState,
                        max_rows=max_rows,
                    )
                    self.assertEqual(state.to_bytes(), expected)

    def test_one_row_batches_give_the_same_state(self) -> None:
        root = self.layouts["five files"]
        state = fold(
            ParquetSource(root, "x", status_column="s"),
            ExponentialCensoredState,
            max_rows=1,
        )
        self.assertEqual(state.to_bytes(), self.reference())

    def test_the_content_level_does_not_change_the_state(self) -> None:
        expected = self.reference()
        for name, root in self.layouts.items():
            with self.subTest(layout=name):
                source = ParquetSource(root, "x", status_column="s", content_hash=True)
                self.assertEqual(
                    fold(source, ExponentialCensoredState, max_rows=64).to_bytes(), expected
                )

    def test_partition_states_merge_to_the_same_state_in_any_order(self) -> None:
        expected = self.reference()
        source = ParquetSource(self.layouts["uneven files permuted"], "x", status_column="s")
        partitions = source.partitions()
        states = [
            fold_partition(source, p, ExponentialCensoredState, max_rows=9)
            for p in partitions
        ]
        rng = np.random.default_rng(11)
        for _ in range(6):
            order = rng.permutation(len(states))
            merged = ExponentialCensoredState.empty()
            for index in order:
                merged = merged.merge(states[int(index)])
            self.assertEqual(merged.to_bytes(), expected)
        self.assertEqual(sum(p.rows or 0 for p in partitions), self.SIZE)

    def test_arrow_polars_and_duckdb_agree_with_the_array_source(self) -> None:
        expected = self.reference()
        table = pa.table({"x": self.times, "s": self.status})
        frame = pl.DataFrame({"x": self.times, "s": self.status})
        relation = connect().from_arrow(table)
        sources: dict[str, Callable[[], Any]] = {
            "arrow table": lambda: ArrowSource(table, "x", status_column="s"),
            "polars frame": lambda: PolarsSource(frame, "x", status_column="s"),
            "polars lazy": lambda: PolarsSource(frame.lazy(), "x", status_column="s"),
            "duckdb relation": lambda: DuckDBSource(relation, "x", status_column="s"),
        }
        for name, make in sources.items():
            for max_rows in (1, 13, 100_000):
                with self.subTest(source=name, max_rows=max_rows):
                    state = fold(make(), ExponentialCensoredState, max_rows=max_rows)
                    self.assertEqual(state.to_bytes(), expected)

    def test_status_dtypes_that_widen_exactly_give_the_same_state(self) -> None:
        expected = self.reference()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, dtype in (("i8", np.int8), ("i32", np.int32), ("f32", np.float32)):
                path = root / f"{name}.parquet"
                write_parquet(
                    path,
                    {"x": self.times, "s": self.status.astype(dtype)},
                    row_group_size=25,
                )
                with self.subTest(stored=name):
                    source = ParquetSource(path, "x", status_column="s")
                    self.assertEqual(
                        fold(source, ExponentialCensoredState, max_rows=11).to_bytes(), expected
                    )
                    widened = NumpySource(self.times, status=self.status.astype(dtype))
                    self.assertEqual(
                        fold(widened, ExponentialCensoredState).to_bytes(), expected
                    )


if __name__ == "__main__":
    unittest.main()
