"""Helpers shared by the scale invariance property suites.

Only the byte-identical helpers live here.  ``bits`` stays module-private in
each suite on purpose: the one-pass suite compares the Wald *and* profile
confidence intervals while the multi-pass suite compares the Wald ones only,
and ``sample`` is specific to the multi-pass weibull/gumbel families.  Keeping
the divergent helpers next to their assertions preserves that difference.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from tests.unit.scale_arrow_fixtures import write_parquet
from veridist.scale._arrow import ParquetSource
from veridist.scale._fit import ScaleFitResult


def state_digest(result: ScaleFitResult) -> str:
    assert result.scale.state is not None
    return result.scale.state.digest_sha256


def write_layout(
    root: Path, values: np.ndarray, sizes: list[int], group: int | None
) -> ParquetSource:
    assert sum(sizes) == len(values)
    start = 0
    for index, size in enumerate(sizes):
        write_parquet(
            root / f"d{index % 3}" / f"f{index:02d}.parquet",
            {"x": values[start : start + size]},
            row_group_size=group,
        )
        start += size
    return ParquetSource(root, "x")
