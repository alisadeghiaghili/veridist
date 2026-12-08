"""The exact sum ``S0 = sum exp(k * w)`` of every candidate of one inference pass.

A profile-likelihood pass needs, for each parameter value ``k`` it is given, the sum of
``exp(k * w)`` over the centred observations ``w <= 0`` of the fit, and nothing else
(:mod:`veridist.scale._profile_math`). One formula serves every element and every candidate,
``numpy.exp(k * w)``, exactly as the passes of the fit evaluate it
(:class:`~veridist.scale._multi_pass.ProfileAccumulator`), so that the sum at the parameter a fit
ended on is bit for bit the one the fit recorded. The sums are exact
(:mod:`veridist.scale._accumulator`), so they depend on the multiset of the rows and the
candidates only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Final

from veridist.scale._accumulator import ExactSum
from veridist.scale._codec import decode_frame, encode_frame
from veridist.scale._kernels import float64_batch, numpy_module
from veridist.scale._multi_pass import Kernel
from veridist.scale._sources import BatchReader, Partition

POWER_SUM_TAG: Final = "scale.power_sum_accumulator"
POWER_SUM_SCHEMA_VERSION: Final = 1
MAX_POWER_SUM_CANDIDATES: Final = 255
"""A frame holds at most 255 integers, one per candidate."""


class PowerSumAccumulator:
    """The exact sum of ``exp(k * w)`` for each candidate ``k``, over some rows.

    The sums are exact (:mod:`veridist.scale._accumulator`), so they depend on the
    multiset of the rows and the candidates only, and merging is commutative and
    associative. ``count`` is the number of rows folded so far.

    Example::

        >>> import numpy as np
        >>> from veridist.scale._power_sums import PowerSumAccumulator
        >>> acc = PowerSumAccumulator(2)
        >>> acc.update(np.array([-1.0]), (0.0, 1.0))
        >>> acc.count
        1
        >>> [round(total, 6) for total in acc.totals()]
        [1.0, 0.367879]
        >>> PowerSumAccumulator.from_bytes(acc.to_bytes(), 2).to_bytes() == acc.to_bytes()
        True
    """

    __slots__ = ("count", "sums")

    def __init__(self, candidates: int) -> None:
        """An accumulator of ``candidates`` candidates, every sum starting at zero.

        :param candidates: the number of parameter values ``k`` — at most
            ``MAX_POWER_SUM_CANDIDATES`` (255), one exact sum each.
        :raises ValueError: when ``candidates`` is greater than
            ``MAX_POWER_SUM_CANDIDATES``.
        """
        if candidates > MAX_POWER_SUM_CANDIDATES:
            raise ValueError("too many candidates")
        self.count = 0
        self.sums = tuple(ExactSum() for _ in range(candidates))

    def update(self, centred: Any, parameters: tuple[float, ...]) -> None:
        """Add one batch of centred observations for every candidate in ``parameters``.

        One formula serves every element and every candidate, ``numpy.exp(k * w)``,
        exactly as the passes of the fit evaluate it
        (:class:`~veridist.scale._multi_pass.ProfileAccumulator`), so the sum at the
        parameter a fit ended on is bit for bit the one the fit recorded.

        :param centred: one-dimensional float64 array — the centred observations
            ``w`` of the batch (all at most zero).
        :param parameters: the candidate values ``k``, one per sum of this
            accumulator.
        :returns: ``None``; the exact sums and the row count are updated in place.
        """

        np = numpy_module()
        with np.errstate(all="ignore"):
            for parameter, total in zip(parameters, self.sums, strict=True):
                total.update(np.exp(parameter * centred))
        self.count += int(centred.shape[0])

    def merge(self, other: PowerSumAccumulator) -> PowerSumAccumulator:
        """A new accumulator holding the exact sums of both.

        Neither operand is changed. The result is the one an uninterrupted run over
        both batches would have made, whatever the order of the merge.

        :param other: an accumulator of the same number of candidates.
        :returns: a new accumulator: the row counts and the exact sums added.
        """

        merged = PowerSumAccumulator(len(self.sums))
        merged.count = self.count + other.count
        merged.sums = tuple(
            left.merge(right) for left, right in zip(self.sums, other.sums, strict=True)
        )
        return merged

    def to_bytes(self) -> bytes:
        """Canonical bytes: tag, schema version, the row count and each exact sum in units.

        :returns: the frame of :func:`~veridist.scale._codec.encode_frame` — one
            state has exactly one encoding, and decoding checks the checksum.
        """

        return encode_frame(
            POWER_SUM_TAG,
            POWER_SUM_SCHEMA_VERSION,
            self.count,
            tuple(total.total_units() for total in self.sums),
        )

    @classmethod
    def from_bytes(cls, data: object, candidates: int) -> PowerSumAccumulator:
        """Restore the accumulator of ``candidates`` candidates from :meth:`to_bytes` output.

        :param data: the frame bytes; ``bytearray`` is accepted.
        :param candidates: the number of candidates the frame must hold.
        :returns: the restored accumulator, bit for bit the one that was stored.
        :raises ScaleStateError: with ``STATE_BYTES_INVALID``, ``STATE_TAG_MISMATCH``
            or ``STATE_VERSION_UNSUPPORTED``, as for every state.
        """

        count, units = decode_frame(
            data,
            tag=POWER_SUM_TAG,
            version=POWER_SUM_SCHEMA_VERSION,
            integer_count=candidates,
        )
        restored = cls(candidates)
        restored.count = count
        restored.sums = tuple(ExactSum.from_units(count, value) for value in units)
        return restored

    def totals(self) -> list[float]:
        """The sum of every candidate, each rounded once.

        :returns: one binary64 value per candidate: the exact sum rounded once,
            nearest and ties to even.
        """

        return [total.total() for total in self.sums]


@dataclass(frozen=True, slots=True)
class PowerSumJob:
    """Fold a partition into the power sums of every candidate of one pass.

    The job is what a checkpoint stores and replays: its identity covers the kernel
    and the candidate parameters, so a stored sum is reused only under an equal
    key. ``kernel`` maps a validated batch to its centred observations and ``parameters``
    are the candidates; the frame holds at most ``MAX_POWER_SUM_CANDIDATES`` integers.

    Example::

        >>> import numpy as np
        >>> from veridist.scale._multi_pass import WeibullKernel
        >>> from veridist.scale._power_sums import PowerSumJob
        >>> from veridist.scale._sources import NumpySource
        >>> job = PowerSumJob(WeibullKernel(0.0), (0.0, 1.0))
        >>> source = NumpySource(np.array([1.0, 2.0]))
        >>> partition = source.partitions()[0]
        >>> restored = job.restore(job.run(source, partition, max_rows=10))
        >>> restored.count
        2
        >>> restored.totals()
        [2.0, 3.0]
        >>> job.identity().totals()
        [0.0, 0.0]
        >>> job.checkpoint_key()[:2]
        ('power_sums', 'scale.power_sum_accumulator')
    """

    kernel: Kernel
    parameters: tuple[float, ...]

    def run(self, source: BatchReader, partition: Partition, max_rows: int) -> bytes:
        """Fold ``partition`` into the sums of every candidate and return the frame bytes.

        :param source: reads the partition in validated float64 batches.
        :param partition: the partition to read.
        :param max_rows: the batch cap handed to the source.
        :returns: the canonical frame of the accumulator (see :meth:`to_bytes`).
        """
        part = PowerSumAccumulator(len(self.parameters))
        for batch in source.batches(partition, max_rows=max_rows):
            part.update(self.kernel(float64_batch(batch)), self.parameters)
        return part.to_bytes()

    def restore(self, data: bytes) -> PowerSumAccumulator:
        """The accumulator ``data`` encodes, for this job's candidates.

        :param data: the frame bytes :meth:`run` returned.
        :returns: the restored accumulator.
        :raises ScaleStateError: as for :meth:`PowerSumAccumulator.from_bytes`.
        """
        return PowerSumAccumulator.from_bytes(data, len(self.parameters))

    def identity(self) -> PowerSumAccumulator:
        """The empty accumulator: the identity of the fold (every sum zero, no rows)."""
        return PowerSumAccumulator(len(self.parameters))

    def checkpoint_key(self) -> tuple[object, ...]:
        """The job's identity: its tag, the state schema and the kernel and candidate records.

        :returns: a canonical record holding the kernel key and the hexadecimal form
            of every candidate, so a stored sum is reused only under an equal key.
        """
        return (
            "power_sums",
            POWER_SUM_TAG,
            POWER_SUM_SCHEMA_VERSION,
            *self.kernel.key(),
            tuple(parameter.hex() for parameter in self.parameters),
        )


__all__ = [
    "MAX_POWER_SUM_CANDIDATES",
    "POWER_SUM_SCHEMA_VERSION",
    "POWER_SUM_TAG",
    "PowerSumAccumulator",
    "PowerSumJob",
]
