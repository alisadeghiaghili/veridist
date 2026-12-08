"""Stdlib-only delivery contracts for chunk identity and bounded buffering.

Two primitives live here. :class:`DeliveryValidator` is the receive-side
contract: it accepts chunks whose sequence numbers and row ranges form one
contiguous, non-overlapping prefix of a single source, and fails — with the
exact failure code — on duplicates, gaps, overlaps or reordering, never
repairing silently. :class:`BoundedChunkBuffer` is the transport: a
condition-backed FIFO with a hard byte bound, where every queued chunk is a
lease whose release callback frees the byte charge exactly once.

Threading contract: the buffer and each lease are safe for concurrent use
from multiple threads (a :class:`threading.Condition` and per-lease locks
guard the state); the validator is *not* synchronized and is intended for
one delivery stream at a time.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from threading import Condition, RLock

from veridist.engine.data_source import Replayability
from veridist.engine.errors import EngineContractError, FailureCode


class AdapterKind(StrEnum):
    """Adapter categories whose declarations require no third-party import.

    Each member names a source family (``csv``, ``parquet``, ``arrow``,
    ``pandas``, ``polars``, ``dask``, ``database``). Listing a kind here
    declares only that the engine can *describe* such an adapter; it is not
    evidence that one exists or is installed.
    """

    CSV = "csv"
    PARQUET = "parquet"
    ARROW = "arrow"
    PANDAS = "pandas"
    POLARS = "polars"
    DASK = "dask"
    DATABASE = "database"


class OrderingGuarantee(StrEnum):
    """Ordering semantics declared by an adapter capability record.

    Exactly one guarantee exists: ``STABLE_ROW_OFFSETS`` — the adapter's row
    offsets are stable across passes, so range identity
    (:meth:`ChunkEnvelope.row_identity`) is partition-independent.
    """

    STABLE_ROW_OFFSETS = "stable_row_offsets"


@dataclass(frozen=True, slots=True)
class AdapterCapabilities:
    """Dependency-free declaration, not evidence that an adapter exists.

    A frozen record of what an adapter *claims*: its :class:`AdapterKind`,
    its :class:`~veridist.engine.data_source.Replayability`, its
    :class:`OrderingGuarantee` and whether its row offsets are stable. The
    engine trusts nothing from this record at runtime; it exists so callers
    can plan and reject infeasible configurations before reading data.
    """

    kind: AdapterKind
    replayability: Replayability
    ordering: OrderingGuarantee
    stable_offsets: bool


@dataclass(frozen=True, slots=True)
class ChunkEnvelope:
    """Stable sequence/offset identity and retained-byte accounting for one chunk.

    ``byte_size`` is the total memory retained while the chunk is buffered, not
    merely the serialized or payload byte length. Validation-only empty chunks
    may report zero; a :class:`BoundedChunkBuffer` rejects such leases because
    they cannot participate safely in a byte-only bound.

    :param source_id: non-empty string identifying the source the chunk came
        from.
    :param chunk_id: non-empty string identifying this chunk within the source.
    :param sequence_number: non-negative delivery position, expected to start
        at 0 and advance by one per chunk.
    :param row_start: non-negative first stable row offset of the chunk.
    :param row_stop: one-past-the-last stable row offset; may equal
        ``row_start`` (an empty chunk).
    :param byte_size: retained byte count; non-negative.
    :raises TypeError: when ``source_id`` or ``chunk_id`` is not a string.
    :raises ValueError: when ``source_id`` or ``chunk_id`` is empty,
        ``sequence_number`` or ``row_start`` is negative, ``row_stop``
        precedes ``row_start``, or ``byte_size`` is negative.

    Example::

        >>> from veridist.engine.delivery import ChunkEnvelope
        >>> envelope = ChunkEnvelope("csv", "chunk-0", 0, 0, 10, 64)
        >>> envelope.row_count
        10
        >>> envelope.row_identity(3)
        ('csv', 3)
    """

    source_id: str
    chunk_id: str
    sequence_number: int
    row_start: int
    row_stop: int
    byte_size: int

    def __post_init__(self) -> None:
        """Enforce the identity, ordering and accounting contract above."""

        if not isinstance(self.source_id, str):
            raise TypeError("source_id must be a string")
        if not isinstance(self.chunk_id, str):
            raise TypeError("chunk_id must be a string")
        if not self.source_id.strip():
            raise ValueError("source_id must be non-empty")
        if not self.chunk_id.strip():
            raise ValueError("chunk_id must be non-empty")
        if self.sequence_number < 0:
            raise ValueError("sequence_number must be non-negative")
        if self.row_start < 0:
            raise ValueError("row_start must be non-negative")
        if self.row_stop < self.row_start:
            raise ValueError("row_stop must not precede row_start")
        if self.byte_size < 0:
            raise ValueError("byte_size must be non-negative")

    @property
    def row_count(self) -> int:
        """Return the number of stable rows this envelope covers (may be zero)."""
        return self.row_stop - self.row_start

    def row_identity(self, local_index: int) -> tuple[str, int]:
        """Return partition-independent identity for a row in this envelope.

        The identity is the pair ``(source_id, global_row_offset)``: because
        row offsets are stable, the same physical row carries the same
        identity no matter how the source is partitioned or buffered.

        :param local_index: zero-based index of the row inside this chunk.
        :returns: ``(source_id, row_start + local_index)``.
        :raises IndexError: when ``local_index`` is outside
            ``[0, row_count)``.

        Example::

            >>> from veridist.engine.delivery import ChunkEnvelope
            >>> ChunkEnvelope("csv", "chunk-1", 1, 100, 110, 16).row_identity(0)
            ('csv', 100)
        """

        if local_index < 0 or local_index >= self.row_count:
            raise IndexError("local row index is outside the chunk")
        return self.source_id, self.row_start + local_index


class DeliveryContractError(EngineContractError):
    """Stable, localization-independent delivery contract failure.

    The code is one of ``SOURCE_MISMATCH``, ``DUPLICATE_CHUNK``,
    ``OUT_OF_ORDER_CHUNK``, ``MISSING_CHUNK``, ``INVALID_RETAINED_BYTES``,
    ``CHUNK_TOO_LARGE``, ``BUFFER_TIMEOUT`` or ``CANCELLED``, and the context
    carries the expected/observed facts that triggered it — never a path,
    payload or message.
    """


class DeliveryValidator:
    """Validate contiguous non-overlapping delivery without silent repair.

    The validator accepts exactly the chunks that extend one canonical
    delivery prefix of a single source: sequence numbers must arrive 0, 1,
    2, ... in order, and each chunk's ``row_start`` must equal the next
    expected row offset. Every violation raises :class:`DeliveryContractError`
    with the exact code and the expected/observed context, and *no state is
    mutated on failure* — a rejected chunk never shifts the accepted prefix.
    The validator is not thread-safe; run one validator per delivery stream.
    """

    __slots__ = (
        "_accepted_chunks",
        "_accepted_rows",
        "_next_offset",
        "_next_sequence",
        "_source_id",
    )

    def __init__(
        self,
        source_id: str,
        *,
        initial_offset: int = 0,
        initial_sequence: int = 0,
    ) -> None:
        """Start validation at the given source and delivery position.

        :param source_id: the non-empty source id every chunk must name.
        :param initial_offset: the row offset the first chunk must start at;
            non-negative. Use a non-zero value when resuming mid-source.
        :param initial_sequence: the sequence number the first chunk must
            carry; non-negative.
        :raises TypeError: when ``source_id`` is not a string.
        :raises ValueError: when ``source_id`` is empty or an initial position
            is negative.
        """

        if not isinstance(source_id, str):
            raise TypeError("source_id must be a string")
        if not source_id.strip():
            raise ValueError("source_id must be non-empty")
        if initial_offset < 0:
            raise ValueError("initial_offset must be non-negative")
        if initial_sequence < 0:
            raise ValueError("initial_sequence must be non-negative")
        self._source_id = source_id
        self._next_offset = initial_offset
        self._next_sequence = initial_sequence
        self._accepted_rows = 0
        self._accepted_chunks = 0

    @property
    def next_offset(self) -> int:
        """Return the row offset the next accepted chunk must start at."""
        return self._next_offset

    @property
    def next_sequence(self) -> int:
        """Return the sequence number the next accepted chunk must carry."""
        return self._next_sequence

    @property
    def accepted_rows(self) -> int:
        """Return the total rows covered by the accepted prefix."""
        return self._accepted_rows

    @property
    def accepted_chunks(self) -> int:
        """Return the number of chunks in the accepted prefix."""
        return self._accepted_chunks

    def accept(self, envelope: ChunkEnvelope) -> None:
        """Accept exactly the next source range or fail without state mutation.

        On success the accepted prefix advances: the next expected sequence
        becomes ``sequence_number + 1`` and the next expected offset becomes
        ``row_stop``. On any violation nothing changes, so the caller can fix
        the delivery position and retry.

        :param envelope: the chunk to validate against the current prefix.
        :raises DeliveryContractError: ``SOURCE_MISMATCH`` when the chunk
            names a different source; ``DUPLICATE_CHUNK`` when its sequence
            number is older than the next expected one; ``OUT_OF_ORDER_CHUNK``
            when the sequence number is ahead or the row range overlaps or
            precedes the prefix; ``MISSING_CHUNK`` when the row range starts
            beyond the next expected offset (a gap).

        Example::

            >>> from veridist.engine.delivery import ChunkEnvelope, DeliveryValidator
            >>> validator = DeliveryValidator("csv")
            >>> validator.accept(ChunkEnvelope("csv", "c0", 0, 0, 5, 20))
            >>> validator.accept(ChunkEnvelope("csv", "c1", 1, 5, 9, 15))
            >>> (validator.next_offset, validator.next_sequence)
            (9, 2)
            >>> try:
            ...     validator.accept(ChunkEnvelope("csv", "c2", 1, 5, 9, 15))
            ... except DeliveryContractError as exc:
            ...     print(exc.code.value)
            DUPLICATE_CHUNK
            >>> validator.next_sequence
            2
        """

        context = {
            "expected_offset": self._next_offset,
            "expected_sequence": self._next_sequence,
            "sequence_number": envelope.sequence_number,
            "row_start": envelope.row_start,
            "row_stop": envelope.row_stop,
        }
        if envelope.source_id != self._source_id:
            raise DeliveryContractError(
                FailureCode.SOURCE_MISMATCH,
                {"stage": "delivery_validation", **context},
            )
        if envelope.sequence_number < self._next_sequence:
            raise DeliveryContractError(FailureCode.DUPLICATE_CHUNK, context)
        if envelope.sequence_number > self._next_sequence:
            raise DeliveryContractError(FailureCode.OUT_OF_ORDER_CHUNK, context)
        if envelope.row_start > self._next_offset:
            raise DeliveryContractError(FailureCode.MISSING_CHUNK, context)
        if envelope.row_start < self._next_offset:
            raise DeliveryContractError(FailureCode.OUT_OF_ORDER_CHUNK, context)

        self._next_sequence += 1
        self._next_offset = envelope.row_stop
        self._accepted_rows += envelope.row_count
        self._accepted_chunks += 1

    def finish(
        self,
        *,
        expected_row_stop: int,
        expected_chunk_count: int | None = None,
    ) -> None:
        """Detect a missing terminal range that no subsequent chunk can reveal.

        Call this once the source is exhausted: it proves the accepted prefix
        covers the whole expected extent and, when given, the whole expected
        chunk count. A shortfall can never be detected later, because the
        chunk that would fill it has already been declared absent.

        :param expected_row_stop: the source's final row offset; non-negative.
        :param expected_chunk_count: optional exact number of chunks; when
            given, must match the accepted count.
        :raises ValueError: when an expectation is negative.
        :raises DeliveryContractError: ``MISSING_CHUNK`` when fewer chunks
            than expected were accepted or the offset falls short of the
            expected stop; ``OUT_OF_ORDER_CHUNK`` when more chunks were
            accepted than expected or the offset overshoots the expected stop.

        Example::

            >>> from veridist.engine.delivery import ChunkEnvelope, DeliveryValidator
            >>> validator = DeliveryValidator("csv")
            >>> validator.accept(ChunkEnvelope("csv", "c0", 0, 0, 5, 20))
            >>> validator.finish(expected_row_stop=5, expected_chunk_count=1)
            >>> try:
            ...     validator.finish(expected_row_stop=9)
            ... except DeliveryContractError as exc:
            ...     print(exc.code.value)
            MISSING_CHUNK
        """

        if expected_row_stop < 0:
            raise ValueError("expected_row_stop must be non-negative")
        if expected_chunk_count is not None and expected_chunk_count < 0:
            raise ValueError("expected_chunk_count must be non-negative")
        if expected_chunk_count is not None and self._next_sequence < expected_chunk_count:
            raise DeliveryContractError(
                FailureCode.MISSING_CHUNK,
                {
                    "expected_sequence": self._next_sequence,
                    "expected_chunk_count": expected_chunk_count,
                },
            )
        if expected_chunk_count is not None and self._next_sequence > expected_chunk_count:
            raise DeliveryContractError(
                FailureCode.OUT_OF_ORDER_CHUNK,
                {
                    "expected_sequence": expected_chunk_count,
                    "sequence_number": self._next_sequence,
                },
            )
        if self._next_offset < expected_row_stop:
            raise DeliveryContractError(
                FailureCode.MISSING_CHUNK,
                {
                    "expected_offset": self._next_offset,
                    "expected_row_stop": expected_row_stop,
                },
            )
        if self._next_offset > expected_row_stop:
            raise DeliveryContractError(
                FailureCode.OUT_OF_ORDER_CHUNK,
                {
                    "expected_offset": expected_row_stop,
                    "row_stop": self._next_offset,
                },
            )


class BufferedChunk:
    """A payload lease whose release callback is safe to call more than once.

    Wraps a :class:`ChunkEnvelope` and its payload with an at-most-once
    release contract: :meth:`release` runs the release callback (if any)
    exactly once, no matter how many threads call it, and the
    :attr:`released` flag is observable under the same lock. The lease is
    what :class:`BoundedChunkBuffer` charges bytes to and frees them from.
    """

    __slots__ = ("_release_callback", "_release_lock", "_released", "envelope", "payload")

    def __init__(
        self,
        *,
        envelope: ChunkEnvelope,
        payload: object,
        release_callback: Callable[[], None] | None = None,
    ) -> None:
        """Bind an envelope, a payload and an optional caller release callback.

        :param envelope: the chunk's identity and byte accounting.
        :param payload: the buffered data; any object, never inspected here.
        :param release_callback: optional zero-argument callback invoked
            exactly once on the first :meth:`release`.
        """

        self.envelope = envelope
        self.payload = payload
        self._release_callback = release_callback
        self._release_lock = RLock()
        self._released = False

    @property
    def released(self) -> bool:
        """Return whether the lease has been released (lock-protected)."""
        with self._release_lock:
            return self._released

    def release(self) -> None:
        """Release the lease, running the composed callback at most once.

        Idempotent and thread-safe: concurrent callers race on one flag, the
        winner runs the callback (outside the internal lock, so a slow
        callback cannot block the buffer), and every later call returns
        immediately.

        Example::

            >>> from veridist.engine.delivery import BufferedChunk, ChunkEnvelope
            >>> calls = []
            >>> chunk = BufferedChunk(
            ...     envelope=ChunkEnvelope("csv", "c0", 0, 0, 1, 8),
            ...     payload=None,
            ...     release_callback=lambda: calls.append("released"),
            ... )
            >>> chunk.release()
            >>> chunk.release()
            >>> calls
            ['released']
        """

        callback: Callable[[], None] | None
        with self._release_lock:
            if self._released:
                return
            self._released = True
            callback = self._release_callback
        if callback is not None:
            callback()

    def _compose_release_callback(self, callback: Callable[[], None]) -> None:
        """Append buffer cleanup before any caller cleanup callback.

        This private operation runs only while the buffer owns the chunk. The
        accounting callback is first so a caller callback failure cannot strand
        capacity or block another producer.

        :param callback: the buffer-side cleanup to run first.
        :raises RuntimeError: when the chunk was already released.
        """

        with self._release_lock:
            if self._released:
                raise RuntimeError("cannot buffer an already released chunk")
            previous = self._release_callback

            def composed() -> None:
                """Run the buffer cleanup first, then any earlier caller callback."""

                callback()
                if previous is not None:
                    previous()

            self._release_callback = composed


@dataclass(frozen=True, slots=True)
class BufferObservation:
    """Historical byte-bound and backpressure facts owned by a chunk buffer.

    An immutable audit record: the declared budgets (``chunk_bytes``,
    ``max_inflight_bytes``) and the observed peaks
    (``peak_inflight_bytes``, ``largest_retained_chunk_bytes``) plus
    ``backpressure_event_count``. The constructor enforces that the peaks
    never exceeded the declared bounds, so an observation is proof the bound
    held.

    :raises TypeError: when any counter is not a built-in integer (``bool``
        is rejected).
    :raises ValueError: when a budget is non-positive, ``max_inflight_bytes``
        cannot cover one ``chunk_bytes`` chunk, a peak is negative, or a peak
        exceeds its declared bound.

    Example::

        >>> from veridist.engine.delivery import BufferObservation
        >>> BufferObservation(
        ...     chunk_bytes=10,
        ...     max_inflight_bytes=30,
        ...     peak_inflight_bytes=25,
        ...     largest_retained_chunk_bytes=10,
        ...     backpressure_event_count=1,
        ... ).peak_inflight_bytes
        25
    """

    chunk_bytes: int
    max_inflight_bytes: int
    peak_inflight_bytes: int
    largest_retained_chunk_bytes: int
    backpressure_event_count: int

    def __post_init__(self) -> None:
        """Enforce the positive-budget, non-negative-peak, bound-respect contract."""

        values = (
            self.chunk_bytes,
            self.max_inflight_bytes,
            self.peak_inflight_bytes,
            self.largest_retained_chunk_bytes,
            self.backpressure_event_count,
        )
        if any(isinstance(value, bool) or not isinstance(value, int) for value in values):
            raise TypeError("buffer observation counters must be integers")
        if self.chunk_bytes <= 0 or self.max_inflight_bytes <= 0:
            raise ValueError("buffer byte budgets must be positive")
        if self.max_inflight_bytes < self.chunk_bytes:
            raise ValueError("max_inflight_bytes must cover one allowed chunk")
        if min(
            self.peak_inflight_bytes,
            self.largest_retained_chunk_bytes,
            self.backpressure_event_count,
        ) < 0:
            raise ValueError("buffer observations must be non-negative")
        if self.peak_inflight_bytes > self.max_inflight_bytes:
            raise ValueError("peak inflight bytes exceeded the declared bound")
        if self.largest_retained_chunk_bytes > self.chunk_bytes:
            raise ValueError("largest retained chunk exceeded the declared bound")


class BoundedChunkBuffer:
    """Condition-backed FIFO with hard byte bounds and explicit cancellation.

    Guarantees: the sum of retained ``byte_size`` charges never exceeds
    ``max_inflight_bytes`` — a :meth:`put` that would exceed it blocks (or
    fails on timeout), and a chunk larger than ``chunk_bytes`` is refused
    with ``CHUNK_TOO_LARGE`` before it can be charged. Every queued chunk is
    a lease: its byte charge is freed exactly once when the lease is
    released, and :meth:`get` hands the lease to the consumer while keeping
    the charge until release. :meth:`cancel` is idempotent, wakes every
    waiter with ``CANCELLED``, and releases all queued leases.

    Threading contract: all public methods and properties are safe under
    concurrent multi-producer/multi-consumer use; waiting is done on one
    :class:`threading.Condition` with ``notify_all``. A single-threaded
    caller that never releases an earlier lease before its next ``put`` can
    deadlock itself; pass a finite ``timeout`` when that ordering is not
    guaranteed.
    """

    def __init__(self, *, chunk_bytes: int, max_inflight_bytes: int) -> None:
        """Create an empty buffer with the declared byte budgets.

        :param chunk_bytes: the maximum retained bytes of a single chunk;
            positive.
        :param max_inflight_bytes: the hard bound on total retained bytes; at
            least ``chunk_bytes`` so one allowed chunk always fits.
        :raises TypeError: when either budget is not a built-in integer
            (``bool`` is rejected).
        :raises ValueError: when ``chunk_bytes`` is non-positive or
            ``max_inflight_bytes`` is smaller than ``chunk_bytes``.
        """

        if (
            isinstance(chunk_bytes, bool)
            or not isinstance(chunk_bytes, int)
            or isinstance(max_inflight_bytes, bool)
            or not isinstance(max_inflight_bytes, int)
        ):
            raise TypeError("buffer byte budgets must be integers")
        if chunk_bytes <= 0:
            raise ValueError("chunk_bytes must be positive")
        if max_inflight_bytes < chunk_bytes:
            raise ValueError("max_inflight_bytes must be at least chunk_bytes")
        self.chunk_bytes = chunk_bytes
        self.max_inflight_bytes = max_inflight_bytes
        self._condition = Condition()
        self._queue: deque[BufferedChunk] = deque()
        self._inflight_bytes = 0
        self._peak_inflight_bytes = 0
        self._largest_retained_chunk_bytes = 0
        self._backpressure_event_count = 0
        self._waiting_producers = 0
        self._cancelled = False

    @property
    def inflight_bytes(self) -> int:
        """Return the currently retained byte charge (lock-protected snapshot)."""
        with self._condition:
            return self._inflight_bytes

    @property
    def peak_inflight_bytes(self) -> int:
        """Return the highest retained byte charge ever reached."""
        with self._condition:
            return self._peak_inflight_bytes

    @property
    def observation(self) -> BufferObservation:
        """Return an immutable snapshot whose peaks survive queue draining.

        :returns: a :class:`BufferObservation` of the declared budgets and
            observed peaks, captured atomically under the lock.
        """

        with self._condition:
            return BufferObservation(
                chunk_bytes=self.chunk_bytes,
                max_inflight_bytes=self.max_inflight_bytes,
                peak_inflight_bytes=self._peak_inflight_bytes,
                largest_retained_chunk_bytes=self._largest_retained_chunk_bytes,
                backpressure_event_count=self._backpressure_event_count,
            )

    @property
    def queued_chunks(self) -> int:
        """Return the number of leases currently queued."""
        with self._condition:
            return len(self._queue)

    @property
    def waiting_producers(self) -> int:
        """Return the number of producers currently blocked in :meth:`put`."""
        with self._condition:
            return self._waiting_producers

    @property
    def cancelled(self) -> bool:
        """Return whether :meth:`cancel` has been called."""
        with self._condition:
            return self._cancelled

    def _raise_if_cancelled(self) -> None:
        """Raise ``CANCELLED`` when the buffer has been cancelled (caller holds the lock)."""

        if self._cancelled:
            raise DeliveryContractError(FailureCode.CANCELLED, {})

    def put(self, item: BufferedChunk, *, timeout: float | None = None) -> None:
        """Queue an item, blocking while its bytes would exceed the hard bound.

        ``timeout=None`` waits without a deadline. In a single-threaded
        caller that never releases an earlier lease before calling ``put``
        again, nothing will ever free the capacity this call is waiting for,
        so it blocks forever; pass a finite ``timeout`` whenever that
        ordering is not guaranteed.

        The byte charge is composed into the lease's release callback before
        the item is queued, so the charge is freed exactly once no matter how
        many times the lease is released.

        :param item: the lease to queue; must not already be released, and
            its envelope must report ``0 < byte_size <= chunk_bytes``.
        :param timeout: optional seconds to wait for capacity; ``None`` waits
            without a deadline.
        :raises DeliveryContractError: ``INVALID_RETAINED_BYTES`` when the
            envelope's ``byte_size`` is <= 0; ``CHUNK_TOO_LARGE`` when it
            exceeds ``chunk_bytes``; ``BUFFER_TIMEOUT`` when the deadline
            elapses while waiting; ``CANCELLED`` when the buffer is (or
            becomes) cancelled.
        :raises RuntimeError: when the item was already released.

        Example::

            >>> from veridist.engine.delivery import (
            ...     BoundedChunkBuffer,
            ...     BufferedChunk,
            ...     ChunkEnvelope,
            ...     DeliveryContractError,
            ... )
            >>> buffer = BoundedChunkBuffer(chunk_bytes=100, max_inflight_bytes=100)
            >>> chunk = BufferedChunk(
            ...     envelope=ChunkEnvelope("csv", "c0", 0, 0, 4, 100), payload=None
            ... )
            >>> buffer.put(chunk)
            >>> buffer.inflight_bytes
            100
            >>> full = BufferedChunk(
            ...     envelope=ChunkEnvelope("csv", "c1", 1, 4, 8, 1), payload=None
            ... )
            >>> try:
            ...     buffer.put(full, timeout=0)
            ... except DeliveryContractError as exc:
            ...     print(exc.code.value)
            BUFFER_TIMEOUT
            >>> buffer.get().release()
            >>> buffer.inflight_bytes
            0
        """

        byte_size = item.envelope.byte_size
        if byte_size <= 0:
            raise DeliveryContractError(
                FailureCode.INVALID_RETAINED_BYTES,
                {"byte_size": byte_size},
            )
        if byte_size > self.chunk_bytes:
            raise DeliveryContractError(
                FailureCode.CHUNK_TOO_LARGE,
                {"byte_size": byte_size, "chunk_bytes": self.chunk_bytes},
            )
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._condition:
            self._raise_if_cancelled()
            counted_backpressure = False
            while self._inflight_bytes + byte_size > self.max_inflight_bytes:
                if not counted_backpressure:
                    self._backpressure_event_count += 1
                    counted_backpressure = True
                self._waiting_producers += 1
                try:
                    remaining = None if deadline is None else deadline - time.monotonic()
                    if remaining is not None and remaining <= 0:
                        raise DeliveryContractError(
                            FailureCode.BUFFER_TIMEOUT,
                            {"operation": "put"},
                        )
                    self._condition.wait(remaining)
                finally:
                    self._waiting_producers -= 1
                self._raise_if_cancelled()
            with item._release_lock:
                if item._released:
                    raise RuntimeError("cannot buffer an already released chunk")
                item._compose_release_callback(lambda: self._release(item.envelope.byte_size))
                self._queue.append(item)
                self._inflight_bytes += byte_size
                self._peak_inflight_bytes = max(self._peak_inflight_bytes, self._inflight_bytes)
                self._largest_retained_chunk_bytes = max(
                    self._largest_retained_chunk_bytes,
                    byte_size,
                )
            self._condition.notify_all()

    def _release(self, byte_size: int) -> None:
        """Release a transferred queue lease exactly once through BufferedChunk.

        Frees the byte charge under the buffer lock and wakes waiting
        producers and consumers.

        :param byte_size: the charge to free.
        :raises RuntimeError: on accounting underflow (the charge exceeds the
            inflight total), which would mean a lease was released twice
            through a path that bypassed the at-most-once contract.
        """

        with self._condition:
            if byte_size > self._inflight_bytes:
                raise RuntimeError("buffer inflight byte accounting underflow")
            self._inflight_bytes -= byte_size
            self._condition.notify_all()

    def read_and_put(
        self,
        read_next: Callable[[], BufferedChunk],
        *,
        timeout: float | None = None,
    ) -> None:
        """Read only while active, releasing a read item rejected by the buffer.

        Guards the common producer loop: when the buffer is cancelled the
        read never happens; when ``read_next`` produced an item that the
        buffer then rejects (timeout, cancellation, oversized lease), that
        item is released before the error propagates, so a rejected read
        never strands capacity or leaks a lease.

        :param read_next: zero-argument callable producing the next lease.
        :param timeout: optional seconds forwarded to :meth:`put`.
        :raises DeliveryContractError: whatever :meth:`put` or the
            cancellation check raises.

        Example::

            >>> from veridist.engine.delivery import (
            ...     BoundedChunkBuffer,
            ...     BufferedChunk,
            ...     ChunkEnvelope,
            ... )
            >>> buffer = BoundedChunkBuffer(chunk_bytes=100, max_inflight_bytes=100)
            >>> produced = [
            ...     BufferedChunk(envelope=ChunkEnvelope("csv", "c0", 0, 0, 1, 10), payload=None)
            ... ]
            >>> buffer.read_and_put(lambda: produced.pop())
            >>> buffer.queued_chunks
            1
        """

        with self._condition:
            self._raise_if_cancelled()
        item = read_next()
        try:
            self.put(item, timeout=timeout)
        except BaseException:
            item.release()
            raise

    def get(self, *, timeout: float | None = None) -> BufferedChunk:
        """Return the oldest item while retaining its charge until release.

        FIFO: the chunk queued longest is returned first. The byte charge
        stays with the returned lease — :attr:`inflight_bytes` still counts
        it — until the consumer calls :meth:`BufferedChunk.release`, so a
        consumer that holds a chunk keeps paying for it.

        :param timeout: optional seconds to wait for an item; ``None`` waits
            without a deadline.
        :returns: the oldest queued lease, still charged.
        :raises DeliveryContractError: ``BUFFER_TIMEOUT`` when the deadline
            elapses with an empty queue; ``CANCELLED`` when the buffer is (or
            becomes) cancelled.

        Example::

            >>> from veridist.engine.delivery import (
            ...     BoundedChunkBuffer,
            ...     BufferedChunk,
            ...     ChunkEnvelope,
            ...     DeliveryContractError,
            ... )
            >>> buffer = BoundedChunkBuffer(chunk_bytes=100, max_inflight_bytes=100)
            >>> try:
            ...     buffer.get(timeout=0)
            ... except DeliveryContractError as exc:
            ...     print(exc.code.value)
            BUFFER_TIMEOUT
            >>> chunk = BufferedChunk(
            ...     envelope=ChunkEnvelope("csv", "c0", 0, 0, 2, 40), payload=None
            ... )
            >>> buffer.put(chunk)
            >>> taken = buffer.get()
            >>> taken is chunk
            True
            >>> buffer.inflight_bytes
            40
            >>> taken.release()
            >>> buffer.inflight_bytes
            0
        """

        deadline = None if timeout is None else time.monotonic() + timeout
        with self._condition:
            while not self._queue:
                self._raise_if_cancelled()
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    raise DeliveryContractError(
                        FailureCode.BUFFER_TIMEOUT,
                        {"operation": "get"},
                    )
                self._condition.wait(remaining)
            item = self._queue.popleft()
            self._condition.notify_all()
            return item

    def cancel(self) -> None:
        """Wake waiters and release every resource still owned by the queue.

        Idempotent: the first call flips the cancelled flag, empties the
        queue and wakes all waiters; later calls return immediately. Queued
        leases are released *after* the lock is dropped (so a slow release
        callback cannot deadlock the buffer), and the first release error —
        if any — is re-raised after every lease has been attempted.
        Subsequent :meth:`put`/:meth:`get` calls fail with ``CANCELLED``.

        Example::

            >>> from veridist.engine.delivery import (
            ...     BoundedChunkBuffer,
            ...     BufferedChunk,
            ...     ChunkEnvelope,
            ... )
            >>> buffer = BoundedChunkBuffer(chunk_bytes=100, max_inflight_bytes=100)
            >>> queued = BufferedChunk(
            ...     envelope=ChunkEnvelope("csv", "c0", 0, 0, 1, 10), payload=None
            ... )
            >>> buffer.put(queued)
            >>> buffer.cancel()
            >>> (buffer.cancelled, buffer.queued_chunks, queued.released)
            (True, 0, True)
        """

        with self._condition:
            if self._cancelled:
                return
            self._cancelled = True
            queued = tuple(self._queue)
            self._queue.clear()
            self._condition.notify_all()
        first_error: BaseException | None = None
        for item in queued:
            try:
                item.release()
            except BaseException as error:
                if first_error is None:
                    first_error = error
        if first_error is not None:
            raise first_error


__all__ = [
    "AdapterCapabilities",
    "AdapterKind",
    "BoundedChunkBuffer",
    "BufferObservation",
    "BufferedChunk",
    "ChunkEnvelope",
    "DeliveryContractError",
    "DeliveryValidator",
    "OrderingGuarantee",
]