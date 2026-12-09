"""Small public stream-source contracts shared by streaming operations.

Two acquisition shapes exist: a :class:`StreamSource` protocol whose
``iter_chunks`` acquires one sequential chunk iterator, and the concrete
:class:`IterableDataSource` adapter that wraps caller-owned iterables or
factory callables under an explicit replayability declaration. The exact
guarantees: a ``SINGLE_PASS`` source is acquired at most once across threads
(a second acquisition raises ``PASS_BUDGET_EXCEEDED``); a ``REPLAYABLE``
source is acquired only through an explicit zero-argument factory, so
replayability is never inferred from a container; and a ``CHECKPOINT_REPLAYABLE``
declaration is refused at construction, because an in-memory iterable cannot
honor checkpoint resume.

Example::

    >>> from veridist.engine.data_source import DataSourceMetadata, Replayability
    >>> from veridist.engine.streaming import IterableDataSource, iter_stream
    >>> metadata = DataSourceMetadata(
    ...     "csv", "v1", "1", Replayability.SINGLE_PASS, source_hash="abc123"
    ... )
    >>> list(iter_stream(IterableDataSource([b"row"], metadata)))
    [b'row']
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from threading import Lock
from typing import Generic, Protocol, TypeVar, cast

from veridist.engine.data_source import DataSourceMetadata, Replayability
from veridist.engine.errors import EngineContractError, FailureCode

T = TypeVar("T")
T_co = TypeVar("T_co", covariant=True)


class StreamSourceError(EngineContractError):
    """Typed failure raised when a stream cannot honor its declared passes.

    Carries the stable engine failure code — in practice ``PASS_BUDGET_EXCEEDED``
    for a second acquisition of a single-pass source, or ``CHECKPOINT_REQUIRED``
    when a checkpoint-replayable declaration meets an in-memory iterable — so
    callers can branch on the code without matching messages.
    """


class StreamSource(Protocol[T_co]):
    """A metadata-declared sequential stream of chunks.

    The protocol is structural: any object exposing a ``metadata`` property
    and an ``iter_chunks`` method satisfies it. Implementations own their
    acquisition semantics; the protocol itself performs no synchronization.
    """

    @property
    def metadata(self) -> DataSourceMetadata:
        """Return immutable source identity and replayability facts."""

    def iter_chunks(self) -> Iterator[T_co]:
        """Acquire one sequential chunk iterator."""


class IterableDataSource(Generic[T]):
    """Adapt caller-owned chunks with explicit one-pass/replayability semantics.

    A single-pass source receives one iterable and may be acquired once. A
    replayable declaration requires a zero-argument iterator factory, so this
    library never infers replayability from a container.

    Acquisition is thread-safe: when several threads race to acquire a
    single-pass source, exactly one receives the iterator and the others get
    ``PASS_BUDGET_EXCEEDED``. The returned iterator itself is not synchronized.

    :param chunks: for ``SINGLE_PASS`` an ``Iterable[T]`` (a callable is
        refused); for ``REPLAYABLE`` a zero-argument callable returning an
        ``Iterator[T]`` (a bare iterable is refused).
    :param metadata: the source's declared metadata; must be exactly a
        :class:`~veridist.engine.data_source.DataSourceMetadata`.
    :raises TypeError: when ``metadata`` is not a ``DataSourceMetadata``; when
        a single-pass source is given a callable or a non-iterable; when a
        replayable factory returns a non-iterator (at acquisition time).
    :raises StreamSourceError: ``CHECKPOINT_REQUIRED`` when the metadata
        declares ``CHECKPOINT_REPLAYABLE``; ``PASS_BUDGET_EXCEEDED`` on a
        second acquisition of a single-pass source.
    :raises ValueError: when a replayable source is given a non-callable.

    Example::

        >>> from veridist.engine.data_source import DataSourceMetadata, Replayability
        >>> from veridist.engine.streaming import IterableDataSource, StreamSourceError
        >>> single = DataSourceMetadata(
        ...     "csv", "v1", "1", Replayability.SINGLE_PASS, source_hash="abc123"
        ... )
        >>> stream = IterableDataSource([b"a", b"b"], single)
        >>> list(stream.iter_chunks())
        [b'a', b'b']
        >>> try:
        ...     stream.iter_chunks()
        ... except StreamSourceError as exc:
        ...     print(exc.code.value)
        PASS_BUDGET_EXCEEDED
        >>> replayable = DataSourceMetadata(
        ...     "csv", "v1", "1", Replayability.REPLAYABLE, redaction_reason="hidden"
        ... )
        >>> replay = IterableDataSource(lambda: iter([b"x", b"y"]), replayable)
        >>> list(replay.iter_chunks()) == list(replay.iter_chunks())
        True
    """

    __slots__ = ("_acquired", "_factory", "_iterable", "_lock", "metadata")

    def __init__(
        self,
        chunks: Iterable[T] | Callable[[], Iterator[T]],
        metadata: DataSourceMetadata,
    ) -> None:
        """Bind the chunks to the immutable replayability declaration.

        The full parameter and failure contract is on the class docstring;
        construction performs no I/O and acquires nothing.
        """

        if type(metadata) is not DataSourceMetadata:
            raise TypeError("metadata must be DataSourceMetadata")
        if metadata.replayability is Replayability.CHECKPOINT_REPLAYABLE:
            raise StreamSourceError(
                FailureCode.CHECKPOINT_REQUIRED,
                {
                    "replayability": metadata.replayability.value,
                    "operation": "iterable_data_source",
                },
            )
        if metadata.replayability is Replayability.SINGLE_PASS:
            if callable(chunks):
                raise TypeError("single-pass sources require an iterable, not an iterator factory")
            if not isinstance(chunks, Iterable):
                raise TypeError("chunks must be an iterable")
            self._iterable: Iterable[T] | None = chunks
            self._factory: Callable[[], Iterator[T]] | None = None
        else:
            if not callable(chunks):
                raise ValueError("replayable sources require an explicit iterator factory")
            self._iterable = None
            self._factory = chunks
        self.metadata = metadata
        self._acquired = 0
        self._lock = Lock()

    def iter_chunks(self) -> Iterator[T]:
        """Acquire chunks according to the immutable replayability declaration.

        Single-pass: the acquisition counter is checked and incremented under
        the lock, so a second acquisition fails before any chunk is produced;
        the returned iterator is ``iter(self._iterable)``. Replayable: the
        factory is called first (so a failing factory never consumes an
        acquisition) and its result is required to be a genuine iterator.

        :returns: a fresh sequential iterator over the chunks.
        :raises StreamSourceError: ``PASS_BUDGET_EXCEEDED`` on a second
            acquisition of a single-pass source.
        :raises TypeError: when a replayable factory returns a non-iterator.
        """

        if self.metadata.replayability is Replayability.SINGLE_PASS:
            with self._lock:
                if self._acquired:
                    raise StreamSourceError(
                        FailureCode.PASS_BUDGET_EXCEEDED,
                        {"max_passes": 1, "attempted_pass": self._acquired + 1},
                    )
                self._acquired += 1
            assert self._iterable is not None
            return iter(self._iterable)
        assert self._factory is not None
        iterator = self._factory()
        if not isinstance(iterator, Iterator):
            raise TypeError("stream factory must return an iterator")
        with self._lock:
            self._acquired += 1
        return iterator


def iter_stream(source: StreamSource[T] | Iterable[T]) -> Iterator[T]:
    """Acquire one stream while preserving legacy iterable compatibility.

    A ``StreamSource`` (any object with a callable ``iter_chunks``) is
    acquired through its protocol method; anything else that is merely
    iterable is adapted with ``iter(source)``, so plain iterables keep working
    unchanged.

    :param source: a :class:`StreamSource`, a :class:`IterableDataSource`, or
        a plain ``Iterable[T]``.
    :returns: one sequential chunk iterator; acquisition semantics are the
        source's own.
    :raises TypeError: when ``source`` is neither a stream source nor an
        iterable.

    Example::

        >>> from veridist.engine.streaming import iter_stream
        >>> list(iter_stream([1, 2, 3]))
        [1, 2, 3]
    """

    open_chunks = getattr(source, "iter_chunks", None)
    if callable(open_chunks):
        return cast(Iterator[T], open_chunks())
    if not isinstance(source, Iterable):
        raise TypeError("source must be a StreamSource or iterable")
    return iter(source)


__all__ = ["IterableDataSource", "StreamSource", "StreamSourceError", "iter_stream"]