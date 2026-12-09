"""Executors: reading the partitions of a pass serially, on threads or on processes.

``fit(..., executor=...)`` takes ``None`` (the default), ``"serial"``, ``SerialExecutor()``,
``ThreadExecutor(workers=n)`` or ``ProcessExecutor(workers=n)``. Every data pass of the fit
(the single pass of a one-pass family, every planned pass of a multi-pass one) is split into
one task per partition (:mod:`veridist.scale._tasks`). Workers fold their partition into an
exact state and return its canonical bytes; the parent merges each state into one running
value as the bytes arrive, in completion order, and drops it. Merging is exact (the sums are
integers, and the canonical bytes encode the exact totals, not how they were accumulated), so
the estimate, the state bytes and the state digest are identical for every executor, every
number of workers, every arrival order and every shape of merge. The memory of a pass is
therefore the running value, the state of the partition being merged and the tasks in flight
(below): it does not grow with the number of partitions.

``None`` asks for nothing: the partitions are read one after the other as before the option
existed, a failed read is not repeated and no execution record is made. The other executors
record what they did in ``ScaleProvenance.execution``, and a partition whose read fails with
a transient input or output error is read again, a bounded number of times
(:mod:`veridist.scale._tasks`).

Downgrade. A pass is read serially, never silently, when the request cannot be honoured:
the source says why (``parallel_obstacle`` of :mod:`veridist.scale._sources`: Arrow streams,
Polars plans, DuckDB relations, data held in memory for worker processes), it has fewer than
two partitions, or it is the first pass of a spooled fit, which writes the spool one
partition at a time in canonical order. The record of that pass holds the reason, a
:class:`~veridist.scale._sources.DowngradeReason`. Later passes of a spooled fit read the
spool's files, in parallel when the executor allows, each read checked against the digests
as before.

In flight. At most ``IN_FLIGHT_PER_WORKER`` tasks per worker are submitted and not yet
merged: the next task is submitted when one returns, in canonical order. A result that has
not been merged yet is therefore always one of a constant number, whatever the number of
partitions.

Workers. The number of workers is the request, capped by ``MAX_WORKERS``, by the number of
cores (``os.cpu_count()``) and by the number of partitions. The pool is created when the first
pass that runs in parallel starts, is used by every later pass of the fit and is shut down
when the fit ends, however it ends: nothing is left running. A process pool starts its workers
with the ``spawn`` method on every platform: ``fork`` is unsafe in a process that has started
threads (Arrow, Polars and DuckDB all do), and a forkserver would leave a helper process behind
that outlives the fit. A spawned worker imports its modules once, when the pool starts
(:func:`~veridist.scale._tasks.initialize_worker`). A script that starts a process pool on a
platform that spawns must be guarded by ``if __name__ == "__main__":``.

Failures. A task that fails raises in the parent as the error it raised in the worker, the
typed ``ScaleSourceError`` or ``ScaleStateError`` of the serial path included. When several
partitions fail, the error of the one first in canonical order is raised, as it would be
serially: partitions after it are cancelled, those before it are waited for. A
``KeyboardInterrupt`` (or any other exception that is not an ``Exception``) cancels the
tasks that have not started and ends the fit; the pool is shut down after the tasks in
progress return.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import (
    FIRST_COMPLETED,
    Future,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    wait,
)
from concurrent.futures import Executor as PoolExecutor
from dataclasses import dataclass, field
from multiprocessing import get_context
from types import TracebackType
from typing import Any, ClassVar, Final

from veridist.engine.provenance import (
    ScaleCheckpointProvenance,
    ScaleExecutionPassProvenance,
    ScaleExecutionProvenance,
)
from veridist.scale._checkpoint import CheckpointRun
from veridist.scale._sources import (
    BatchReader,
    DowngradeReason,
    ExecutorKind,
    Partition,
    Source,
    is_retryable,
    parallel_obstacle,
)
from veridist.scale._tasks import (
    MAX_PARTITION_RETRIES,
    Job,
    PartitionTask,
    TaskOutcome,
    initialize_worker,
    run_partition_task,
)

MAX_WORKERS: Final = 64
"""The most workers a pool has, whatever is requested."""

WAIT_SLICE_SECONDS: Final = 0.5
"""How long the parent waits for results before it looks again; also how soon an interrupt
is noticed on a platform where a wait without a timeout cannot be interrupted."""

IN_FLIGHT_PER_WORKER: Final = 2
"""How many tasks per worker are submitted and not yet merged at any time."""

START_METHOD: Final = "spawn"
"""How worker processes are started, on every platform."""

THREAD_NAME_PREFIX: Final = "veridist-scale"

NUMPY_MODULE: Final = "numpy"

PoolFactory = Callable[[int, tuple[str, ...]], PoolExecutor]
"""Makes a pool of the given number of workers; the modules are what a process worker imports.

Only tests give an executor a factory of their own."""


def make_thread_pool(workers: int, modules: tuple[str, ...]) -> PoolExecutor:
    """A pool of ``workers`` threads (they share this process's modules).

    ``modules`` is ignored: a thread is already in the process, so there is nothing to
    import. The threads are named ``veridist-scale*`` so a thread dump tells them apart.
    """

    return ThreadPoolExecutor(max_workers=workers, thread_name_prefix=THREAD_NAME_PREFIX)


def make_process_pool(workers: int, modules: tuple[str, ...]) -> PoolExecutor:
    """A pool of ``workers`` spawned processes that import ``modules`` as they start.

    Each worker runs :func:`~veridist.scale._tasks.initialize_worker` with ``modules``
    (numpy, and the reader's library when the source needs one) before its first task, so
    the import cost is paid when the pool starts and not inside a task. The start method is
    ``spawn`` on every platform (see the module documentation).
    """

    return ProcessPoolExecutor(
        max_workers=workers,
        mp_context=get_context(START_METHOD),
        initializer=initialize_worker,
        initargs=(modules,),
    )


def available_cpus() -> int:
    """The number of cores of the host (at least one).

    ``os.cpu_count()`` returns ``None`` when it cannot be determined; that is one core, so
    a pool is always at least size one.
    """

    return os.cpu_count() or 1


def _check_workers(workers: object) -> None:
    """Validate an executor's ``workers`` field.

    ``TypeError`` for anything that is not a built-in integer, ``ValueError`` for one below
    one.
    """

    if type(workers) is not int:
        raise TypeError("workers must be a built-in integer")
    if workers < 1:
        raise ValueError("workers must be at least 1")


def _check_factory(factory: object) -> None:
    """Validate an executor's ``pool_factory`` field.

    ``None`` (the default) and any callable are accepted; ``TypeError`` for anything else.
    The factory is a test hook and is not part of the contract.
    """

    if factory is not None and not callable(factory):
        raise TypeError("pool_factory must be callable or None")


@dataclass(frozen=True, slots=True)
class SerialExecutor:
    """Read the partitions one after the other, and record it.

    It has no workers of its own: the partitions are read in the calling process, in the
    source's canonical order, one after the other. Unlike ``executor=None`` it records what
    it did in ``ScaleProvenance.execution`` (one serial pass record per pass) and retries a
    partition whose read fails with a transient error.
    """

    kind: ClassVar[ExecutorKind] = ExecutorKind.SERIAL
    workers: ClassVar[int] = 1


@dataclass(frozen=True, slots=True)
class ThreadExecutor:
    """Read the partitions on ``workers`` threads of this process.

    numpy releases the interpreter lock in parts of its work, so the gain is modest.

    ``workers`` is the request, capped by :data:`MAX_WORKERS`, by the number of cores and
    by the number of partitions when a pass runs. ``pool_factory`` is a test hook.
    """

    workers: int
    pool_factory: PoolFactory | None = field(default=None, kw_only=True, repr=False, compare=False)
    kind: ClassVar[ExecutorKind] = ExecutorKind.THREADS

    def __post_init__(self) -> None:
        """Validate ``workers`` and ``pool_factory`` (see :func:`_check_workers`)."""
        _check_workers(self.workers)
        _check_factory(self.pool_factory)


@dataclass(frozen=True, slots=True)
class ProcessExecutor:
    """Read the partitions on ``workers`` worker processes, started with ``spawn``.

    A spawned worker imports its modules once, when the pool starts. A script that starts a
    process pool must be guarded by ``if __name__ == "__main__":`` on a platform that
    spawns. ``workers`` is the request, capped as for :class:`ThreadExecutor`;
    ``pool_factory`` is a test hook.
    """

    workers: int
    pool_factory: PoolFactory | None = field(default=None, kw_only=True, repr=False, compare=False)
    kind: ClassVar[ExecutorKind] = ExecutorKind.PROCESSES

    def __post_init__(self) -> None:
        """Validate ``workers`` and ``pool_factory`` (see :func:`_check_workers`)."""
        _check_workers(self.workers)
        _check_factory(self.pool_factory)


Executor = SerialExecutor | ThreadExecutor | ProcessExecutor
"""What ``fit`` accepts besides ``None`` and ``"serial"``."""

SERIAL_NAME: Final = "serial"


def resolve_executor(executor: object) -> Executor | None:
    """Validate the ``executor`` argument of ``fit``.

    ``None`` stays ``None``, ``"serial"`` is a :class:`SerialExecutor`, an executor is
    itself. ``TypeError`` for anything else that is not a string, ``ValueError`` for another
    string.

    Example::

        >>> from veridist.scale._executors import resolve_executor
        >>> resolve_executor(None) is None
        True
        >>> resolve_executor("serial").kind.value
        'serial'
        >>> resolve_executor("threads")
        Traceback (most recent call last):
            ...
        ValueError: executor must be 'serial' or an executor object
    """

    if executor is None:
        return None
    if isinstance(executor, SerialExecutor | ThreadExecutor | ProcessExecutor):
        return executor
    if type(executor) is not str:
        raise TypeError("executor must be None, 'serial' or an executor")
    if executor != SERIAL_NAME:
        raise ValueError("executor must be 'serial' or an executor object")
    return SerialExecutor()


def _settle(
    done: set[Future[TaskOutcome]],
    pending: dict[Future[TaskOutcome], int],
    failures: dict[int, Exception],
    accept: Callable[[TaskOutcome], None],
) -> None:
    """Take the finished ``done`` out of ``pending``: accept each outcome or note its failure.

    It is a function of its own so that no finished future, and the result it holds, outlives
    the call: what the parent holds is what is in ``pending``.
    """

    for future in done:
        ordinal = pending.pop(future)
        error = future.exception()
        if error is None:
            accept(future.result())
        elif isinstance(error, Exception):
            failures[ordinal] = error
        else:
            raise error


def _gather(
    pool: PoolExecutor,
    tasks: Iterable[PartitionTask],
    window: int,
    accept: Callable[[TaskOutcome], None],
) -> None:
    """Run ``tasks`` (in ascending partition ordinal) on ``pool``, ``window`` of them at a time.

    A task is submitted whenever fewer than ``window`` are unfinished, so no more than that
    many results wait to be accepted. Outcomes are passed to ``accept`` as they arrive, in
    any order. The error of the lowest ordinal that failed is raised once every task before
    it has returned; no task is submitted after a failure and those after it are cancelled
    and not waited for (every task not yet submitted is after every one submitted, so the
    lowest failing ordinal is the one a serial read meets first). An exception that is not
    an ``Exception`` is raised at once, and so is one that ``accept`` raises; the tasks not
    finished are cancelled.
    """

    queue = iter(tasks)
    pending: dict[Future[TaskOutcome], int] = {}
    failures: dict[int, Exception] = {}
    try:
        while True:
            while not failures and len(pending) < window:
                task = next(queue, None)
                if task is None:
                    break
                pending[pool.submit(run_partition_task, task)] = task.partition.ordinal
            if not pending:
                break
            done, _ = wait(set(pending), timeout=WAIT_SLICE_SECONDS, return_when=FIRST_COMPLETED)
            _settle(done, pending, failures, accept)
            del done
            if failures:
                first = min(failures)
                for future in [item for item, ordinal in pending.items() if ordinal > first]:
                    future.cancel()
                    del pending[future]
    except BaseException:
        for future in pending:
            future.cancel()
        raise
    if failures:
        raise failures[min(failures)]


class PassEngine:
    """Runs the passes of one fit on its executor and records how each was executed.

    Use it as a context manager: leaving it shuts the pool down, whether the fit returned,
    failed or was interrupted. ``run`` reads one pass and returns the merged state.
    """

    def __init__(
        self,
        executor: Executor | None,
        max_rows: int,
        checkpoint: CheckpointRun | None = None,
    ) -> None:
        """Prepare the engine of one fit.

        ``executor`` is what ``fit`` resolved to (``None`` reads the partitions in turn and
        records nothing), ``max_rows`` the batch cap every task reads with, and
        ``checkpoint`` the run of the partition store when the fit was given one. The pool
        is not made here: it is made on the first pass that runs in parallel and is shut
        down when the engine's context exits.
        """

        self._executor = executor
        self._max_rows = max_rows
        self._checkpoint = checkpoint
        self._pool: PoolExecutor | None = None
        self._records: list[ScaleExecutionPassProvenance] = []

    def __enter__(self) -> PassEngine:
        """Enter the fit's scope; the pool is still made lazily, on the first parallel pass."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Shut the pool down, whether the fit returned, failed or was interrupted.

        The shutdown waits for the tasks in progress and cancels the futures that have not
        started, so nothing is left running when the fit ends.
        """
        pool, self._pool = self._pool, None
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)

    def provenance(self) -> ScaleExecutionProvenance | None:
        """The record of the passes run so far, or ``None`` if no executor was given.

        The record holds the kind, the number of workers and one record per pass (its kind,
        workers, tasks, retries and downgrade reason); it holds no data value.
        """

        if self._executor is None:
            return None
        return ScaleExecutionProvenance(
            self._executor.kind.value, self._executor.workers, tuple(self._records)
        )

    def checkpoint_provenance(self) -> ScaleCheckpointProvenance | None:
        """The record of what the passes did with the checkpoint, or ``None`` without one."""

        return None if self._checkpoint is None else self._checkpoint.provenance()

    def _mode(
        self, source: Source, partitions: Sequence[Partition]
    ) -> tuple[ExecutorKind, int, DowngradeReason | None]:
        """How the pass is read: the kind, the number of workers and the downgrade reason.

        ``None`` and a serial executor are serial. A parallel request is downgraded to
        serial, with the reason the source gives (``parallel_obstacle``) or
        ``SINGLE_PARTITION`` for fewer than two partitions; otherwise the number of workers
        is the request capped by :data:`MAX_WORKERS`, by the number of cores and by the
        number of partitions.
        """

        executor = self._executor
        if executor is None or executor.kind is ExecutorKind.SERIAL:
            return ExecutorKind.SERIAL, 1, None
        reason = parallel_obstacle(source, executor.kind, partitions)
        if reason is None and len(partitions) < 2:
            reason = DowngradeReason.SINGLE_PARTITION
        if reason is not None:
            return ExecutorKind.SERIAL, 1, reason
        workers = min(executor.workers, MAX_WORKERS, available_cpus(), len(partitions))
        return executor.kind, workers, None

    def _pool_for(
        self, executor: ThreadExecutor | ProcessExecutor, workers: int, shipped: BatchReader
    ) -> PoolExecutor:
        """The fit's pool, made on first use with the modules ``shipped`` needs.

        The pool is created once and reused by every later parallel pass of the fit; its
        size is the ``workers`` of the first pass that asked for it. ``shipped`` is the
        reader the workers get (the source, or its :class:`~veridist.scale._spool.SpoolReplay`),
        whose ``WORKER_MODULES`` names what a process worker imports at start.
        """

        if self._pool is None:
            modules = (NUMPY_MODULE, *getattr(shipped, "WORKER_MODULES", ()))
            default = (
                make_process_pool if executor.kind is ExecutorKind.PROCESSES else make_thread_pool
            )
            self._pool = (executor.pool_factory or default)(workers, modules)
        return self._pool

    def _in_parallel(
        self,
        executor: ThreadExecutor | ProcessExecutor,
        workers: int,
        reader: BatchReader,
        tasks: Iterable[PartitionTask],
        accept: Callable[[TaskOutcome], None],
    ) -> None:
        """Run ``tasks`` on the fit's pool, ``workers * IN_FLIGHT_PER_WORKER`` at a time.

        Each outcome is passed to ``accept`` as it arrives, in completion order. The pool is
        made here, on first use, with the modules ``reader`` needs.
        """
        pool = self._pool_for(executor, workers, reader)
        _gather(pool, tasks, workers * IN_FLIGHT_PER_WORKER, accept)

    def run(self, source: Source, partitions: Sequence[Partition], job: Job) -> Any:
        """Read ``partitions`` of ``source`` as one pass and return the merged ``job`` value.

        Errors are those of the tasks (see the module documentation); the pass is recorded
        whether it returned or failed. Each partition's state is merged into one running
        value as it arrives and is then dropped, so the pass holds a constant number of
        states whatever the number of partitions (the merge is exact, so the order does not
        matter). With a checkpoint, a pass that the ledger holds is returned without any
        read, the partitions that have a committed state are not read (each is merged into
        the running value, one at a time, once the others are read), and the state of every
        other partition is committed by this (the parent) process as its task returns.
        """

        step = None
        if self._checkpoint is not None:
            step = self._checkpoint.begin_pass(len(self._records), job, partitions)
        if step is not None and step.replayed is not None:
            replayed = job.restore(step.replayed)
            self._record_pass(self._mode(source, ()), 0, 0)
            return replayed
        if step is not None:
            partitions = step.pending
        kind, workers, reason = self._mode(source, partitions)
        retryable = self._executor is not None and is_retryable(source)
        retries = MAX_PARTITION_RETRIES if retryable else 0
        reader: BatchReader = source
        if kind is ExecutorKind.PROCESSES:
            worker_source = getattr(source, "worker_source", None)
            reader = source if worker_source is None else worker_source()
        tasks = (
            PartitionTask(reader, partition, self._max_rows, job, retries)
            for partition in partitions
        )
        merged = job.identity()
        retried = 0

        def accept(outcome: TaskOutcome) -> None:
            """Merge one finished task's state into the running value and commit it."""
            nonlocal merged, retried
            retried += outcome.retries
            if step is not None:
                step.commit(outcome)
            merged = merged.merge(job.restore(outcome.data))

        try:
            if kind is ExecutorKind.SERIAL:
                for task in tasks:
                    accept(run_partition_task(task))
            else:
                if not isinstance(self._executor, ThreadExecutor | ProcessExecutor):
                    raise TypeError("a parallel pass requires a thread or process executor")
                self._in_parallel(self._executor, workers, reader, tasks, accept)
        finally:
            self._record_pass((kind, workers, reason), len(partitions), retried)
        if step is not None:
            for data in step.take_reused():
                merged = merged.merge(job.restore(data))
            step.finish(merged.to_bytes())
        return merged

    def _record_pass(
        self,
        mode: tuple[ExecutorKind, int, DowngradeReason | None],
        tasks: int,
        retries: int,
    ) -> None:
        """Append one pass record to the execution provenance.

        ``mode`` is what :meth:`_mode` resolved for the pass, ``tasks`` the number of
        partitions it read and ``retries`` the re-reads it took; the record is made whether
        the pass returned or failed.
        """
        kind, workers, reason = mode
        self._records.append(
            ScaleExecutionPassProvenance(
                kind.value, workers, tasks, retries, None if reason is None else reason.value
            )
        )


__all__ = [
    "IN_FLIGHT_PER_WORKER",
    "MAX_WORKERS",
    "START_METHOD",
    "WAIT_SLICE_SECONDS",
    "Executor",
    "PassEngine",
    "ProcessExecutor",
    "SerialExecutor",
    "ThreadExecutor",
    "available_cpus",
    "resolve_executor",
]
