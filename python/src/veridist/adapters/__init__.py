"""Data-source adapters owned by the outer execution layer.

An adapter here is a strict, single-pass data source: it parses one declared
file into bounded, ordered chunks under an explicit schema and byte limits,
and reports every failure through the closed engine code taxonomy with a
redacted context that never carries a path or raw cell.
:mod:`veridist.adapters.csv_lifetimes` is the CSV lifetime vertical: its
``CsvLifetimeAdapter`` yields :class:`~veridist.adapters.csv_lifetimes.CsvLifetimeChunk`
values for exactly one source pass, and ``CsvLifetimeSchema`` /
``CsvLifetimeLimits`` -- the two records re-exported from the top-level
:mod:`veridist` namespace -- declare the exact column names and retained-byte
budgets it enforces. Import adapters from this namespace or deeper; the
adapter class itself is deliberately not a top-level export.

Example::

    >>> from veridist.adapters.csv_lifetimes import CsvLifetimeSchema
    >>> CsvLifetimeSchema("time", "event").time_column
    'time'
"""
