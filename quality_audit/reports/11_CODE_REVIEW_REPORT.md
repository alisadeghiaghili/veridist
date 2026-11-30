# Code Review Report

**Reviewed:** the `veridist` 2.2.1 package at `python/src/veridist`, focused on the
core statistical modules (`domain/`, `statistics/`, `families/`, `inference.py`,
`scale/`, `engine/`, `adapters/`).
**Method:** this is an independent quality audit, not a diff review (the production
tree is clean; there are no changes under review). The review applied the `review-code`
discipline — skeptical, evidence-based, trace data flow, verify before reporting — across
the production source. Findings are concrete (file:line) and severity-tagged.

## Overall assessment

This is **exceptionally well-engineered** library code. The design is deliberately
evidence-first and contract-explicit: typed success/failure results instead of
exceptions for data-domain errors, a closed family registry that validates parameters at
one boundary, deterministic provenance with redaction, and numerical kernels that are
cross-verified by an independent 60-digit mpmath oracle in the test suite. The code is
densely commented, every invariant is documented, and the error taxonomy is consistent.
The review found **no Critical or Important bugs** in the statistical core. The findings
below are Minor/Nitpick quality items and one documented design limitation.

## Findings

### [Critical] None

No correctness, security, or data-loss defects were found in the audited surface. The
one confirmed doc/implementation inconsistency (trailing blank record in
`fit_exponential_csv`, Finding R-1 in report 04) is a workflow/engine bug, not a
statistical one, and it fails *closed* (it produces a typed `MISSING_CHUNK` failure, not
a silent wrong rate) — so it is reported under the findings inventory, not here as a
Critical code-review item.

### [Important] None

No breaking API contracts, resource leaks, or hot-path error-handling gaps.

### [Minor] M-1 — Load-bearing `assert`s in the statistical core

**Files:** `scale/_estimates.py:265,301`, `scale/_evidence.py:103,114`,
`execution.py:222,347`, `scale/_checkpoint.py:220` (and others; ~15 sites).

**Problem:** Several invariants in the fit path are enforced with `assert`
(e.g. `assert statistics.mean_log_x is not None and ...`). Python `assert` is removed
when running with `-O` (optimized mode) or `PYTHONOPTIMIZE=1`. Under that flag these
defensive guards silently vanish, and a violated invariant would surface later as an
opaque `AttributeError`/`TypeError` on `None` rather than a clear typed failure.

**Why it matters:** This is a statistical library whose callers may plausibly run
`python -O`. The asserts currently stand in for "the state was finalized correctly";
if one is ever wrong, the failure mode degrades from a clear invariant to a crash
several frames away.

**Suggested fix:** For the invariants that gate a numerical result (not type-narrowing
aids), replace `assert X is not None` with an explicit
`if X is None: raise ScaleStateError(...)` or the family's typed failure code. Type
narrowing asserts (e.g. `csv_lifetimes.py:401` `assert binary is not None`, which is
genuinely unreachable-as-false because the `raise` on the line above fires first) are
fine to keep.

### [Minor] M-2 — Per-element `frompyfunc` kernels make large-array `ppf`/`cdf` slow (documented)

**File:** `statistics/_vectorized.py:9-12` (the `numpy.frompyfunc` wrapping of
`normal`/`lognormal`/`gamma`).

**Problem:** `ppf` for gamma on a 10k array takes ~3.2 s (measured, report 09); a 1e6
call is ~minutes. The root cause is that these three families have no numpy-native
quantile/density kernel and are evaluated element-by-element to preserve exact agreement
with the scalar path.

**Why it matters:** A user doing vectorized quantile work (e.g. computing B10/B50/B90
curves over a parameter grid, or a 1e5-point CDF) on gamma/normal/lognormal will hit a
real wall. It is **documented** in KNOWN_LIMITS.md (`SCALAR-FAMILIES`), so it is not a
surprise — but it is the single most user-visible performance limitation of the library.

**Suggested fix (priority 2/3):** either (a) add a documented fast-path note with a
workaround (call the scalar in a list-comprehension only where needed, or batch the
numpy-kernel families), or (b) vendor a vectorized incomplete-gamma/erfc approximation
with a declared error bound. Option (a) is cheap and high-value.

### [Minor] M-3 — The CSV `fit_exponential_csv` path validates `terminal_record_count` against delivered ranges in a way that rejects documented-tolerable input

**Files:** `adapters/csv_lifetimes.py:503-520,571` (counts blank rows in
`record_offset` / sets `terminal_record_count`), `engine/delivery.py:200-207`
(`MISSING_CHUNK` when `next_offset < expected_row_stop`), `execution.py:183-191`.

**Problem:** This is the code-level root cause of Finding R-1. The adapter's
`iter_chunks()` correctly tolerates a trailing blank record (it yields the parsed rows
and drops the blank), but it *also* increments `record_offset` for the blank
(`csv_lifetimes.py:507`) and records that as `terminal_record_count`. The execution
layer then passes `terminal_record_count` to `validator.finish(expected_row_stop=...)`,
which compares it against the row stop of the delivered chunks — the chunks don't cover
the blank, so the validator raises `MISSING_CHUNK`. The two layers disagree about
whether a tolerated trailing blank "counts" as a record.

**Why it matters:** A real-world CSV that ends in a blank line (the exact case the docs
promise to tolerate) fails at the top-level API. It fails *closed* (typed error), so it
is safe — but it contradicts documented behaviour and will surprise users.

**Suggested fix:** Make the two layers agree. Either the adapter should not count
*tolerated trailing* blanks in `terminal_record_count` (only genuinely parsed rows), or
`execution.py` should derive `expected_row_stop` from the delivered chunk ranges rather
than from `terminal_record_count`. The former is the smaller change. Add the regression
test already written (report 04, `test_r2_trailing_blank_record_is_tolerated`).

### [Nitpick] N-1 — `except Exception` handlers exist but are all well-bounded

**Files:** `adapters/csv_lifetimes.py:455`, `engine/resume.py:150`,
`engine/retry.py:226,284`, `scale/_tasks.py:139`.

All five `except Exception` clauses bind the variable and either translate to a typed
error or re-raise; none swallow silently. Reviewed as a risk, cleared as fine. No action
needed beyond keeping them bounded as they are.

### [Nitpick] N-2 — `Any` usage is confined to the numpy seam

`Any` appears almost entirely at the lazy-numpy boundary (`_vectorized.py`,
`domain/arrays.py`) where the numpy types can't be named without importing numpy, and at
the registry/`inference` seams that handle arbitrary observation types. This is the
correct use of `Any` (genuinely dynamic). No over-broad annotations found in the
statistical core.

### [Nitpick] N-3 — Two projects share one repo (discovery, not code)

The repo root contains a legacy `distfit-pro` 1.0.0 project (root `pyproject.toml`,
`distfit_pro/`, root `tests/`) alongside the real `veridist` 2.2.1 at `python/`. This is
a repo-hygiene observation, not a code defect in the audited package; it is what forced
the `PYTHONPATH=python/src` shadowing discipline in this audit and is a trap for new
contributors. Documented in report 01.

## What the review specifically cleared (high confidence)

- **Numerical kernels** (`statistics/log_density.py`, `_special.py`, families): closed-form
  where possible, `fsum` for accumulation, `expm1`/`log1p` for stability, continued
  fractions in the normal hazard tail, Richardson-extrapolated finite differences for the
  gamma shape derivative — all correct and well-documented, and all match scipy/mpmath at
  machine precision (report 08).
- **Error model:** data-domain failures are typed results, programmer errors are
  `TypeError`/`ValueError`, capabilities are refused before reading — consistent and
  deliberate.
- **No security issues:** no network, no unsafe deserialization, `0o600` temp files,
  provenance redaction (report 10).
- **No `eval`/`exec`/`os.system`/SQL-from-strings/TODO/FIXME/HACK anywhere in the core.**

**Recommendation:** ship-quality. Fix M-3 (the trailing-blank inconsistency) and M-1
(assert hygiene) before the next minor release; M-2 is a documented limitation to plan
around, not a blocker.
