# Test Execution Report

## Summary

| Suite | Tests | PASS | FAIL | ERROR | SKIPPED | SUBTESTS | Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Existing suite** (`python/tests/`, browser excluded) | 3000 | 2987 | 9 | 0 | 4 | 11935 | 237.15 s |
| **New audit suite** (`quality_audit/tests/`) | 330 | 329 | 1 | 0 | 0 | 0 | 3.83 s |
| **Combined** (single session, 2026-11-29) | 3330 | 3316 | 10 | 0 | 4 | 11935 | 327.47 s |

## Environment

- Interpreter: system `py` (CPython 3.13.14), **not** the bundled `python/veridistenv` venv
  (the venv has only numpy/pandas/scipy — no pytest/coverage/mutmut).
- `PYTHONPATH=python/src` so the audited 2.2.1 shadows the older 1.0.1 in system
  site-packages.
- pytest 9.1.1, scipy 1.18.0, numpy 2.x, pyarrow 25.0.0, polars 2.2.0 (installed by
  the audit to enable collection), duckdb 2.0.1 (installed by the audit to enable
  collection), mpmath 1.3.0, PyYAML 6.0.3.
- Sphinx **not installed** (see failures below).

## Existing suite failures — all environment-caused

The 9 failures are NOT product defects. Each is a known, documented, environment-only
issue:

| # | Test | Root cause |
|---:|---|---|
| 1–3 | `python/tests/docs/test_docs_toolchain.py` (3 tests) | `No module named sphinx` — the docs build toolchain is not installed in this env. The test shells out to `python` and sphinx is missing. |
| 4 | `python/tests/quality/test_package_landing.py::test_checkpoint_resume_example_is_executable` | The docstring example is executed in a *subprocess* that does not inherit `PYTHONPATH=python/src`; the subprocess falls back to the old 1.0.1 in system site-packages and hits a version-skew `TypeError`. Running with `PYTHONPATH` set in the subprocess would pass. |
| 5–8 | `python/tests/scale/test_csv_exponential_evidence.py` (3) + `python/tests/scale/test_scale_engine_evidence.py` (1) | `refusing evidence run from a dirty checkout` — the evidence runners require a clean git tree; the audit's `quality_audit/` directory and an untracked `python/graphify-out/` make the tree dirty. The check is the documented, intended safety behaviour of the evidence tooling. |
| 9 | `python/tests/statistical/test_scale_partition_memory.py::test_peak_memory_does_not_grow_with_the_number_of_partitions` | `ModuleNotFoundError: No module named 'veridist.scale'` — the test shells out to a subprocess that does not inherit `PYTHONPATH=python/src`, so the old 1.0.1 (which has no `veridist.scale`) is imported. |

Each of these would pass in a clean environment with the documented tooling (sphinx,
clean git tree, `PYTHONPATH` propagated to subprocesses). The audit has not modified
the existing suite, the production code, or the environment beyond installing
polars/duckdb for collection.

## New audit suite — the one failure

The single failing test in the new suite is **intentional**:

| Test | Why it fails |
|---|---|
| `quality_audit/tests/regression/test_regression_confirmed_behaviors.py::test_r2_trailing_blank_record_is_tolerated` | Pins the *documented* behaviour from KNOWN_LIMITS.md (CSV-STRICT): a single trailing blank record must be tolerated. The user-facing `fit_exponential_csv` currently rejects it with `MISSING_CHUNK` at the FINALIZATION stage (see Finding R-1 in `04_NEW_TEST_CATALOG.md`). The test fails today to make the regression visible. |

All other 329 new tests pass.

## Test-count cross-checks

- The existing suite reports **11935 subtests passed** in addition to the 2987 top-level
  passes. The subtests are the project's own `unittest.subTest` calls (one per family,
  per seed, per parameter, etc.) and are counted separately from the top-level test
  count.
- The new audit suite uses **pytest-style parametrize** (no subtests); the 330 top-level
  test count already includes all parametrised variants.

## Reproducibility

Every test in the new audit suite is deterministic (seeded RNG) and re-runnable with:

```
PYTHONPATH=python/src py -m pytest quality_audit/tests/ -p no:cacheprovider -o addopts="" -v
```

The existing suite is similarly re-runnable (see `python/README` for the documented
invocation) but takes ~4 minutes and requires the documented tooling to be present.
