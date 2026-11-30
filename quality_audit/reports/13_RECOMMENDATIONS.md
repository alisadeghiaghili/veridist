# Recommendations

Prioritized, evidence-based recommendations from the audit. Priority 0 = must fix
before next release; 3 = long-term/nice-to-have. None of these were applied by the
audit (production code is out of scope) — they are the findings expressed as actions.

## Priority 0 — Must fix

### P0-1: Resolve the CSV trailing-blank doc/implementation inconsistency (Finding R-1)
- **What:** `fit_exponential_csv` rejects a single trailing blank record with
  `MISSING_CHUNK` even though KNOWN_LIMITS.md (`CSV-STRICT`) documents it as tolerated
  and the adapter's `iter_chunks()` does tolerate it.
- **Root cause:** `adapters/csv_lifetimes.py:507` increments `record_offset` for blank
  rows, and that becomes `terminal_record_count` (`:571`); `execution.py:183-191` passes
  it to `validator.finish(expected_row_stop=…)` (`engine/delivery.py:200`), which then
  sees the delivered chunks don't cover the blank and raises.
- **Fix (smallest):** in `_read_chunks`, do not count a *tolerated trailing* blank in
  the record offset used for `terminal_record_count` — i.e. track "parsed rows" for the
  terminal count rather than "rows seen including tolerated blanks". Alternatively,
  derive `expected_row_stop` in `execution.py` from the delivered chunk ranges.
- **Verify:** the regression test
  `quality_audit/tests/regression/…::test_r2_trailing_blank_record_is_tolerated`
  (currently failing) passes; the existing adapter-level blank tests stay green.
- **Risk if unfixed:** users ingesting a spreadsheet-saved CSV (which often ends in a
  blank line) hit an unexplained failure; the docs actively mislead. Fails closed, so
  not a correctness/data-loss bug — but it is a user-facing contract violation.

## Priority 1 — Should fix before the next minor release

### P1-1: Replace load-bearing `assert`s with explicit typed failures
- **What:** ~15 invariants in the statistical core use `assert` (e.g.
  `scale/_estimates.py:265,301`, `scale/_evidence.py:103,114`), which are stripped under
  `python -O`, turning a clear invariant into a later opaque `None` crash.
- **Fix:** `if X is None: raise <typed failure>` for the invariants that gate a numeric
  result. Keep type-narrowing asserts that are genuinely unreachable-as-false
  (e.g. `csv_lifetimes.py:401`).
- **Why P1:** defensive but currently correct; only matters if an invariant is ever
  violated *and* the process runs optimized. Low effort, removes a class of confusing
  failure modes.

## Priority 2 — Plan for

### P2-1: Document (and optionally mitigate) the `frompyfunc` performance limit
- **What:** `ppf`/`cdf` for `gamma`, `normal`, `lognormal` on large arrays are slow
  (~3.2 s for 10k `gamma` ppf; minutes for 1e6) because they wrap scalar kernels with
  `numpy.frompyfunc` (no scipy runtime dep). Already documented in KNOWN_LIMITS
  (`SCALAR-FAMILIES`), but the magnitude is worth making prominent.
- **Options:**
  - (a, cheap) Add a README/API note with the measured magnitude and the workaround
    (the numpy-kernel families — weibull/exponential/gumbel — are fast; for the wrapped
    families, expect O(n·scalar) cost).
  - (b) Vendor a vectorized erfc / incomplete-gamma approximation with a declared error
    bound (the project already maintains high-precision kernels, so this fits the
    design), keeping the scalar path as the exact reference.
- **Why P2:** affects vectorized users but is by-design and documented.

### P2-2: Run the full mutmut gate in CI (it's configured but Windows-hosts can't)
- **What:** the project pins mutmut 3.7.0 with a 5-source-path / 5-test-layer config and
  a `mutation.yml` workflow. On Windows dev machines mutmut can't run (WSL required);
  the audit had to substitute a scoped harness.
- **Fix:** ensure the full mutmut sweep runs on the Linux CI leg so the *complete*
  mutation score (not just the audit's 4 representative mutants) is enforced on every
  change. Confirm the per-critical-module ≥0.8 gate from `audit_config` is what CI checks.
- **Why P2:** the test suite is proven protective (audit's mutants all killed), but the
  full sweep is the stronger guarantee and it's already configured.

## Priority 3 — Nice to have

### P3-1: Split the two projects out of one repo (or document the boundary harder)
- **What:** the legacy `distfit-pro` 1.0.0 (root `pyproject.toml`, `distfit_pro/`,
  root `tests/`) coexists with the real `veridist` 2.2.1 at `python/`. This forced
  `PYTHONPATH=python/src` discipline throughout the audit and is a trap for new
  contributors (importing `veridist` from the wrong location silently loads 1.0.1).
- **Fix:** separate repos, or at minimum a top-level README that *opens* with "the
  library is in `python/`; the root files are a frozen legacy project."
- **Why P3:** hygienic, not a code defect.

### P3-2: Add a top-level `SECURITY.md`
- **What:** the security posture is excellent and documented inline in KNOWN_LIMITS, but
  there's no `SECURITY.md` describing a vulnerability-reporting process.
- **Why P3:** libraries rarely have one; low impact, easy win for adopters.

### P3-3: Expose the measured benchmark as part of the evidence
- **What:** the audit produced `quality_audit/scripts/run_benchmarks.py` with concrete
  numbers. The project keeps scale-engine evidence in `python/evidence/` (CI-verified).
  Consider adding the wrapped-family array-op cost to the declared-evidence so the P-1
  limit is *measured* in the repo, not just stated.
- **Why P3:** documentation polish.

## What the audit deliberately did NOT recommend (because it's correct as-is)

- The error model (typed results for data-domain failures, exceptions for programmer
  errors) — do not "simplify" by raising exceptions everywhere.
- The mpmath-oracle test strategy — it's what makes the mutation score meaningful.
- The `0o600` spool / allowlist redaction / single-pass CSV — all correct, minimal-surface
  security choices.
- The strict-mypy policy — keep it; it's a large part of why the code is maintainable.
