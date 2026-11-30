# Mutation Test Report

## Tooling

The project pins **mutmut 3.7.0** for mutation testing (`python/pyproject.toml`,
`[tool.mutmut]`). mutmut **cannot run natively on Windows** (it prints: "To run mutmut
on Windows, please use the WSL"). The audit ran on Windows, so a **representative-mutant
harness** (`quality_audit/scripts/run_mutation_tests.py`) implements the same idea
directly and auditably.

## Method

For each mutant the harness:
1. Reads the real `python/src/veridist/statistics/distributions.py` (the single choke
   point every `cdf`/`sf`/`ppf`/`logpdf` call flows through).
2. Renames the *concrete* implementation (`def cdf`, not the `@overload` stub — the
   first draft of the harness had this bug and was corrected) to `_mut_orig_cdf`.
3. Inserts a thin same-name wrapper that corrupts the result.
4. Runs the **independent killer set** in a subprocess:
   - `python/tests/reference/test_unified_distribution_reference.py` (mpmath, 60-digit,
     a structurally independent oracle)
   - `python/tests/reference/test_scale_cdf_error_reference.py` (declared-error bound vs mpmath)
   - `quality_audit/tests/reference`, `/edge_cases`, `/statistical` (scipy oracle)
5. **Restores the original file in a `finally` block and verifies the bytes match the
   original SHA-256.** The production source on disk is never left modified.

A mutant is **killed** if the killer set fails when it passes at baseline.

## Results

Baseline (no mutation): **210 passed, 0 failed**.

| Mutant | Result | Killed by |
|---|---|---|
| `cdf := 1 − cdf` (flipped survival) | **KILLED** | 124 tests fail (mpmath `erfc` oracle + scipy) |
| `sf := cdf` (survival returned as CDF) | **KILLED** | 82 tests fail |
| `logpdf *= 2` (wrong normalisation) | **KILLED** | 67 tests fail (absolute value check) |
| `ppf := −ppf` (sign flip) | **KILLED** | 218 tests fail |

**Mutation score on this representative set: 4/4 = 1.00.** Source file restored and
verified (SHA-256 match).

## Interpretation and honesty notes

- This is a **scoped, representative** mutation run, not a full mutmut sweep. A full
  mutmut run over the project's 5 configured `source_paths` (domain, statistics,
  families, engine, scale) against its 5 configured test layers is CI-scale (thousands
  of mutants, hours on one host) and additionally impossible on Windows without WSL.
  The audit deliberately scoped to the highest-value location — the public scalar
  dispatch — to get a meaningful, reproducible signal within a reasonable budget.
- The 1.00 score on these 4 mutants is strong evidence that the **independent oracle
  layer (mpmath + scipy) is genuinely protective** of the distribution math: a
  sign flip, a survival flip, or a normalisation error is caught by tests that do not
  trust the implementation.
- Earlier, flawed runs of this harness (mutating the `@overload` stub, or patching the
  live module that the test files had already imported by name) produced a false
  "0 survivors" result; those were diagnosed and corrected. The 4/4 above is the
  trustworthy number.
- Survived mutants would be the audit's mutation findings. In this scoped run there
  were none — but that does not establish a global mutation score for the whole
  package. The audit does **not** claim a package-wide mutation score.

## Recommendation

In CI (Linux/WSL), run the project's own mutmut gate over all 5 source paths with its
5 test layers to obtain the full mutation score the project's quality tooling is
designed to enforce. See `13_RECOMMENDATIONS.md` (Priority 2).
