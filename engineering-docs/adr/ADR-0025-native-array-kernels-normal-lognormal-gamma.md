# ADR-0025: Native array kernels for the normal, lognormal and gamma family operations

Status: Accepted

Owner: Ali Sadeghi Aghili

Decision evidence: direct Ali Sadeghi Aghili direction, 2026-12-14 — implement
the maintainer-delegated, most complete form of issue #132 (side track S4 of
the gap-closure plan). The three candidate approaches were recorded in the
2026-12-12 decisions register; ADR-0024 explicitly deferred the #132 kernel
approach to a decision of this kind.

## Context

Issue #132 (performance audit of Veridist 2.2.1) reports `ppf` and `cdf` as
slow on arrays for the gamma, normal and lognormal families: the audit measured
about 3.2 s per 10,000 points for `ppf(gamma)` on the audit host. On the
maintainer's machine (2026-12-14, pre-change baseline) the same call measured
about 10.4 s per 10,000 points (about 1 ms per point), `cdf(gamma)` about
6.3 µs per point, and the native-family reference `cdf(weibull_min)` about
0.5 µs per point.

The cause: the normal, lognormal and gamma families evaluate their verified
scalar kernels element by element through `numpy.frompyfunc`, because numpy has
no `erfc` or incomplete-gamma ufunc and Veridist has no scipy runtime
dependency. The gamma scalar kernels are iterative pure-Python algorithms (the
convergent power series or the modified-Lentz continued fraction, each with a
512-iteration budget; `ppf` adds a bracket expansion of up to 2048 doublings
and a fixed 200 log-domain bisection halvings, every step calling the
regularized gamma). The per-element Python-loop cost is amplified by both the
wrapper and the iteration count.

The 2026-12-12 decisions register recorded three approaches: (1) vectorized
near-exact kernels — a contract change, ADR needed; (2) scalar
micro-optimization — safe but limited; (3) an optional scipy extra — rejected
here because it would make results environment-dependent (the same input gives
different bits depending on whether scipy is installed), against the
no-silent-fallback rule and the ADR-0004 reproducibility posture, and it would
double the test matrix.

## Decision

1. **Numpy-native array kernels for `cdf`, `sf` and `ppf` of the normal,
   lognormal and gamma families**, in `veridist.statistics._vectorized`,
   joining the existing native-kernel class of exponential, Weibull-minimum
   and right-Gumbel. `logpdf` array kernels stay scalar-wrapped in this change
   (outside issue #132's scope).
2. **The scalar paths are untouched and remain the reference.** The
   vectorized kernels implement the same algorithms — the same series and
   continued-fraction recurrences with the same iteration budgets and
   convergence criteria, the same Acklam-plus-Newton quantile method, the same
   bracket-and-bisect quantile method — not new approximations. Accuracy
   against the 50-digit mpmath references is unchanged; the existing reference
   suite stays the gate.
3. **The array-path equivalence class moves to the native-family contract: at
   most 4 ulp from the scalar path** — the budget the property tests already
   apply to the three existing native families — not bit for bit. Rationale:
   numpy's and the C library's `exp`/`log`/`log1p` may differ in the last bit
   between platforms (documented in
   `tests/property/test_vectorized_equivalence.py`); bit-for-bit identity
   would require mapping the C math functions per element inside the iterative
   kernels, costing the order of the speedup this decision buys and adding no
   statistical value. `erfc` and `lgamma` have no numpy ufunc and stay mapped
   to `math.erfc`/`math.lgamma`, so the normal `cdf`/`sf` array results remain
   bit for bit identical as a consequence.
4. **The scale engine, fitting, uncertainty and log-probability layers are
   untouched.** ADR-0004's bit-identical fit-reproducibility contract governs
   fit results and is unaffected: it is not the family-operation kernel
   contract.
5. **No new dependency.** The core stays numpy-only (ADR-0009); scipy stays
   out.

## Scope

This ADR decides the #132 kernel approach and the array `cdf`/`sf`/`ppf`
equivalence class for the three families. It does not decide: array `logpdf`
kernels; a Newton-method `ppf` (an algorithm change beyond ulp equivalence —
a follow-up candidate with its own evidence and possibly its own ADR); or any
public performance claim (benchmarks are recorded as issue and pull-request
evidence, not as capability-matrix cells gated by ADR-0014).

## Evidence

- Pre-change baseline measured 2026-12-14 (10k points, maintainer machine):
  `ppf(gamma)` 10.4 s, `cdf(gamma)` 63 ms, `ppf(normal)` 41 ms, `cdf(normal)`
  20 ms, `ppf(lognormal)` 45 ms, `cdf(weibull_min)` 5.4 ms.
- Post-change benchmarks at 10,000 / 100,000 / 1,000,000 points are recorded
  in the pull request and issue #132 (the issue's acceptance criteria).
- Parity: `tests/property/test_vectorized_equivalence.py` (per-operation
  native-class comparison) and the wide-grid unit parity suite comparing array
  results against the element-wise scalar reference.
- The existing mpmath reference suite passes unchanged.

## Test implications

The probe test pinning "exactly three families have native kernels" is updated
to the new per-operation contract. The property test compares the moved
families in ulp units for `cdf`/`sf`/`ppf` and still compares `logpdf` bit for
bit. Convergence-failure behaviour is mirrored: the same `ArithmeticError`
messages for the series and continued-fraction budgets.

## Dependencies

ADR-0004 (reproducibility — unchanged; governs fits), ADR-0006 (gates
unchanged), ADR-0009 (numpy-only core preserved), ADR-0019 (evaluated-family
kernel contract — the array surface), ADR-0024 (defers the #132 approach; this
record decides it).

## Consequences

`ppf(gamma)` leaves the millisecond-per-point class, `cdf(gamma)` and the
normal/lognormal array operations speed up by orders of magnitude of the
per-element work removed; the documented equivalence for these array
operations becomes ≤4 ulp against the scalar reference (the scalar path is
unchanged and exact). Costs: the three-locale documentation (KNOWN_LIMITS, API
reference, capability guide) updates in the same change, and the property test
pins the ulp equivalence per CI lane, so a platform change in numpy ufunc
behaviour fails CI loudly instead of silently.

## Exit criteria

Every CI lane green with the coverage and mutation gates unchanged; the
before/after benchmark recorded in issue #132, which then closes; KNOWN_LIMITS
and the three-locale documentation updated in the same change.