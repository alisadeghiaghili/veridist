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

The first implementation of approach (1) ran the moved kernels on numpy ufuncs
and held the array results within the native-family budget of 4 ulp of the
scalar reference.  The first Linux CI run of the branch rejected that budget:
numpy's and the C library's `exp`/`log` may differ in the last bit between
platforms, and the gamma quantile's bisection comparisons amplify a last-bit
CDF difference into a several-ulp quantile shift — the run measured 5 ulp and
11 ulp for two pinned `ppf(gamma)` grid cases.  Loosening the budget to fit
the observation is what ADR-0006's standard of work forbids; the procedure
changed instead.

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
3. **The array path stays bit for bit identical to the scalar path on every
   platform.** The kernels call the scalar kernels' own C library functions —
   `erfc`, `lgamma`, `log`, `exp`, `log1p` — mapped element by element, and
   every surrounding operation is an exactly rounded IEEE 754 operation in the
   scalar code's order.  This removes the platform-difference class by
   construction instead of bounding it in ulp.  The property test's ulp
   comparison remains as conservative headroom; the unit parity suite pins
   exactness on wide deterministic grids.  The cost is the per-element C call;
   the recorded benchmarks show the measured speedups survive it.
4. **The scale engine, fitting, uncertainty and log-probability layers are
   untouched.** ADR-0004's bit-identical fit-reproducibility contract governs
   fit results and is unaffected: it is not the family-operation kernel
   contract.
5. **No new dependency.** The core stays numpy-only (ADR-0009); scipy stays
   out.

## Scope

This ADR decides the #132 kernel approach and the array `cdf`/`sf`/`ppf`
equivalence class for the three families. It does not decide: array `logpdf`
kernels; a Newton-method `ppf` or a stall-frozen bisection (algorithm changes
beyond bit-for-bit equivalence, or equivalence-preserving optimizations that
need their own evidence — follow-up candidates); or any
public performance claim (benchmarks are recorded as issue and pull-request
evidence, not as capability-matrix cells gated by ADR-0014).

## Evidence

- Pre-change baseline measured 2026-12-14 (10k points, maintainer machine):
  `ppf(gamma)` 10.4 s, `cdf(gamma)` 63 ms, `ppf(normal)` 41 ms, `cdf(normal)`
  20 ms, `ppf(lognormal)` 45 ms, `cdf(weibull_min)` 5.4 ms.
- The first Linux CI run of the branch (numpy-ufunc variant, 2026-12-14):
  `ppf(gamma)` at 5 ulp and 11 ulp from the scalar reference on two pinned
  grid cases — the evidence that moved decision 3 from a 4-ulp budget to
  bit-for-bit identity by mapped C functions.
- Post-change benchmarks at 10,000 / 100,000 / 1,000,000 points are recorded
  in the pull request and issue #132 (the issue's acceptance criteria).
- Parity: `tests/property/test_vectorized_equivalence.py` (per-operation
  native-class comparison kept as headroom) and the wide-grid unit parity
  suite asserting bit-for-bit equality against the element-wise scalar
  reference.
- The existing mpmath reference suite passes unchanged.

## Test implications

The probe test pinning "exactly three families have native kernels" is updated
to the new per-operation contract. The property test compares the moved
families in ulp units for `cdf`/`sf`/`ppf` (conservative headroom over their
bit-for-bit results) and still compares `logpdf` bit for bit. The unit parity
suite asserts bit-for-bit equality on wide grids. Convergence-failure
behaviour is mirrored: the same `ArithmeticError` messages for the series and
continued-fraction budgets.

## Dependencies

ADR-0004 (reproducibility — unchanged; governs fits), ADR-0006 (gates
unchanged), ADR-0009 (numpy-only core preserved), ADR-0019 (evaluated-family
kernel contract — the array surface), ADR-0024 (defers the #132 approach; this
record decides it).

## Consequences

`ppf(gamma)` leaves the ten-minute-per-million-point class and every moved
array operation speeds up several-fold to more than tenfold, while the
documented equivalence stays bit for bit — the guarantee the wrapped kernels
already gave, now at array-kernel speed. Costs: the mapped C calls are slower
than numpy ufuncs, so the speedups are below what the rejected ulp-class
variant measured; the three-locale documentation (KNOWN_LIMITS, API reference,
capability guide) updates in the same change; and the parity suite pins the
exactness per CI lane, so a platform change in the C library's math behaviour
fails CI loudly instead of silently.

## Exit criteria

Every CI lane green with the coverage and mutation gates unchanged; the
before/after benchmark recorded in issue #132, which then closes; KNOWN_LIMITS
and the three-locale documentation updated in the same change.
