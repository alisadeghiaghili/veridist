# ADR-0024: Data-platform architecture: numpy core, dataframe ergonomics, distributed tier

Status: Accepted

Owner: Ali Sadeghi Aghili

Decision evidence: direct Ali Sadeghi Aghili direction, 2026-12-12 — bring
Polars ergonomics and an Apache Spark connectivity tier into the plan (WP-12
and WP-13 of the gap-closure plan) while keeping the numerical core numpy-only.

## Context

Veridist's differentiators are evidence-gated numerical contracts: bounded
batches, exact sufficient statistics, bit-identical results within one numeric
environment, checkpoint/resume, and a retained evidence ladder (up to 1e9 rows
on a single machine). Two directions were considered on 2026-12-12: moving the
whole package onto Polars, and connecting Apache Spark for cluster-scale data.

Polars adds no special-function ufuncs (no erf/erfc/incomplete gamma), so it
does not answer the kernel-performance question (issue #132); making it a core
dependency would also impose a large Rust binary on every user for a layer the
statistical core does not need. Spark, by contrast, is the enterprise big-data
platform where reliability data actually lives, and none of the tracked
competitors offers verified distributed fitting. The risk to avoid is losing
the bit-identical and evidence-gated contract while reaching for scale.

## Decision

The package keeps a four-layer data-platform architecture:

1. **Numerical core (numpy-only, unchanged).** Statistical kernels,
   observation types, fitting and uncertainty stay numpy-native. Polars or
   Spark never enter the core. The kernel-performance question (#132) is
   answered in the statistics layer — vectorized kernels or an optional scipy
   extra — not by a dataframe rewrite.
2. **Single-machine out-of-core engine (`veridist.scale`, existing).**
   Sources, executors, checkpoints and the exact-sum merge stay as they are;
   this remains the fast, evidence-backed path below cluster scale.
3. **Dataframe ergonomics (WP-12).** Polars becomes the most ergonomic
   dataframe path — native Polars outputs for fit results, scan-first
   documentation paths, expression helpers where they add value — under the
   existing optional-extra model. The core stays numpy-only (ADR-0009).
4. **Distributed tier (WP-13, `veridist[spark]` optional extra).** A
   `SparkSource` computes exact sufficient statistics per partition on the
   executors (map-side) and merges them on the driver with the existing
   exact-merge machinery. Because the sums are exact integers they are
   order-invariant: Spark's nondeterministic task order cannot change the
   result, and the bit-identical contract extends to distributed runs without
   new numerical machinery. The API surface is narrow on purpose — a
   user-provided `SparkSession` or a parquet path, map-partition-style
   aggregation, driver-side solve and pass orchestration; cluster operations
   (YARN/K8s, spark-submit, executor memory) belong to the user's platform,
   and Spark-specific failures are typed like the existing source failures.

The first executable step of WP-13 is a spike: arbitrary-precision integer
aggregation through PySpark Python workers must be bit-identical to the native
engine's exact state before a distributed-tier ADR extends ADR-0005's
operation classification with distributability.

## Scope

This ADR decides the architecture direction and the WP-13 integration shape.
It does not decide: the WP-12/WP-13 sequencing against WP-2..WP-9 (a
maintainer decision at the 2.4.0 release); the #132 kernel approach (vectorized
approximation, optional scipy extra, or scalar micro-optimization — recorded
with the issue); or any public distributed-scale claim (gated by ADR-0014 and
the evidence ladder like every other claim).

## Evidence

The native half of the WP-13 spike is verified (2026-12-12): per-partition
exact sums merged on the driver reproduce the native state's count, total-time
units and event units, and the closed-form rate bit-for-bit, on 200k
deterministic right-censored rows. The PySpark worker-transport half (integer
aggregation through Python workers) is pending the spike run; the spike result
is recorded before the distributed-tier ADR.

## Test implications

WP-12: docs and tests for the Polars-first paths in EN/FA/DE parity; no new
scale claims beyond the existing evidence. WP-13: the spike result recorded
before its ADR; then `SparkSource` contract tests (typed failures,
provenance, replayability), local-Spark evidence cells on the ladder, and a CI
matrix over supported pyspark versions. The single-machine engine's contract
and evidence are unchanged by either WP.

## Dependencies

ADR-0005 (scale tiers — extended by the WP-13 ADR), ADR-0009 (dependencies,
extras and lazy imports — the spark extra joins the model), ADR-0004
(floating-point reproducibility — the bit-identical contract extends, not
changes), ADR-0017 (the censored vertical whose exact sums make distributed
censored fits bit-identical), ADR-0014 (evidence gating for any distributed
claim).

## Consequences

The core stays light and deterministic; dataframe ergonomics improve without a
rewrite; cluster-scale fitting becomes reachable for users who have a Spark
platform, with the bit-identical contract intact. Costs: a `veridist[spark]`
extra with a pyspark version matrix to maintain (bounded by the narrow API
surface); documentation must state plainly that below cluster scale the
single-machine engine is the fast, evidence-backed path; and any distributed
claim waits for the evidence ladder.

## Exit criteria and effort (multi-wave)

WP-12: S–M. WP-13: M (spike + distributed-tier ADR + `SparkSource` + local
evidence cells + CI matrix). WP-13 exits when the spike is recorded, the ADR
is accepted, the source passes its contract tests, and local-Spark evidence
cells run on the ladder. Sequencing against WP-2..WP-9 is a maintainer
decision at the 2.4.0 release.