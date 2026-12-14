# Gap-closure plan (December 2026)

**Status: Internal planning draft — not authority to claim a capability.**
Prepared 2026-12-09 from the December 2026 competitor sweep and the August 2026
baseline in [competitive-feature-matrix.md](competitive-feature-matrix.md).
Every work package below inherits the [ADR-0012](adr/ADR-0012-competitive-coverage-strategy.md)
guardrails: Pareto-leading on a narrow target workflow, never family-count
parity, and no published cell without its own evidence under
[ADR-0014](adr/ADR-0014-evidence-freezing-and-competitive-claims.md) and the
[competitive-evidence-policy.md](competitive-evidence-policy.md).

## Competitor snapshot at plan time

| Tool | Version observed | Notable moves since the August baseline |
| --- | --- | --- |
| SurPyval | 0.32 (PyPI, 2026-12-07) | Covariate regression (Weibull AFT/PH/PO/AH, Royston-Parmar, frailty, Cox), competing risks, recurrent events, multistate, degradation/RUM, copulas, mixtures, discrete families, forecasting, PyMC/Laplace Bayesian paths, probability plots, hosted Reliafy app |
| distfit | 2.0.3 (PyPI) | 90+ distributions, multivariate copula fitting, discrete fitting, non-parametric quantile/percentile methods, plots, outlier detection |
| lifelines | 0.30.3 (PyPI) | Mature Cox/parametric survival with formulaic covariates |
| reliability | 0.9.0 (PyPI) | Weibull mixtures, competing risks, DS/ZI/DSZI models, 24 ALT models, MCF/ROCOF, stress-strength, AICc/BIC/AD GoF, plots |

Veridist 2.2.1 strengths that must not be traded away: the bit-identical
out-of-core scale contract with checkpoint/resume, typed failures, versioned
evidence, three-locale documentation, and calibrated (grid-declared) GoF.

## Gap inventory

| # | Gap | Who beats us | Work package |
| --- | --- | --- | --- |
| G1 | Censored data cannot use the scale engine | (internal gap inside our own strength) | WP-1 |
| G2 | GoF and adequacy reject censored samples (`TypeError`) | SurPyval (probability plots), fitdistrplus (partially) | WP-2 |
| G3 | No left/interval censoring, no truncation | fitdistrplus, SurPyval, JMP, SciPy `CensoredData` | WP-3 |
| G4 | MLE only; no bootstrap CI, no alternative estimators | SurPyval (5 estimators + bootstrap + Bayesian), fitdistrplus (4 estimators) | WP-4 |
| G5 | No ranked multi-model workflow beyond 6 uncensored families | distfit, fitter, Wolfram `FindDistribution` | WP-5 |
| G6 | No visualization at all | distfit, reliability, SurPyval, all GUI tools | WP-6 |
| G7 | 6 families vs 25 legacy distributions we already own | distfit, SurPyval, reliability, SciPy | WP-7 |
| G8 | No covariates/regression | lifelines, SurPyval, flexsurv, SAS, JMP | WP-8 |
| G9 | No mixtures / zero-inflation / defective subpopulations | reliability, SurPyval | WP-9 |
| G10 | BUSL-1.1 blocks commercial internal use until 2030-09-05 | all MIT/LGPL competitors | WP-11 (narrative only) |
| G11 | Single-maintainer ecosystem vs mature communities | all | WP-11 (narrative only) |

## Standard of work

Every work package in this plan is executed at the highest standard the
project defines, with no relaxed gates anywhere:

- **Statistical correctness first.** Every new likelihood, estimator, GoF
  procedure, or interval is specified against a cited reference before code,
  validated by independent reference goldens and conformance tests, and
  calibrated on a declared grid. A failing calibration changes the procedure
  or the claim, never the tolerance (ADR-0006).
- **Test-first, always.** RED specification test, then implementation, in
  separate commits on a kebab-case feature branch (Git discipline in
  [conventions.md](conventions.md)). The PR head is green; coverage gates
  (≥95% global, ≥98% critical core, ≥90% per file) and the ≥80% mutation
  gate apply to every change exactly as they do today.
- **Architecture discipline.** New surfaces extend the existing contracts —
  immutable results, typed capability failures, declared pass budgets,
  provenance, log-space likelihoods, caller-owned `numpy.random.Generator` —
  instead of adding parallel paths. No silent fallbacks (conventions.md,
  Correctness and API).
- **Python craft.** Strict typing throughout, lazy imports for extras
  (ADR-0009), numpy-native kernels where they exist, and no dependency added
  without an ADR-consistent justification.

## Release and documentation gates (every work package)

**Each work package ends with a versioned release.** No WP merges as "done"
while its capability sits unreleased; the release is part of the WP's exit
criteria. Release versioning follows the existing 2.x line with semantic
versioning. **The mapping below is superseded by the revised mapping in
[Execution status and revised order](#execution-status-and-revised-order-2026-12-09)
once the maintainer confirms release option A there:**

| Work package | Release | Version | Nature |
| --- | --- | --- | --- |
| WP-0 | — | — | Internal evidence only; no package change |
| WP-1 | R1 | 2.3.0 | Minor: censored scale cells |
| WP-2 | R2 | 2.4.0 | Minor: censored GoF and assessment |
| WP-3 | R3 | 2.5.0 | Minor: approved left/interval/truncation cells |
| WP-4 | R4 | 2.6.0 | Minor: bootstrap CI and fallback estimator |
| WP-5 | R5 | 2.7.0 | Minor: ranked multi-model workflow |
| WP-6 | R6 | 2.8.0 | Minor: plotting extra |
| WP-7 | R7a/b/… | 2.9.0, 2.10.0, … | One minor release per legacy-migration wave |
| WP-8 | R8 | 3.0.0 | Major: regression API surface |
| WP-9 | R9 | 3.1.0 | Minor: mixture/zero-inflation contracts |
| WP-11 | — | — | Narrative only; rides the next release |

Every release in this table must pass the full ADR-0010 gate set, unchanged:

- reproducible PyPI artifact, conda-forge publication readiness, valid
  `CITATION.cff`, and a Zenodo DOI for the release;
- capability docs, conformance/reference tests, diagnostics, provenance, and
  localization coverage for every advertised cell;
- updated `python/KNOWN_LIMITS*.md` (EN/FA/DE) and
  [competitive-feature-matrix](competitive-feature-matrix.md) cells in the
  same change;
- `python/CHANGELOG.md` entry with the evidence references for the new cells.

**Documentation and docstrings are release criteria, not follow-up work.**
For every public symbol a WP adds or changes:

- complete docstrings — purpose, parameters with types and semantics, return
  shape, every typed failure and capability boundary, provenance fields, and
  a runnable example where the API is user-facing;
- English is the canonical source; FA/DE translation parity through the
  manifest, with missing keys failing CI (ADR-0011/0013);
- no translated strings or logging inside the statistical core — structured
  diagnostic codes and data only;
- Sphinx `-W -n` builds in all three locales, linkcheck, executable examples,
  and rendered-RTL checks pass before the release is tagged (ADR-0013).

## Phase 0 — evidence refresh (before any code)

**WP-0. Refresh the competitive matrix.** Add the December 2026 rows above to
[competitive-feature-matrix.csv](competitive-feature-matrix.csv) and
[competitive-feature-matrix.md](competitive-feature-matrix.md) with
`retrieved_at` dates and version-qualified URLs. The source-lock registry is
still not built (ADR-0014), so nothing here becomes a publishable claim.
Exit: CSV validates against the existing schema; every new row carries a
primary or official-secondary URL. Effort: **S**.

## Phase 1 — close gaps inside existing strengths (do first)

These packages widen the moat we already have instead of chasing breadth.

**WP-1. Right-censored fits in `veridist.scale`.**
Today `SCALE-ENGINE` refuses censoring, so the flagship differentiator does
not apply to the market's own data shape (censored lifetimes at volume).
Deliver censored likelihood accumulation inside the existing bounded-batch,
pass-budget, checkpoint and bit-identical contract; extend the retained
evidence ladder (`python/evidence/`) with censored cells on the same runners.
Dependencies: ADR-0005, ADR-0008 (semantics), ADR-0017. Exit: reference
agreement on censored goldens; scale evidence for censored rows at 1m/10m/100m;
digest identity across batch size, partition layout, executor, and resume.
Effort: **L**. Wave 2 (first domain vertical).

**WP-2. Goodness-of-fit and adequacy for right-censored data.**
`INFERENCE-GOF` currently rejects censored samples with `TypeError`, which
blocks model checking exactly where Veridist is sold. Implement censored
refit Monte-Carlo KS/AD/CvM (simulate the censored null with the same
observation times and censoring pattern) and extend `assess_families` to
censored samples; publish calibration evidence on a declared grid that now
includes censored settings. Dependencies: ADR-0007, ADR-0006 gates. Exit:
seeded calibration report covering censored replicates; typed failures kept
for unfit replicates. Effort: **L**. Wave 2.

*Status (2026-12-14):* implemented on `br_feat-censored-gof`. One deviation
from the wording above, forced by the calibration evidence: the censored null
is **regenerated from the design** rather than freezing the observed pattern —
freezing the pattern draws exact replicates unrestricted while the observed
exact values are design-restricted, and the power check rejected that null
(inflated p-values even for strong misfits). Censored positions still censor at
their observed design times; exact positions stay exact below the design bound
and censor at it above. Size calibration passes on the declared grid (sizes 30
and 100, administrative censoring at the family's 70th percentile, KS and AD,
alpha 0.10 within 3.5 binomial SE); the power cells (Weibull-shape-3 as
Exponential at n=100, Lognormal as Exponential at n=150, KS, 99 replicates)
reject all eight datasets. Target release 2.5.0.

## Phase 2 — statistical core depth

**WP-3. Left/interval censoring and truncation semantics.**
Promote [ADR-0008](adr/ADR-0008-censoring-truncation-and-weights-semantics.md)
from Proposed to Accepted with the declared combination matrix, then implement
typed likelihood cells for the approved combinations only; every unsupported
combination keeps a loud capability error. Exit: per-combination reference
comparison and tail-stability tests as ADR-0008 requires. Effort: **L**.
Wave 2/3 boundary.

**WP-4. Bootstrap confidence intervals and one fallback estimator.**
Add seeded bootstrap CIs for declared families (selection stability feeds
WP-5) and one non-MLE estimator (MPP or MoM) as an explicit, documented
fallback when the MLE fails to converge. Dependencies: ADR-0004 reproducibility
(seed rule), ADR-0006. Exit: coverage evidence on the existing calibration
grid plus bootstrap seed provenance in results. Effort: **M**. Wave 3.

**WP-5. Ranked multi-model comparison workflow.**
Ship the README's stated future direction: fit all registered families, rank
by declared measures (AIC/BIC plus GoF outcome), gate by adequacy, return an
explicit `NONE_ADEQUATE`, and attach WP-4 bootstrap stability. Scope stays at
the registered families until WP-7 lands. Exit: conformance tests, ranked
result object with provenance, docs in three locales. Effort: **M**. Wave 3.

**WP-6. Minimal visualization layer.**
A small plotting surface (PDF/CDF/hazard and probability plot for a fit) as an
optional extra with lazy imports per [ADR-0009](adr/ADR-0009-dependencies-extras-and-lazy-imports.md).
No GUI, no interactivity promises. Exit: example tests run headless; docs show
one plot per family class. Effort: **M**. Wave 3 (ergonomics, not statistics).

## Phase 3 — breadth, only after Phase 2 evidence lands

**WP-7. Legacy distribution migration waves.**
Work the 25 legacy distributions through the
[ADR-0016](adr/ADR-0016-evidence-gated-legacy-salvage-and-migration-ledger.md)
ledger in demand-ordered waves (loglogistic and beta first; free-location
variants stay out until a semantics decision exists). Each migrated family
gets numerical tests, docs, and a capability-matrix cell before it is
mentioned anywhere. Effort: **L** cumulative, per-wave **M**. Wave 3.

**WP-8. Covariates and regression (Weibull AFT first).**
The largest competitive gap (G8) and the largest investment. Needs a new ADR,
a named statistical lead, and a decision on formula ergonomics before code.
Start narrow: one family, right-censored only, no survival-tree ambitions.
Effort: **XL**. Wave 3→4. Do not start before WP-1/WP-2 evidence exists.

**WP-9. Mixtures and zero-inflation.**
Identifiability, convergence, and failure contracts first (ADR-0012 wave 5);
reliability and SurPyval both ship these, so this is table stakes for the
reliability vertical, but it is optimization-heavy work. Effort: **XL**.
Wave 5.

## Phase 4 — adoption and reputation (non-code)

**WP-11. License and ecosystem narrative.**
G10 and G11 are not solved by features. Maintain the honest position:
BUSL-1.1 with the 2030-09-05 Apache-2.0 change date stated everywhere;
invest in tutorials, the executable examples, and citation infrastructure
(already strong via Zenodo DOIs). A hosted GUI (the Reliafy pattern) is
explicitly deferred: it needs product budget and an owner per ADR-0012 wave 7.
Effort: **S** ongoing.

## Phase 5 — new direction (maintainer, 2026-12-12)

**WP-12. Polars-first data ergonomics.**
The scale engine already reads Polars frames and plans as a source; this WP
makes Polars the most ergonomic dataframe path *without* moving the numerical
core off numpy: native Polars outputs for fit results (survival/quantile
columns and report tables as `polars.DataFrame`), `scan_*`-first documentation
paths for large data, and Polars expression helpers where they add value. The
core stays numpy-only under the ADR-0009 extras model; no kernel rewrites —
Polars adds no special-function ufuncs, so the kernel performance question
(issue #132, side track S4) is answered in the statistics layer, not here.
Exit: docs and tests for the Polars-first paths in EN/FA/DE parity; no new
scale claims beyond the existing evidence. Effort: **S–M**.

**WP-13. Distributed scale tier via PySpark.**
Cluster-scale fitting beyond one machine, built on the existing exact-sum
architecture: a `veridist[spark]` extra whose `SparkSource` computes exact
sufficient statistics per partition on the executors (map-side) and merges
them on the driver with the existing exact-merge machinery, so the
bit-identical contract extends to distributed runs (integer sums are
order-invariant; Spark's nondeterministic task order cannot change the
result). The API surface is narrow on purpose: a user-provided `SparkSession`
or a parquet path, `mapPartitions`-style aggregation, driver-side solve and
pass orchestration; cluster operations (YARN/K8s, spark-submit, executor
memory) belong to the user's platform, and Spark-specific failures are typed
like the existing source failures. **First executable step — the spike:**
validate that arbitrary-precision integer aggregation travels cleanly through
PySpark Python workers (pickle/Arrow) and that the driver-side merge is
bit-identical to the native engine's exact state on `local[*]`; the spike
result is recorded before the ADR. **Spike status: PASSED (2026-12-12)** — on
pyspark 3.5.10, CPython 3.12, Java 8, `local[2]`, with 200k rows and 66,666
censored observations the executor→driver exact sums (1102-bit integers) and
the closed-form censored rate matched the native scale engine bit-identically;
recorded in the decisions register of 2026-12-12. The distributed-tier ADR is
unblocked. Then: a distributed-tier ADR extending
ADR-0005's operation classification with distributability, `SparkSource` with
the existing source protocol (replayability, typed failures, provenance),
local-Spark evidence cells on the ladder, and a CI matrix over supported
pyspark versions. Docs must state that the single-machine engine remains the
fast, evidence-backed path below cluster scale. Effort: **M** (spike + ADR +
source + evidence + CI).

## Sequencing rules

1. Phase 0 first; no public competitive claim before the source-lock tool
   exists (ADR-0014).
2. WP-1 and WP-2 run in parallel — they touch different modules and share the
   same evidence tooling.
3. WP-8 does not start until Phase 1 exit criteria are met; breadth before
   depth is the failure mode ADR-0012 exists to prevent.
4. Every work package updates `python/KNOWN_LIMITS*.md` and the capability
   matrix in the same change as its first public cell; a cell with no evidence
   ships as an explicit unsupported capability error.
5. Every work package ends with its release from the table above, and that
   release passes the full ADR-0010 gate set before the next WP starts. The
   parallel exception is WP-1/WP-2 development only: their releases are
   sequential (R1 before R2), and R2 branches from the released R1 tag.
6. Effort labels are relative (S/M/L/XL), not calendar promises; ADR-0012
   records this as multi-year work.

## Execution status and revised order (2026-12-09)

### Completed on 2026-12-09

- **WP-0 done** (#134, merged): December 2026 competitor sweep recorded in the
  matrix; this plan committed.
- **Unplanned infrastructure episode, resolved.** The ubuntu/macOS lanes broke
  on every run after the runner-image refresh while windows stayed green.
  Diagnosis (dependency-drift ruled out by a contract-safe `PIP_CONSTRAINT`
  experiment; root cause captured via CI annotations): the current ubuntu
  runners' kernel (`7.0.0-1020-azure`) surfaces an `O_CREAT | O_EXCL`
  collision over an existing directory as `EEXIST`, and the SQLite checkpoint
  claim misclassified it as `CHECKPOINT_ALREADY_EXISTS`. Fixed in #136
  (merged; type-based classification, contract tests first, manifest
  denominators updated; all lanes green afterwards). The manifest-update
  workflow gap this exposed is closed by the `--write-denominators` helper in
  #137.

### Completed on 2026-12-12

- **R0 released as 2.3.0** (Option A): tag `v2.3.0` on `9c9fa86`; the
  release-assets workflow rebuilt both distributions deterministically,
  verified them against the conda-forge recipe sha (the Linux sdist sha fixed
  in #141) and created the GitHub Release. The `pypi` environment gained a
  required-reviewer gate the same day, and the publish workflow gained an
  explicit dispatch path (#144) because a GITHUB_TOKEN-created release does
  not trigger other workflows.
- **WP-1 slices 1–3 merged** (#140 and #143): the exact
  `ExponentialCensoredState` vertical, `NumpySource(status=...)`,
  `status_column=` on every file and frame source, Parquet fingerprints
  covering the status column, executor / reference / property coverage and the
  EN/FA/DE documentation. The scale censored fit is bit-identical to the
  in-memory censored fit (reference differential, tolerance 0.0).
- **WP-1 slice 4 merged** (#148): censored evidence cells on the
  scale-engine ladder, artifact schema 2. The wording update and the 2.4.0
  candidate evidence run ride the 2.4.0 track.

### Open reported issues (recorded 2026-12-12)

- **#131 (P0, bug):** `fit_exponential_csv` refuses a single trailing blank
  record with `MISSING_CHUNK`, contradicting the documented tolerance in
  `KNOWN_LIMITS.md`; the lower adapter handles the case, the user-facing API
  does not. Small, isolated (adapters), independent of WP-1. **Scheduled:**
  TDD fix (RED: trailing-blank reproduction test) right after the 2.3.0
  release; ships as a patch (2.3.1) unless the maintainer bundles it into
  2.4.0.
  **Shipped inside 2.4.0** (PR #146; the 2.4.0 release notes record the fix).
- **#132 (performance):** `ppf`/`cdf` for gamma/normal/lognormal wrap scalar
  kernels through `numpy.frompyfunc` (`_vectorized.py`), so large inputs cost
  element-by-element (audit: `ppf(gamma)` ≈ 3.2 s per 10k points). **Scheduled
  as side track S4:** vectorized kernels with equivalence tests against the
  scalar kernels plus retained before/after benchmark evidence; the kernels
  are critical production scope, so the ADR-0006 gates apply in full. Runs
  between work packages; slots ahead of WP-2 only if the maintainer
  re-prioritises.
  **Status (2026-12-14): decided and implemented** — ADR-0025: numpy-native
  `cdf`/`sf`/`ppf` kernels that call the scalar kernels' own C math functions,
  so the array results stay bit for bit identical (the first Linux CI run of
  the numpy-ufunc variant rejected the 4-ulp budget at 5–11 ulp for
  `ppf(gamma)`); PR #153, with the before/after benchmarks recorded in issue
  #132. Awaiting merge.

### Release decision (resolved: Option A, 2026-12-09)

`main` now carries a substantial **unreleased, CI-verified** increment:
left/interval-censored and truncation observation types, column constructors,
log-domain cdf/survival/window kernels, censored/truncation-aware chunked
log-likelihood reduction, `CoarseningAssumption`, the `DATA_KIND_FIT_UNAVAILABLE`
refusal contract, `veridist.inference.bootstrap_interval` (#127/#128), and the
checkpoint classification fix (#136).

- **Option A (recommended):** release current `main` as **2.3.0** first (the
  "censoring data model" increment), then WP-1 onward follows the revised
  mapping below. Smaller, more citable releases; merged user-facing value
  ships immediately; the 2.2.0→2.2.1 history shows frequent small releases are
  normal here.
- **Option B:** keep the original mapping; bundle the unreleased increment
  into 2.3.0 together with WP-1. Fewer release events, larger diffs, and the
  merged censoring-data-model work waits on the scale-engine work.

### Revised WP → version mapping (under option A)

| Step | Release | Version | Content |
| --- | --- | --- | --- |
| R0 | R0 | 2.3.0 | Current `main`: censoring/truncation data model, log-domain kernels, chunked censored reduction, `bootstrap_interval`, #136 fix |
| WP-1 | R1 | 2.4.0 | Right-censored fits in `veridist.scale` (G1) |
| WP-2 | R2 | 2.5.0 | Censored GoF and adequacy (G2) |
| WP-3 | R3 | 2.6.0 | Fit support for left/interval censoring and truncation windows (G3). **Scope note:** the observation types, windows, column constructors and log-domain kernels already exist (#127/#128); WP-3 reduces to ADR-0008 promotion plus fit orchestration and per-combination reference cells |
| WP-4 | R4 | 2.7.0 | Uncertainty depth (G4). **Scope note:** single-parameter `bootstrap_interval` already exists; WP-4 reduces to multi-parameter/declared-family CIs, scale-side uncertainty, and the fallback estimator |
| WP-5 | R5 | 2.8.0 | Ranked multi-model workflow (G5) |
| WP-6 | R6 | 2.9.0 | Plotting extra (G6) |
| WP-7 | R7a/b/… | 2.10.0, 2.11.0, … | Legacy migration waves (G7) |
| WP-8 | R8 | 3.0.0 | Weibull AFT regression (G8) |
| WP-9 | R9 | 3.1.0 | Mixtures / zero-inflation (G9) |
| WP-12 | — | 2.5.0 (proposed) | Polars-first data ergonomics — new direction, 2026-12-12 |
| WP-13 | — | 2.6.0+ (proposed, after the spike and its ADR) | Distributed scale tier via PySpark — new direction, 2026-12-12 |

Sequencing rules 1–6 are unchanged; rule 5's release chain now starts at R0.
The sequencing of WP-12/WP-13 (the new direction of 2026-12-12) against
WP-2..WP-9 was a maintainer decision at the 2.4.0 release. **Resolved
2026-12-14 (maintainer direction, recorded in the 2026-12-14 decision
register):** WP-2 (censored goodness-of-fit and adequacy) proceeds next as
the active work package toward 2.5.0; WP-12 (Polars-first data ergonomics)
and WP-13 (distributed scale tier — its spike passed, so the distributed-tier
ADR is its first step) follow according to capacity under the parallelism
clause.

### Immediate execution list (in order)

1. **E1 — merge #137** when its CI is green (watcher active). **Done** (recorded above).
2. **E2 — local cleanup:** remove the diagnostic worktree (`.pip-tmp/clean-wt`),
   `.venv`/`.venv-uv`, `.pip-tmp`, `.artifacts-tmp`, and the diagnostic branch
   after #135's closure is recorded. **Done 2026-12-14:** the worktrees,
   `.venv`, `.pip-tmp`, `.artifacts-tmp`, and the diagnostic branches are
   removed after #153/#154 merged; `.venv-uv` is kept only while WP-2 needs a
   local test environment and goes with the cleanup after WP-2's release.
3. **E3 — decision (maintainer):** the local `main` has diverged from
   `origin/main` (35 unpushed local commits); reset, reconcile, or keep.
   **Resolved 2026-12-09:** local `main` reset to `origin/main`.
4. **E4 — decision (maintainer):** release option A or B. **Resolved:**
   Option A; R0 shipped as 2.3.0 on 2026-12-12 (see the record above).
5. **E5 — decision (maintainer):** the internal `ado` mirror has received
   none of this work (all pushes went to GitHub `origin`); mirror or not.
   **Resolved:** GitHub only.
6. **E6 — start WP-1** (TDD vertical): RED tests for censored ingestion in the
   scale engine → bounded-batch censored accumulation → digest identity across
   batch size/partition/executor/resume → censored cells in the evidence
   ladder → `KNOWN_LIMITS` and matrix update in the same change → release R1.
   **Done:** slices 1–4 merged (#140, #143, #148); the wording change shipped
   (#145); R1 shipped as 2.4.0, with the censored evidence artifact produced
   by the 2026-12-12 `scale-evidence.yml` run.
7. **E7 — new direction (maintainer, 2026-12-12):** WP-12 (Polars-first data
   ergonomics) and WP-13 (distributed scale tier via PySpark) added as Phase 5.
   The first executable step is the WP-13 spike: arbitrary-precision integer
   aggregation through PySpark Python workers, bit-identical to the native
   engine's exact state. **The spike passed (2026-12-12; result recorded in the
   decisions register), so the distributed-tier ADR is the next step for
   WP-13.** **The sequencing is resolved (2026-12-14): WP-2 proceeds next;
   WP-12/WP-13 follow according to capacity — see the sequencing note above
   and the 2026-12-14 decision register.**

### Side tracks (parallelizable between work packages)

- **S1 — ADR-0014 source-lock tool (M).** Gates every publishable competitive
  claim; required before the matrix leaves internal-draft status. Can be built
  between WPs; do it before any public comparison.
- **S2 — CSV schema-lint CI guard for the competitive matrix (S, optional).**
  Mechanical validation of the 9-field schema on every matrix change.
- **S3 — legacy frozen suite (out of scope).** The legacy `distfit_pro` suite
  is knowingly broken and its gate tolerates completed failures by design;
  revisit only if a decision exists to revive it.

### Per-WP execution contract (unchanged, restated for execution)

RED specification test first in its own commit; implementation second; kebab-case
branch; coverage ≥95% global / ≥98% critical / ≥90% per file and mutation ≥80%
with no waivers; complete docstrings with typed failures and provenance; EN
canonical with FA/DE parity (missing keys fail CI); Sphinx `-W -n` + linkcheck +
executable examples + RTL render checks before tagging; ADR-0010 gate set at
every release; `KNOWN_LIMITS*` and the capability matrix updated in the same
change as the first public cell.
