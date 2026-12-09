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
versioning:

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