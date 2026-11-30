# Security & Dependency Audit

## Dependency surface

The runtime dependency is minimal and well-bounded:

| Dependency | Constraint | Kind |
|---|---|---|
| `numpy` | `>=1.26,<3` | **runtime** (only one) |
| `pyarrow` | `>=16.1` | optional (`arrow`, `polars`, `duckdb` extras) |
| `polars` | `>=1.37.0` | optional (`polars` extra) |
| `duckdb` | `>=1.5.0` | optional (`duckdb` extra) |
| `mpmath`, `PyYAML`, `pytest`, `pytest-cov`, `coverage`, `mutmut` | — | dev/test only |

A user who does `pip install veridist` pulls in **only numpy**. The out-of-memory
backends (parquet/polars/duckdb) are opt-in extras. Test-only tools never enter the
runtime. There are no transitive runtime dependencies beyond numpy's own.

## Threat-surface review

The library performs pure computation on caller-provided numbers. The audit looked for
the usual risk classes and found:

- **No network I/O.** No `urllib`, `requests`, `socket`, `http`, `ftp` imports anywhere
  in `python/src/veridist`. The library does not phone home or fetch anything.
- **No unsafe deserialization.** No `pickle.load` of untrusted data, no `eval`/`exec`
  of external input, no `yaml.load` (only safe usage), no `marshal`. The one mention of
  pickle in the codebase is a docstring describing the scale worker protocol, where the
  objects shipped to workers are the caller's own source descriptors — bounded and
  not attacker-controlled.
- **File operations are local and bounded.**
  - CSV adapter (`adapters/csv_lifetimes.py`): reads a caller-supplied path in binary,
    single pass, no write.
  - Checkpoints / partition store: local SQLite (`sqlite3.connect`) on caller-supplied
    paths.
  - Parquet/Arrow: read-only.
  - **Spool** (`scale/_spool.py`): writes to a `tempfile.mkdtemp` private directory;
    files are created **exclusively with mode `0o600`** (owner-only) — correct temp-file
    hygiene, no symlink-following, no predictable-name race.
- **Provenance redaction.** `engine/provenance.py` enforces a closed allowlist of
  tokens that may enter public provenance, and replaces free-form strings (paths, URIs)
  with `<redacted>` in exception text. The audit confirmed (report 04/05, CSV path
  non-leakage tests) that a file path never appears in a public outcome. Note the
  documented limit (`CONTEXT-REDACTION`): redaction is a *key-name allowlist*, not value
  inspection, so it is not general data-exfiltration protection — a key that avoids the
  forbidden substrings is not screened. This is acknowledged in KNOWN_LIMITS.md.

## Findings

No security vulnerabilities were identified in the audited surface. Specifics:

- **S-1 (informational, documented):** The CSV adapter's `SOURCE_MUTATION_STAT`
  "VERIFIED_UNCHANGED" status compares OS-reported identity (device, inode, size,
  mtime) — not a content hash — so an in-place rewrite preserving those four values is
  not detected. This is a durability/integrity caveat, not a security hole, and is
  explicitly documented in KNOWN_LIMITS.md.
- **S-2 (informational, documented):** Context redaction is key-name based, not a
  general data-redaction mechanism (see above). Documented.
- **S-3 (informational):** The license is BUSL-1.1 (source-available, **not**
  open-source), with a non-commercial production use grant and a switch to Apache-2.0
  on 2030-09-05 (documented in KNOWN_LIMITS.md `LICENSE`). This is a licensing
  consideration for adopters, not a code security issue, but it is the most important
  non-code "security" fact for a downstream user to know.

## Audit-environment dependency notes

To enable *full collection* of the audit's tests on this machine the audit installed
`polars 2.2.0`, `duckdb 2.0.1` (for the scale backend-equivalence tests), `coverage
7.17.5` (for coverage), and `mutmut 3.7.0` (which then refused to run on Windows — see
report 07). These are **audit-only** installs in the local environment; they do not
change the package's declared dependencies, and `polars`/`duckdb` remain optional
runtime extras. The production source and the package's dependency manifest were not
modified.

## Bottom line

Minimal, bounded dependency surface (numpy only at runtime); no network, no unsafe
deserialization, correct temp-file permissions, explicit provenance redaction. The two
documented integrity/redaction caveats (S-1, S-2) are honest and well-communicated. The
main non-code consideration for adopters is the BUSL-1.1 license (S-3).
