# Engineering documentation

This directory holds veridist's design and decision records. As of
2026-12-12 they are consolidated under [`veridist/`](veridist/): the
architecture decision records (ADRs), the engineering conventions, the dated
decision registers, the competitive-coverage strategy and its evidence policy,
the historical evidence snapshot, the legacy-salvage ledger contract, the v1
planning and readiness documents, and the 2026-12 architecture mapping.

Start at [`veridist/README.md`](veridist/README.md) for the full contents
index and the record status history.

These records are engineering documentation, not user documentation. They
explain why the package is shaped the way it is; they are not a capability
reference and never authorize a public claim that the user documentation does
not make.

## Where user documentation lives

- `python/README*.md` — the package README in English, Persian, and German.
- `python/KNOWN_LIMITS*.md` — the release boundary in the same three locales.
- `python/docs/` — the Sphinx documentation and its locale catalogs, plus the
  migration guide from 2.0 and the checkpoint/resume guide.
- `python/CHANGELOG.md` — the package changelog.
- `docs/capability-guide*.md` and `docs/citing-veridist.md` — the repository
  capability guide and citation guide in English, Persian, and German.
