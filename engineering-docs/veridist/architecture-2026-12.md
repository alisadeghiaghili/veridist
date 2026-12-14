# Veridist architecture record

Record of the 2026-12-12 architecture mapping and Architecture Diagnosis run.
These are generated engineering artifacts, not user documentation; they make no
public capability claim.

## Contents

| File | Purpose |
| --- | --- |
| `architecture-diagram.html` | Interactive architecture diagram of the veridist package, source-verified at commit `c5d839aff870672606a10093ac6d064315240de7` (15 verified source references). |
| `architecture-diagnosis.html` | Offline Architecture Diagnosis workbench: findings, Atlas dependency map, captured AI tasks. |
| `analysis.config.json` | Analysis scope config used for the run (see Coverage below). |

## Diagnosis summary

Verdict: **attention** — 0 errors, 22 warnings, 41 information findings across
109 analyzed source files (adapter `pyright-parser`, Python 3.14).

Key observations:

- No import cycles and no error-level findings; the package layering
  (adapters → engine → families → statistics) is structurally sound.
- `python/src/veridist/engine/provenance.py` is 2,419 lines, above the 1,500-line
  review threshold.
- The other complexity hotspots are in the `python/tools` evidence-checker
  scripts (`check_scale_csv_exponential_evidence.py`,
  `check_mutation_evidence.py`), not in the library itself.

## Coverage

- Analyzed: 109 source files under `python/`; 233 test/generated files were
  excluded by role, as usual for this tool.
- Excluded by `analysis.config.json`: `.venv/`, `.venv-uv/`, `.pip-tmp/`
  (10,341 third-party files), pip temp directories, `.artifacts-tmp/`,
  `.ruff_cache/`, and `legacy/` (the frozen DistFit Pro archive). These
  exclusions are therefore **not** covered by the diagnosis.
- The first unscoped run aborted (the pip temp trees are not in Archify's
  default excludes); the config above is the scoped rerun that produced this
  record.

## Reproduce

```sh
node <archify>/bin/archify.mjs code-analysis prepare . \
  --out <out-dir> --language py --locale en \
  --ir <architecture-candidate>.json --config analysis.config.json
```

The interactive workbench (`archify.mjs start . --ir … --config …`) serves the
same analysis with a re-check flow after edits.
