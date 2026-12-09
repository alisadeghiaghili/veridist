# DistFit Pro (legacy) — FROZEN

**DistFit Pro (legacy) — FROZEN. Not accepting changes. Superseded by veridist (see the
root [README](../README.md) and [python/](../python/). License:
[BUSL-1.1](LICENSE).**

This directory is an archived snapshot of the original `distfit-pro` library (version
1.0.0), preserved for reference only. All development happens on `veridist`, which is
built from [`python/`](../python/) and installed from PyPI:

```bash
pip install veridist
```

## Installing this legacy package from source

The package is not published; install it from this directory if you need the frozen
1.0.0 code:

```bash
cd legacy
python -m pip install -e ".[dev]"
```

Known state: the legacy test suite is archived as-is and fails in places (parameter
naming drift and missing discrete-distribution PDFs); see the root
[CHANGELOG correction note](CHANGELOG.md) for details. Do not file issues against it
and do not extend it — use `veridist` instead.
