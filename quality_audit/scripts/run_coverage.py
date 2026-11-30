"""Measure coverage of the veridist package with the combined test suite.

Usage:  py quality_audit/scripts/run_coverage.py
        py quality_audit/scripts/run_coverage.py --new   (audit tests only)

Uses `coverage` (installed by the audit). The project config (python/pyproject.toml)
sets branch=true, source=["veridist"]. The combined run excludes the tests that fail on
environment grounds (not coverage) so the numbers reflect real code coverage.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "python" / "src"


def run(args: list[str]) -> None:
    env = {**os.environ, "PYTHONPATH": str(SRC)}
    subprocess.run([sys.executable, *args], cwd=ROOT, env=env)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", action="store_true", help="audit tests only (faster)")
    args = ap.parse_args()

    targets = [str(ROOT / "quality_audit" / "tests")]
    if not args.new:
        targets += [
            str(ROOT / "python" / "tests"),
            "--ignore", str(ROOT / "python" / "tests" / "browser"),
            "--ignore", str(ROOT / "python" / "tests" / "docs"),
            "--ignore", str(ROOT / "python" / "tests" / "quality"),
            "--ignore", str(ROOT / "python" / "tests" / "scale" / "test_csv_exponential_evidence.py"),
            "--ignore", str(ROOT / "python" / "tests" / "scale" / "test_scale_engine_evidence.py"),
            "--ignore", str(ROOT / "python" / "tests" / "statistical" / "test_scale_partition_memory.py"),
        ]
    cov_file = ROOT / "quality_audit" / "results" / "coverage" / "coverage.json"
    cov_file.parent.mkdir(parents=True, exist_ok=True)

    run(["-m", "coverage", "run", f"--data-file={cov_file.with_suffix('.data')}",
         "--source", str(SRC / "veridist"), "-m", "pytest", *targets,
         "-p", "no:cacheprovider", "-o", "addopts=", "-q"])
    print("\n=== Coverage report (per critical module) ===")
    run(["-m", "coverage", f"--data-file={cov_file.with_suffix('.data')}", "report",
         "--include=*/veridist/*"])
    print(f"\nJSON written to {cov_file}")


if __name__ == "__main__":
    main()
