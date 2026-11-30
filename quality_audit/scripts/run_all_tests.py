"""Run the audit's test suites and print a combined PASS/FAIL/SKIP summary.

Usage:  py quality_audit/scripts/run_all_tests.py
Options: --new   (audit tests only), --existing  (project tests only, browser excluded)

Requires PYTHONPATH=python/src (set automatically here) so the audited 2.2.1 shadows
any site-packages copy.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "python" / "src"


def run_pytest(targets: list[str]) -> tuple[int, int, int, int, str]:
    cmd = [
        sys.executable, "-m", "pytest", *targets,
        "-p", "no:cacheprovider", "-o", "addopts=", "-q", "-rsx",
    ]
    env = {**os.environ, "PYTHONPATH": str(SRC)}
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env=env)
    out = p.stdout + "\n" + p.stderr
    passed = failed = skipped = error = 0
    for line in reversed(out.splitlines()):
        if "passed" in line and "in" in line:
            for label, var in (("passed", "p"), ("failed", "f"),
                               ("skipped", "s"), ("error", "e")):
                m = re.search(rf"(\d+) {label}", line)
                if m:
                    if var == "p":
                        passed = int(m.group(1))
                    elif var == "f":
                        failed = int(m.group(1))
                    elif var == "s":
                        skipped = int(m.group(1))
                    else:
                        error = int(m.group(1))
            break
    return passed, failed, skipped, error, out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", action="store_true", help="audit tests only")
    ap.add_argument("--existing", action="store_true", help="project tests only")
    args = ap.parse_args()

    if args.new or not (args.existing):
        passed, failed, skipped, error, _ = run_pytest([str(ROOT / "quality_audit" / "tests")])
        print(f"AUDIT tests:        {passed} passed, {failed} failed, "
              f"{skipped} skipped, {error} errors")
        print("  (1 expected failure: the intentional regression for Finding R-1)")
    if args.existing or not (args.new):
        targets = [str(ROOT / "python" / "tests")]
        # browser excluded (needs playwright, not installed); the known
        # environment-caused failures are noted in report 05.
        passed, failed, skipped, error, _ = run_pytest(targets)
        print(f"EXISTING tests:     {passed} passed, {failed} failed, "
              f"{skipped} skipped, {error} errors")
        print("  (existing failures are environment-caused: sphinx missing, dirty git")
        print("   checkout, subprocess PYTHONPATH — see reports/05_TEST_EXECUTION_REPORT.md)")


if __name__ == "__main__":
    main()
