"""Aggregate the audit's measured evidence into results/ and (re)generate the
machine-readable parts of FINAL_AUDIT_REPORT.md.

Usage:  py quality_audit/scripts/generate_report.py

It does NOT re-derive findings from scratch; it re-runs the cheap, deterministic
measurements (test counts, coverage, the representative mutation set, the benchmark)
and writes the numbers to results/. The narrative reports (01-13) are authored by the
audit; this script keeps the *numbers* reproducible.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "python" / "src"
RESULTS = ROOT / "quality_audit" / "results"


def _run(cmd: list[str], extra_env: dict | None = None) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": str(SRC)}
    if extra_env:
        env.update(extra_env)
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env=env)


def _counts(out: str) -> dict[str, int]:
    ns = {"passed": 0, "failed": 0, "skipped": 0, "error": 0}
    for line in reversed(out.splitlines()):
        # the pytest summary line ends with "... in <duration>" e.g.
        # "1 failed, 329 passed in 3.83s"
        if " in " in line and ("passed" in line or "failed" in line or "no tests" in line):
            for label in ("passed", "failed", "skipped", "error"):
                m = re.search(rf"(\d+) {label}", line)
                if m:
                    ns[label] = int(m.group(1))
            break
    return {"passed": ns["passed"], "failed": ns["failed"],
            "skipped": ns["skipped"], "errors": ns["error"]}


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).isoformat()
    summary: dict = {"generated_at": now, "package": "veridist", "version": "2.2.1"}

    # 1. audit tests
    r = _run([sys.executable, "-m", "pytest", str(ROOT / "quality_audit" / "tests"),
              "-p", "no:cacheprovider", "-o", "addopts=", "-q"])
    summary["audit_tests"] = _counts(r.stdout + r.stderr)

    # 2. mutation (representative)
    m = _run([sys.executable, str(ROOT / "quality_audit" / "scripts" / "run_mutation_tests.py")])
    score = re.search(r"Mutation score.*?: (\d+)/(\d+)", m.stdout)
    summary["mutation"] = {"killed": int(score.group(1)) if score else 0,
                           "total": int(score.group(2)) if score else 0,
                           "tool": "representative harness (mutmut 3.7.0 cannot run on Windows)"}
    (RESULTS / "mutation" / "mutation_results.json").parent.mkdir(parents=True, exist_ok=True)
    (RESULTS / "mutation" / "mutation_results.json").write_text(json.dumps(summary["mutation"], indent=2))

    # 3. coverage (audit tests only, for speed; full combined in 06 report)
    cov_data = RESULTS / "coverage" / "audit.coverage"
    cov_data.parent.mkdir(parents=True, exist_ok=True)
    # coverage 7.17.5 rejects `--data-file` on both `run` and `report` subcommands;
    # the COVERAGE_FILE env var is honored by both.
    _run([sys.executable, "-m", "coverage", "run",
          "--source", str(SRC / "veridist"), "-m", "pytest",
          str(ROOT / "quality_audit" / "tests"), "-p", "no:cacheprovider", "-o", "addopts=", "-q"],
         extra_env={"COVERAGE_FILE": str(cov_data)})
    cr = _run([sys.executable, "-m", "coverage", "report", "-m"],
              extra_env={"COVERAGE_FILE": str(cov_data)})
    tot = re.search(r"TOTAL\s+(\d+)\s+(\d+)\s+([\d.]+)%", cr.stdout + cr.stderr)
    summary["coverage_audit_only"] = {
        "statements": int(tot.group(1)) if tot else None,
        "missed": int(tot.group(2)) if tot else None,
        "percent": float(tot.group(3)) if tot else None,
    }

    # 4. benchmark
    b = _run([sys.executable, str(ROOT / "quality_audit" / "scripts" / "run_benchmarks.py")])
    (RESULTS / "benchmarks" / "benchmark_output.txt").parent.mkdir(parents=True, exist_ok=True)
    (RESULTS / "benchmarks" / "benchmark_output.txt").write_text(b.stdout + b.stderr)
    summary["benchmark"] = "see results/benchmarks/benchmark_output.txt"

    (RESULTS / "test_results" / "audit_test_summary.json").parent.mkdir(parents=True, exist_ok=True)
    (RESULTS / "test_results" / "audit_test_summary.json").write_text(json.dumps(summary, indent=2))
    (RESULTS / "coverage" / "coverage_audit_only.json").write_text(
        json.dumps(summary["coverage_audit_only"], indent=2))

    print(json.dumps(summary, indent=2))
    print("\nWrote: results/test_results/audit_test_summary.json")
    print("Wrote: results/mutation/mutation_results.json")
    print("Wrote: results/coverage/coverage_audit_only.json")
    print("Wrote: results/benchmarks/benchmark_output.txt")


if __name__ == "__main__":
    main()
