"""Audit-scoped mutation testing (Windows-safe; mutmut 3.7.0 cannot run on Windows).

The project's pinned tool, mutmut 3.7.0, refuses to run natively on Windows
("please use the WSL"). This harness implements the same idea directly and
auditably: it rewrites one function's body in the **real** source file (backing
it up first), runs the audit's independent killer set (scipy-oracle reference
tests + edge-case contracts + statistical cross-checks), and **restores the
original file in a `finally` block** so the production tree is left exactly as
it was. The original bytes are verified after restore.

A "survived" mutant is a finding: the independent tests did not catch that
class of error at that location.
"""

from __future__ import annotations

import re
import subprocess
import sys
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REAL_SRC = ROOT / "python" / "src"
DISTS = REAL_SRC / "veridist" / "statistics" / "distributions.py"
PYTHON = sys.executable

# The independent killer set. The project's own mpmath-oracle reference tests are
# the strongest mutators: they check cdf/sf/ppf/logpdf against 60-digit mpmath
# (a structurally independent implementation), so a flipped cdf/sf or negated ppf
# is caught against an absolute value, not a self-referential round-trip.
KILLER_TESTS = [
    str(ROOT / "python" / "tests" / "reference" / "test_unified_distribution_reference.py"),
    str(ROOT / "python" / "tests" / "reference" / "test_scale_cdf_error_reference.py"),
    str(ROOT / "quality_audit" / "tests" / "reference"),
    str(ROOT / "quality_audit" / "tests" / "edge_cases"),
    str(ROOT / "quality_audit" / "tests" / "statistical"),
]

MUTATIONS_BY_NAME = {
    "cdf := 1 - cdf": "cdf",
    "sf := cdf": "sf",
    "logpdf *= 2": "logpdf",
    "ppf := -ppf": "ppf",
}


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build_mutated_text(orig: str, kind: str) -> str | None:
    """Return the file text with the *real* `def <kind>` renamed to `_mut_orig_<kind>`
    and a corrupting wrapper of the same name added right after it, or None on failure.

    These functions are preceded by `@overload` stubs (bodies of `...`); we must target
    the concrete implementation, i.e. the last `def <kind>(` whose body is not `...`.
    """
    starts = [m.start() for m in re.finditer(rf"(?m)^def {kind}\(", orig)]
    if not starts:
        return None
    # Pick the definition whose body is a real implementation (contains a `return`),
    # which is the last one and never just `...`.
    func_src = None
    for s in starts:
        body = orig[s : orig.find("\ndef ", s)]
        if "return" in body:
            func_src = body
            break
    if func_src is None:
        return None
    renamed = func_src.replace(f"def {kind}(", f"def _mut_orig_{kind}(", 1)
    if kind in ("cdf", "logpdf"):
        wrap = (
            f"def {kind}(*args, **kwargs):\n"
            f"    _r = _mut_orig_{kind}(*args, **kwargs)\n"
            f"    import numpy as _np\n"
            f"    return (1.0 - _r) if {kind!r}=='cdf' else (2.0 * _r)\n"
        )
    elif kind == "sf":
        wrap = (
            f"def sf(*args, **kwargs):\n"
            f"    return _mut_orig_cdf(*args, **kwargs)\n"
        )
    else:  # ppf
        wrap = (
            f"def ppf(*args, **kwargs):\n"
            f"    _r = _mut_orig_ppf(*args, **kwargs)\n"
            f"    import numpy as _np\n"
            f"    return -_r\n"
        )
    return orig.replace(func_src, renamed + "\n\n" + wrap, 1)


def run_killer_set() -> tuple[int, int]:
    script = (
        "import sys, os, subprocess, re\n"
        f"sys.path.insert(0, {str(REAL_SRC)!r})\n"
        f"tests = {KILLER_TESTS!r}\n"
        "cmd = [sys.executable, '-m', 'pytest'] + tests + ['-p', 'no:cacheprovider', '-o', 'addopts=', '-q']\n"
        "env = {**os.environ, 'PYTHONPATH': " + repr(str(REAL_SRC)) + "}\n"
        "p = subprocess.run(cmd, capture_output=True, text=True, env=env)\n"
        "out = p.stdout + p.stderr\n"
        "passed = failed = 0\n"
        "for line in reversed(out.splitlines()):\n"
        "    if 'passed' in line and 'in' in line:\n"
        "        m = re.search(r'(\\d+) passed', line); passed = int(m.group(1)) if m else 0\n"
        "        m = re.search(r'(\\d+) (?:failed|error)', line); failed = int(m.group(1)) if m else 0\n"
        "        break\n"
        "print('RESULT', passed, failed)\n"
    )
    r = subprocess.run([PYTHON, "-c", script], cwd=ROOT, capture_output=True, text=True, timeout=600)
    m = re.search(r"RESULT (\d+) (\d+)", r.stdout)
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


def main() -> None:
    print("=== Audit-scoped mutation testing ===")
    print("mutmut 3.7.0 cannot run natively on Windows. This harness rewrites one")
    print("function's body in the real source file, runs the independent killer set,")
    print("and restores the original in a finally block (bytes verified).")
    print()

    orig_text = DISTS.read_text(encoding="utf-8")
    orig_sha = _sha(DISTS)
    base_passed, base_failed = run_killer_set()
    print(f"Baseline (real source): {base_passed} passed, {base_failed} failed")
    print()

    results = []
    for name, kind in MUTATIONS_BY_NAME.items():
        mutated = build_mutated_text(orig_text, kind)
        if mutated is None or mutated == orig_text:
            results.append((name, None))
            print(f"  [EDIT-ERR] {name}: could not build mutant")
            continue
        DISTS.write_text(mutated, encoding="utf-8")
        try:
            passed, failed = run_killer_set()
        finally:
            DISTS.write_text(orig_text, encoding="utf-8")
        restored_ok = _sha(DISTS) == orig_sha
        killed = failed > base_failed
        results.append((name, killed))
        flag = "KILLED" if killed else "SURVIVED"
        note = "" if restored_ok else "  !! RESTORE FAILED !!"
        print(f"  [{flag:8s}] {name}: {passed} passed, {failed} failed (baseline {base_failed}){note}")

    decided = [r for r in results if r[1] is not None]
    killed = sum(1 for _, k in decided if k)
    total = len(decided)
    score = killed / total if total else 0.0
    print()
    print(f"Mutation score (source-level mutants): {killed}/{total} = {score:.2f}")
    survived = [n for n, k in decided if not k]
    if survived:
        print("Survived mutants (findings — independent tests did not catch these):")
        for s in survived:
            print(f"  - {s}")
    else:
        print("No source-level mutants survived: the independent oracle caught every fault.")
    print()
    print(f"Source file restored and verified: sha256 match = {_sha(DISTS) == orig_sha}")


if __name__ == "__main__":
    main()
