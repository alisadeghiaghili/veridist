"""Shared fixtures and path wiring for the independent Veridist quality audit.

This conftest lives under ``quality_audit/tests`` and is independent of the
project's own ``python/tests``. It guarantees that the audited package is the
working-tree 2.2.1 (shadowing any site-packages copy) by putting
``python/src`` at the front of ``sys.path`` before ``veridist`` is imported.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# --------------------------------------------------------------------------- path wiring
# quality_audit/tests/conftest.py  ->  repo/python/src  must precede site-packages.
_AUDIT_TESTS = Path(__file__).resolve().parent            # .../quality_audit/tests
_REPO_ROOT = _AUDIT_TESTS.parent.parent                    # .../verisidt-2.2.1
_SRC = _REPO_ROOT / "python" / "src"
if _SRC.is_dir():
    sys.path.insert(0, str(_SRC))

# --------------------------------------------------------------------------- sanity: assert we load 2.2.1
import veridist  # noqa: E402

AUDIT_PACKAGE_VERSION = veridist.__version__


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "slow: marks tests that take several seconds")
    config.addinivalue_line("markers", "scale: marks tests exercising veridist.scale")


@pytest.fixture(scope="session")
def audit_repo_root() -> Path:
    return _REPO_ROOT


@pytest.fixture(scope="session")
def audit_package_version() -> str:
    assert AUDIT_PACKAGE_VERSION == "2.2.1", (
        f"audit must target 2.2.1, got {AUDIT_PACKAGE_VERSION!r} from {veridist.__file__}"
    )
    return AUDIT_PACKAGE_VERSION
