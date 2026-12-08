"""The repository HEAD binding shared by the scale evidence tests.

Every evidence artifact binds a measured run to a commit; these tests resolve
the HEAD of the checkout they run in and hand it to the checkers.  A git
failure must surface as a clear error naming the repository and the git
message, never as a bare ``CalledProcessError`` from deep inside a test.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

REPO = Path(__file__).parents[3]


class EvidenceHeadError(RuntimeError):
    """The HEAD commit of the repository could not be resolved."""


def head(repo: Path = REPO) -> str:
    """Return the HEAD commit SHA of ``repo``, resolved with git.

    Raises ``EvidenceHeadError`` with a readable message when git cannot be
    run, refuses, or answers with an empty SHA.
    """
    try:
        completed = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError as error:
        raise EvidenceHeadError(f"cannot run git to resolve HEAD of {repo}: {error}") from error
    if completed.returncode != 0:
        detail = completed.stderr.strip() or f"exit status {completed.returncode}"
        raise EvidenceHeadError(f"git rev-parse HEAD failed for {repo}: {detail}")
    sha = completed.stdout.strip()
    if not sha:
        raise EvidenceHeadError(f"git rev-parse HEAD for {repo} returned an empty SHA")
    return sha
