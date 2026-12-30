# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""An exemption from the blind-except rule says why the place is exempt.

Ruff's ``BLE001`` refuses a handler that catches everything, unless it raises again or logs the
traceback. A directive that lifts the rule is all that is left of the question "may this place
catch everything?", and ruff accepts it with no answer. The answer is what a later reader checks
the handler against, so it stands on the same line.
"""

import io
import re
import subprocess
import tokenize

from tests.support.source_tree import REPO_ROOT, source_text

_RULE = "BLE001"
_DIRECTIVE = re.compile(
    r"noqa:\s*(?P<codes>[A-Z]+\d+(?:[,\s]+[A-Z]+\d+)*)(?P<rest>.*)", re.IGNORECASE
)
_REASON = re.compile(r"\s*[-–—]\s+\S+\s+\S+")


def _exemptions() -> list[tuple[str, int, str, str]]:
    """Each directive of a tracked Python file that names the rule: file, line, comment, rest."""
    tracked = subprocess.run(
        ["git", "ls-files", "-z", "*.py"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    ).stdout.split("\0")
    found = []
    for name in filter(None, tracked):
        path = REPO_ROOT / name
        if not path.is_file() or _RULE not in (text := source_text(path)):
            continue
        for token in tokenize.generate_tokens(io.StringIO(text).readline):
            if token.type != tokenize.COMMENT:
                continue
            directive = _DIRECTIVE.search(token.string)
            if directive is not None and _RULE in directive["codes"].upper():
                found.append((name, token.start[0], token.string, directive["rest"]))
    return found


def test_every_blind_except_exemption_gives_its_reason() -> None:
    exemptions = _exemptions()
    assert exemptions, f"no `noqa: {_RULE}` was found at all: the scan reads the wrong files"

    unexplained = [
        f"{name}:{line}: {comment}"
        for name, line, comment, rest in exemptions
        if not _REASON.match(rest)
    ]

    assert not unexplained, (
        "These handlers catch everything and do not say why:\n  "
        + "\n  ".join(unexplained)
        + f"\nAfter the code, write a dash and why this place may catch everything "
        f"(`# noqa: {_RULE} - <why>`), or name the errors that can come here and drop the directive."
    )
