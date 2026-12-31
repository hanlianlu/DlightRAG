# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Which test files a push runs: those the change can break, found by what they import and by what they name; and when the run
before it leaves nothing to do."""

import pytest

from scripts.push_check import Run, affected_tests

_SOURCES = {
    "src/app/core.py": "VALUE = 1\n",
    "src/app/service.py": "from app.core import VALUE\n",
    "src/app/page.py": "from .service import VALUE\n",
    "src/app/far.py": "from app.page import VALUE\n",
    "src/app/skills/scripts/walk.py": "WALK = 1\n",
    "src/app/skills/scripts/pkg/__init__.py": "",
    "src/app/skills/scripts/pkg/alpha.py": "ALPHA = 1\n",
    "src/app/skills/scripts/pkg/beta.py": "from .alpha import ALPHA\nBETA = ALPHA\n",
    "src/app/skills/scripts/pkg/gamma.py": "from .beta import BETA\n",
    "tests/support/rig.py": "from app.core import VALUE\n",
    "tests/support/world.py": "from tests.support.rig import VALUE\n",
    "tests/unit/test_core.py": "import app.core\n",
    "tests/unit/test_service.py": "import app.service\n",
    "tests/unit/test_page.py": "import app.page\n",
    "tests/unit/test_far.py": "import app.far\n",
    "tests/unit/test_world.py": "from tests.support import world\n",
    "tests/unit/test_walk.py": 'walk = script("walk")\n',
    "tests/unit/test_beta.py": 'beta = script("pkg.beta")\n',
    "tests/unit/test_gamma.py": "from pkg import gamma as gm\n",
    "tests/unit/test_unrelated.py": 'x = "beta"\ny = "alpha"\n',
    "tests/unit/test_compose.py": 'text = read("docker-compose.yml")\n',
    "tests/integration/test_core_pg.py": "import app.core\n",
}


@pytest.mark.parametrize(
    ("changed", "tests"),
    [
        # what imports it, what imports that, and what reaches it through tests/support at any distance
        ("src/app/core.py", {"unit/test_core", "unit/test_service", "unit/test_world", "integration/test_core_pg"}),
        ("src/app/page.py", {"unit/test_page", "unit/test_far"}),
        ("tests/support/rig.py", {"unit/test_world"}),
        ("tests/unit/test_far.py", {"unit/test_far"}),
        # no import reaches these: the tests that write their name
        ("src/app/skills/scripts/walk.py", {"unit/test_walk"}),
        ("src/app/skills/scripts/pkg/beta.py", {"unit/test_beta", "unit/test_gamma"}),
        ("src/app/skills/scripts/pkg/alpha.py", {"unit/test_beta", "unit/test_gamma"}),
        ("docker-compose.yml", {"unit/test_compose"}),
        ("docs/unnamed.md", set()),
        # what a test stands on without importing it
        ("tests/integration/conftest.py", {"integration/test_core_pg"}),
        ("uv.lock", {path[6:-3] for path in _SOURCES if "/test_" in path}),
    ],
)  # fmt: skip
def test_a_change_runs_the_tests_it_can_break(changed: str, tests: set[str]) -> None:
    found = affected_tests([changed], _SOURCES)
    assert set(found) == {f"tests/{name}.py" for name in tests}
    assert set(found.values()) <= {changed}


def test_a_run_answers_for_the_next_where_nothing_changed_and_nothing_failed() -> None:
    assert Run("tree1", every=False).answers("tree1", every=False)
    assert Run("tree1", every=True).answers("tree1", every=True)
    # some tests are not all of them, a failure stays to be mended, and other files are another run
    assert not Run("tree1", every=False).answers("tree1", every=True)
    assert not Run("tree1", every=True, failed=["tests/a.py"]).answers("tree1", every=False)
    assert not Run("tree1", every=True).answers("tree2", every=False)
