#!/usr/bin/env python3
# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Run what a push has to pass: the checks that read the whole repository, and the tests the change can break.

    uv run python scripts/push_check.py                 # what this branch adds to origin/main, and what is not committed
    uv run python scripts/push_check.py --list          # the test files, and why each is run, without running them
    uv run python scripts/push_check.py --all           # every unit test, once, before a release or a deployment

`tests/contracts` holds the checks that read the whole repository; each runs on every push, so a rule put there is kept by
nobody's memory. The others are chosen by what they import: a test file is run where it changed, where it imports a changed
module or a module that imports one, where that reaches it through `tests/support`, and where it names a changed file that no
import reaches (a Skill's script, a catalogue, a workflow). A `conftest.py` reaches every test below it and `uv.lock` every
test there is. The integration tests need PostgreSQL and are named, not run.

The pre-push hook of `.pre-commit-config.yaml` runs this, and Git refuses the push where it fails. No test is run twice for
nothing: a run leaves behind the tree it read and what failed in it, for every worktree of the clone, and the next one runs
what changed since and what failed. So a check before the commit is the one the push would make.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import subprocess
import sys
import tempfile
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
CONTRACTS = "tests/contracts"
#: The directories a module's dotted name starts under.
_SOURCES = ("src/", "packages/memory/src/", "packages/mineru/src/", "packages/observability/src/")
#: Three quarters of the machine: whoever pushes goes on working meanwhile.
_WORKERS = str(max(2, (os.process_cpu_count() or 4) * 3 // 4))
#: A file name so common that a test naming it says nothing of the one that changed.
_COMMON = frozenset({"__init__.py", "README.md", "conftest.py"})


def git(*args: str, index: str | None = None) -> list[str]:
    env = os.environ | ({"GIT_INDEX_FILE": index} if index else {})
    done = subprocess.run(  # noqa: S603 - fixed argv
        ["git", *args],  # noqa: S607 - the operator's own git
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    return done.stdout.splitlines()


def working_tree() -> str:
    "The id Git would give the files as they stand, committed or not."
    with tempfile.TemporaryDirectory() as scratch:
        index = str(Path(scratch) / "index")
        git("read-tree", "HEAD", index=index)
        git("add", "--all", index=index)
        return git("write-tree", index=index)[0]


@dataclass(frozen=True)
class Run:
    "What a run leaves behind: the tree it read, whether every unit test is known to hold there, and the test files that failed."

    tree: str
    every: bool
    failed: Sequence[str] = ()

    def answers(self, tree: str, *, every: bool) -> bool:
        "Whether a run over `tree` has nothing left to do: the same files, nothing failed, and every test known where all are asked."
        return self.tree == tree and not self.failed and (self.every or not every)


def record() -> Path:
    "Where the last run is kept: the directory every worktree of the clone shares, so what passed in one is pushed from another."
    return ROOT / git("rev-parse", "--git-common-dir")[0] / "push-check.json"


def last_run() -> Run | None:
    "The last run, or none: there was none, or Git no longer has the tree it read."
    if not record().is_file():
        return None
    run = Run(**json.loads(record().read_text(encoding="utf-8")))
    try:
        git("cat-file", "-e", run.tree)
    except subprocess.CalledProcessError:
        return None
    return run


def failures() -> list[str]:
    "The test files something failed in, as pytest keeps them (`--cache-clear` leaves this run's alone)."
    kept = ROOT / ".pytest_cache/v/cache/lastfailed"
    names = json.loads(kept.read_text(encoding="utf-8")) if kept.is_file() else {}
    return sorted({name.partition("::")[0] for name in names})


def changed_files() -> list[str]:
    "What the push adds (the range pre-commit hands its hooks), else what this branch adds to origin/main, committed or not."
    start, end = os.environ.get("PRE_COMMIT_FROM_REF"), os.environ.get("PRE_COMMIT_TO_REF")
    if start and end:
        return git("diff", "--name-only", f"{start}...{end}")
    base = git("merge-base", "origin/main", "HEAD")[0]
    return sorted(
        {*git("diff", "--name-only", base), *git("ls-files", "--others", "--exclude-standard")}
    )


def module_name(path: str) -> str:
    "The dotted name `path` is imported by."
    for source in _SOURCES:
        path = path.removeprefix(source)
    return path.removesuffix(".py").removesuffix("/__init__").replace("/", ".")


def imported(path: str, tree: ast.Module) -> set[str]:
    "Every dotted name the file's import statements could mean."
    package = module_name(path).split(".")
    if not path.endswith("/__init__.py"):
        package.pop()
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            above = package[: len(package) - node.level + 1] if node.level else []
            base = ".".join([*above, *([node.module] if node.module else [])])
            names |= {base, *(f"{base}.{alias.name}" for alias in node.names)}
    return names


def affected_tests(changed: Iterable[str], sources: Mapping[str, str]) -> dict[str, str]:
    """The test files `changed` can break, each with the changed file it is run for. `sources` is the text of every Python
    file by its path."""
    paths = {module_name(path): path for path in sources}
    importers: dict[str, set[str]] = defaultdict(set)
    for path, text in sources.items():
        for name in imported(path, ast.parse(text)):
            if name in paths:
                importers[paths[name]].add(path)
    found: dict[str, str] = {}
    for start in changed:
        reached = {start} if start in sources else set[str]()
        for _step in range(2):
            reached |= {user for path in reached for user in importers[path]}
        # Skill scripts load dynamically via `script(...)` rather than Python imports, so
        # sibling relative imports inside a subpackage (e.g. `scripts/engine/`) never reach
        # `tests/`; fall back to name matching over the whole reached closure in that case.
        named: set[str] = set()
        if not any(path.startswith("tests/") for path in reached):
            for target in reached or {start}:
                named |= _naming(target, sources)
        waiting = [path for path in reached | named if path.startswith("tests/support/")]
        reached |= named
        while waiting:
            for user in importers[waiting.pop()] - reached:
                reached.add(user)
                waiting += [user] if user.startswith("tests/support/") else []
        if PurePosixPath(start).name == "conftest.py":
            reached |= {
                path for path in sources if path.startswith(f"{PurePosixPath(start).parent}/")
            }
        for path in sources if start == "uv.lock" else reached:
            if path.startswith("tests/") and PurePosixPath(path).name.startswith("test_"):
                found.setdefault(path, start)
    return found


def _naming(changed: str, sources: Mapping[str, str]) -> set[str]:
    """The test files that write the name of a file no import reaches.

    Subpackage modules (whose parent contains ``__init__.py``, such as ``scripts/engine/*.py``)
    match only package-qualified references so common stems like ``lines`` or ``base`` do not
    pull in unrelated tests; standalone scripts match by stem, and non-Python files by name.
    """
    file = PurePosixPath(changed)
    if file.name in _COMMON or changed.startswith("tests/fixtures/"):
        return set()
    if file.suffix == ".py":
        parent = file.parent.name
        is_subpackage = str(file.parent / "__init__.py") in sources
        if is_subpackage:
            said = [
                f'"{parent}.{file.stem}"',
                f"'{parent}.{file.stem}'",
                f"import {parent}.{file.stem}\n",
                f"import {parent}.{file.stem} ",
                f"from {parent} import {file.stem}\n",
                f"from {parent} import {file.stem} ",
                f"from {parent}.{file.stem} import ",
            ]
        else:
            said = [
                f'"{file.stem}"',
                f"'{file.stem}'",
                f"import {file.stem}\n",
                f"import {file.stem} ",
            ]
    else:
        said = [file.name]
    return {
        path
        for path, text in sources.items()
        if path.startswith("tests/") and any(word in text for word in said)
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--list", action="store_true", help="name the test files and why, run none")
    parser.add_argument(
        "--all", action="store_true", help="run every unit test, not the reached ones"
    )
    args = parser.parse_args(argv)
    sources = {
        path: (ROOT / path).read_text(encoding="utf-8")
        for path in git("ls-files", "--cached", "--others", "--exclude-standard", "*.py")
        if (ROOT / path).is_file()
    }
    tree, last = working_tree(), last_run()
    if not args.list and last and last.answers(tree, every=args.all):
        print("push check: these files passed already")
        return 0
    found, every = affected_tests(changed_files(), sources), args.all
    reach = "test files the change can break"
    if last and (last.every or not args.all):
        since = affected_tests(git("diff", "--name-only", last.tree, tree), sources)
        since |= {path: "the last run, where it failed" for path in last.failed if path in sources}
        if args.all or len(since) <= len(found):
            found, every = since, last.every
            reach = "test files, for what changed since the last run and what failed in it"
    here = {p: w for p, w in found.items() if p.startswith("tests/unit/")}
    elsewhere = sorted(
        p for p in found if not p.startswith(("tests/unit/", "tests/contracts/", "tests/e2e/"))
    )
    if args.list:
        print("\n".join(f"{path}  for {why}" for path, why in sorted(here.items())))
    whole = args.all and not (last and last.every)
    chosen = ["tests/unit"] if whole else sorted(here)
    said = "every unit test" if whole else f"{len(here)} {reach}"
    print(f"push check: {CONTRACTS} and {said}", flush=True)
    if elsewhere:
        print(
            f"not run here, they need PostgreSQL: uv run pytest {' '.join(elsewhere)}", flush=True
        )
    if args.list:
        return 0
    if tree != git("rev-parse", "HEAD^{tree}")[0]:
        print("read with what is not committed yet, which a push leaves out", flush=True)
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "--tb=short",
        "-p",
        "no:warnings",
        "--cache-clear",
    ]
    done = subprocess.run([*command, "-n", _WORKERS, CONTRACTS, *chosen], cwd=ROOT, check=False)  # noqa: S603 - this interpreter
    failed = failures()
    if done.returncode == 0 or (done.returncode == 1 and failed):
        record().write_text(json.dumps(asdict(Run(tree, every, failed))), encoding="utf-8")
    if done.returncode:
        print(
            "\nThe push is refused. Each failure above says what does not hold: mend the change, or, where the rule itself is "
            "wrong, mend the rule in the same commit and say why. Then `make push-check`, and push again.",
            file=sys.stderr,
        )
    return done.returncode


if __name__ == "__main__":
    raise SystemExit(main())
