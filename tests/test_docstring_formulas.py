"""Every formula in a docstring follows the grammar the documentation renders (tests/formula_grammar.py)."""

import ast
import pathlib

import pytest

from tests.formula_grammar import check_formula_line

PACKAGE = pathlib.Path(__file__).parent.parent / "financetoolkit"
FORMULA_INTRODUCTION = "the formula is as follows"
EXEMPTIONS_FILE = pathlib.Path(__file__).parent / "formula_exemptions.txt"


def get_formula_lines(docstring: str) -> list[str]:
    """
    The bullets under each "The formula is as follows:" of a docstring, with their continuation
    lines joined, so that every item is one formula line.
    """
    lines = docstring.splitlines()
    formulas: list[str] = []
    index = 0

    while index < len(lines):
        if lines[index].strip().lower().startswith(FORMULA_INTRODUCTION):
            index += 1
            while index < len(lines) and not lines[index].strip():
                index += 1
            current = ""
            while index < len(lines):
                stripped = lines[index].strip()
                if stripped.startswith("- "):
                    if current:
                        formulas.append(current)
                    current = stripped
                elif stripped and current and lines[index].startswith(" "):
                    current = f"{current} {stripped}"
                else:
                    break
                index += 1
            if current:
                formulas.append(current)
        index += 1

    return formulas


def get_formula_failures() -> dict[str, list[str]]:
    """Every function of the package with a formula line that breaks the grammar, with the reasons."""
    failures: dict[str, list[str]] = {}

    for path in sorted(PACKAGE.rglob("*.py")):
        if "mcp_server" in path.parts:
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                continue
            problems = [
                f"{line} -> {'; '.join(reasons)}"
                for line in get_formula_lines(ast.get_docstring(node) or "")
                if (reasons := check_formula_line(line))
            ]
            if problems:
                failures[
                    f"{path.relative_to(PACKAGE.parent).as_posix()}::{node.name}"
                ] = problems

    return failures


FAILURES = get_formula_failures()
EXEMPTIONS = {
    line.strip()
    for line in EXEMPTIONS_FILE.read_text().splitlines()
    if line.strip() and not line.startswith("#")
}


def test_every_formula_follows_the_grammar():
    new_failures = {
        name: problems for name, problems in FAILURES.items() if name not in EXEMPTIONS
    }

    assert not new_failures, "\n".join(
        f"{name}\n    " + "\n    ".join(problems)
        for name, problems in new_failures.items()
    )


def test_the_exemptions_only_hold_functions_that_still_fail():
    fixed = sorted(EXEMPTIONS - set(FAILURES))

    assert not fixed, (
        "These now follow the grammar; remove them from formula_exemptions.txt:\n"
        + "\n".join(fixed)
    )


@pytest.mark.parametrize(
    "docstring, expected",
    [
        (
            "Intro.\n\nThe formula is as follows:\n\n- A = B / C\n- D = E +\n  F\n\nArgs:\n    x",
            ["- A = B / C", "- D = E + F"],
        ),
        ("No formula here.\n\n- A = B", []),
    ],
)
def test_the_formula_lines_are_the_bullets_under_the_introduction(docstring, expected):
    assert get_formula_lines(docstring) == expected
