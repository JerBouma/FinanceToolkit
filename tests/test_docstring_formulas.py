"""Every formula in a docstring follows the grammar the documentation renders (tests/formula_grammar.py)."""

import ast
import pathlib
import re

import pytest

from tests.formula_grammar import check_formula_line

PACKAGE = pathlib.Path(__file__).parent.parent / "financetoolkit"
FORMULA_INTRODUCTION = "formula"
SECTION = re.compile(r"[A-Z][a-z]+( [a-z]+)?:")
EXEMPTIONS_FILE = pathlib.Path(__file__).parent / "formula_exemptions.txt"


# The controllers whose docstrings explain a formula in steps (the documentation renders controller
# docstrings): there a paragraph that ends with a colon and is followed by an equation introduces
# formula lines without naming a formula ("What sets them apart is the deviation: ...:"). Other
# packages join as their docstrings are written this way.
STEP_MODULES = (
    "financetoolkit/technicals/",
    "financetoolkit/risk/value_at_risk/value_at_risk_controller",
)


def get_formula_line_numbers(docstring: str, steps: bool = False) -> list[list[int]]:
    """
    The line numbers of the formula lines of a docstring: the bullets after a paragraph that ends
    with a colon and mentions a formula ("The formula is as follows:", "The formula for the X is as
    follows, with ...:" over several lines) or, with `steps`, is followed by an equation, each
    bullet with its continuation lines.
    """
    lines = docstring.splitlines()
    formulas: list[list[int]] = []
    paragraph: list[str] = []
    index = 0

    while index < len(lines):
        stripped = lines[index].strip()
        if not stripped:
            paragraph = []
            index += 1
            continue
        introduction = " ".join([*paragraph, stripped]).lower()
        # A section such as Args: or Returns: is not an introduction, even when it mentions a formula.
        in_section = bool(paragraph) and SECTION.fullmatch(paragraph[0]) is not None
        following = next(
            (line.strip() for line in lines[index + 1 :] if line.strip()), ""
        )
        introduces = FORMULA_INTRODUCTION in introduction or (
            steps and following.startswith("- ") and " = " in following
        )
        if (
            not stripped.startswith("- ")
            and stripped.endswith(":")
            and introduces
            and not in_section
        ):
            index += 1
            while index < len(lines) and not lines[index].strip():
                index += 1
            current: list[int] = []
            while index < len(lines):
                bullet = lines[index].strip()
                if bullet.startswith("- "):
                    if current:
                        formulas.append(current)
                    current = [index]
                elif bullet and current and lines[index].startswith(" "):
                    current.append(index)
                else:
                    break
                index += 1
            if current:
                formulas.append(current)
            paragraph = []
            continue
        paragraph.append(stripped)
        index += 1

    return formulas


def get_formula_lines(docstring: str, steps: bool = False) -> list[str]:
    """The formula lines of a docstring, with their continuation lines joined into one line."""
    lines = docstring.splitlines()

    return [
        " ".join(lines[number].strip() for number in numbers)
        for numbers in get_formula_line_numbers(docstring, steps)
    ]


def uses_steps(relative: str) -> bool:
    """Whether the docstrings of a module (path from the repository root) explain formulas in steps."""
    return relative.startswith(STEP_MODULES) and relative.endswith("_controller.py")


def get_formula_failures() -> dict[str, list[str]]:
    """Every function of the package with a formula line that breaks the grammar, with the reasons."""
    failures: dict[str, list[str]] = {}

    for path in sorted(PACKAGE.rglob("*.py")):
        if "mcp_server" in path.parts:
            continue
        relative = path.relative_to(PACKAGE.parent).as_posix()
        steps = uses_steps(relative)
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                continue
            problems = [
                f"{line} -> {'; '.join(reasons)}"
                for line in get_formula_lines(ast.get_docstring(node) or "", steps)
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
        (
            "The formula for the spread is as follows,\nwith T the maturity:\n\n- S = Y_T - Y_2\n\nNotes:",
            ["- S = Y_T - Y_2"],
        ),
        ("The parameters are:\n\n- `window`: the number of periods", []),
    ],
)
def test_the_formula_lines_are_the_bullets_under_the_introduction(docstring, expected):
    assert get_formula_lines(docstring) == expected
