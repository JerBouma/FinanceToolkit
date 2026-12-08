"""
Maths in the prose of a docstring is marked as $$...$$ and written in the formula grammar
(tests/formula_grammar.py), so that the documentation renders exactly what is marked and
leaves the rest as text. The formula lines, the sections on arguments, library functions and
data sets, the example and its table are not prose.
"""

import ast
import re

import pytest

from tests.formula_grammar import RELATIONS, check_formula_line
from tests.test_docstring_formulas import (
    PACKAGE,
    get_formula_line_numbers,
)

# Sections that describe the arguments and results, or name library functions and data sets, rather than explain
# the method.
SKIPPED_SECTIONS = {
    "Args:",
    "Returns:",
    "Raises:",
    "Yields:",
    "Keys:",
    "Attributes:",
    "Referenced against:",
    "Shares similar logic:",
    "Data source:",
}
MARKER = re.compile(r"\$\$(.*?)\$\$")
BRACKETS = re.compile(r"\([^()]*\)")
CODE = re.compile(r"`[^`]*`")
URL = re.compile(r"https?://\S+")
# Code-style maths and symbols that belong inside a marker.
UNMARKED = re.compile(
    r"(?<![A-Za-z])(?:hat|bar|tilde|sqrt|exp|ln|sum|SUM|MAX|MIN|SQRT)\("
    r"|ddof ?="
    r"|//"
    r"|(?<![A-Za-z0-9_.])[A-Za-z]+_(?:\{[^}]*\}|[A-Za-z0-9]+|\()"
)


def get_prose_line_numbers(docstring: str) -> list[int]:
    """
    The line numbers of the prose of a docstring: every line except the formula lines (the
    bullets after a paragraph that ends with a colon and mentions a formula or is followed by an
    equation), the argument sections, the code block of the example and the table after
    "Which returns:".
    """
    lines = docstring.splitlines()
    formula_lines = {
        number
        for numbers in get_formula_line_numbers(docstring, steps=True)
        for number in numbers
    }
    prose: list[int] = []
    in_section = in_code = False

    for number, line in enumerate(lines):
        stripped = line.strip()
        if stripped == "Which returns:":
            break
        if stripped.startswith("```"):
            in_code = not in_code
            continue
        # A section runs over its indented lines and, for the library references, its bullets.
        if line and not line.startswith((" ", "- ")):
            in_section = stripped in SKIPPED_SECTIONS
        elif not line:
            in_section = in_section and lines[number - 1].startswith(" ")
        if stripped and number not in formula_lines and not in_section and not in_code:
            prose.append(number)

    return prose


def get_prose(docstring: str) -> list[str]:
    """The lines of prose of a docstring, stripped."""
    lines = docstring.splitlines()

    return [lines[number].strip() for number in get_prose_line_numbers(docstring)]


def check_marked(text: str) -> list[str]:
    """The reasons the content of a marker breaks the grammar; an expression without a relation is allowed."""
    # A relation inside brackets, such as the index of sum(i=1..N, x_i), does not make the text an equation.
    top_level = text
    while BRACKETS.search(top_level):
        top_level = BRACKETS.sub("", top_level)
    equation = (
        text if any(relation in top_level for relation in RELATIONS) else f"{text} = 0"
    )

    return check_formula_line(equation)


def check_line(line: str) -> list[str]:
    """
    The problems of one line of prose: a marker that does not close on the same line, marked
    text outside the grammar and maths outside a marker.
    """
    if line.count("$$") % 2:
        return [f"a $$ that does not close on the same line in {line!r}"]
    problems = [
        f"$${marked}$$ -> {'; '.join(reasons)}"
        for marked in MARKER.findall(line)
        if (reasons := check_marked(marked))
    ]
    text = URL.sub(" ", CODE.sub(" ", MARKER.sub(" ", line)))
    problems += [
        f"{match.group()!r} is maths outside $$...$$ in {text[max(match.start() - 40, 0) : match.end() + 40]!r}"
        for match in UNMARKED.finditer(text)
    ]

    return problems


def get_prose_failures() -> dict[str, list[str]]:
    """Every function of the package with prose that breaks the rules, with the problems."""
    failures: dict[str, list[str]] = {}

    for path in sorted(PACKAGE.rglob("*.py")):
        if "mcp_server" in path.parts:
            continue
        relative = path.relative_to(PACKAGE.parent).as_posix()
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                continue
            docstring = ast.get_docstring(node) or ""
            problems = [
                problem for line in get_prose(docstring) for problem in check_line(line)
            ]
            if problems:
                failures[f"{relative}::{node.name}"] = problems

    return failures


def test_the_maths_in_docstring_prose_is_marked():
    failures = get_prose_failures()

    assert not failures, "\n".join(
        f"{name}\n    " + "\n    ".join(problems) for name, problems in failures.items()
    )


@pytest.mark.parametrize(
    "line, problems",
    [
        ("The residuals $$e = y - X * hat(beta)$$ give the variance.", 0),
        ("with $$Highest High_t$$ the highest high up to t", 0),
        ("$$n$$ (for $$H = 0.5$$) and $$hat(Gamma_2)$$", 0),
        ("The residuals e = y - X * hat(beta) give the variance.", 1),
        ("with Highest High_t the highest high", 1),
        ("the sample standard deviation (ddof=1) over n // 2", 2),
        ("the standard deviation (ddof = 0)", 1),
        ("the SQRT(252) and the sum(x) of r_{t-1}", 3),
        ("the `short_window` argument, see https://example.com/a_t", 0),
        ("a marker $$\\hat{\\beta}$$ in LaTeX", 1),
        ("an unclosed $$sigma", 1),
        ("the sum $$sum(i=1..N, w_i^2)$$ of the squared weights", 0),
        ("a chain $$0 < rho < 1$$", 1),
        ("the forecast a + b * Return_(t-1)", 1),
    ],
)
def test_a_line_is_checked_for_unmarked_maths(line, problems):
    assert len(check_line(line)) == problems


def test_the_prose_leaves_out_formula_lines_arguments_and_the_example():
    docstring = (
        "The ratio uses sigma_t.\n\nThe formula is as follows:\n\n- R = hat(beta) / sigma_t\n\n"
        "Args:\n    ddof (int): n_obs.\n\nData source:\n- OECD, Dashboard (DSD_HH@DF_HH):\n  https://x.org\n\n"
        "Notes:\n    A note on r_t.\n\n"
        "```python\nx = hat(y)\n```\n\nWhich returns:\n\n| r_t |"
    )

    assert get_prose(docstring) == [
        "The ratio uses sigma_t.",
        "The formula is as follows:",
        "Notes:",
        "A note on r_t.",
    ]
