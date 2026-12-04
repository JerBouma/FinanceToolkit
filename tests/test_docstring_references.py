"""Every method the documentation renders names where it comes from: a paper or book, a library it
was checked against or shares its logic with, or the publisher of its data."""

import ast
import pathlib
import re

import pytest

PACKAGE = pathlib.Path(__file__).parent.parent / "financetoolkit"
EXEMPTIONS_FILE = pathlib.Path(__file__).parent / "reference_exemptions.txt"

# The section headers the documentation renders as references (Paper, Library and Source), each
# alone on its line and followed by bullets.
REFERENCE_HEADER = re.compile(
    r"(For more information[^:]*:|References:|Referenced against:|Shares similar logic:|Data source:)"
)


def has_references(docstring: str) -> bool:
    """True when a reference header on a line of its own is followed by at least one bullet."""
    lines = [line.strip() for line in docstring.splitlines()]

    for index, line in enumerate(lines):
        if REFERENCE_HEADER.fullmatch(line):
            following = [later for later in lines[index + 1 :] if later]
            if following and following[0].startswith("- "):
                return True

    return False


def get_methods_without_references() -> list[str]:
    """Every public method of a controller class whose docstring has no reference section."""
    missing = []

    for path in sorted(PACKAGE.rglob("*_controller.py")):
        if "mcp_server" in path.parts:
            continue
        for node in ast.parse(path.read_text()).body:
            if not isinstance(node, ast.ClassDef):
                continue
            for method in node.body:
                if (
                    isinstance(method, ast.FunctionDef)
                    and method.name.startswith(("get_", "collect_"))
                    and not has_references(ast.get_docstring(method) or "")
                ):
                    missing.append(
                        f"{path.relative_to(PACKAGE.parent).as_posix()}::{method.name}"
                    )

    return missing


MISSING = get_methods_without_references()
EXEMPTIONS = {
    line.strip()
    for line in EXEMPTIONS_FILE.read_text().splitlines()
    if line.strip() and not line.startswith("#")
}


def test_every_method_names_its_references():
    new = sorted(set(MISSING) - EXEMPTIONS)

    assert not new, (
        "These methods have no References, Referenced against, Shares similar logic or Data source:\n"
        + "\n".join(new)
    )


def test_the_exemptions_only_hold_methods_without_references():
    fixed = sorted(EXEMPTIONS - set(MISSING))

    assert not fixed, (
        "These now name their references; remove them from reference_exemptions.txt:\n"
        + "\n".join(fixed)
    )


@pytest.mark.parametrize(
    "docstring, expected",
    [
        (
            "Text.\n\nFor more information, see the following sources:\n\n- Author (2020). Title.",
            True,
        ),
        (
            "Text.\n\nReferenced against:\n- TA-Lib, RSI: https://ta-lib.org/functions/rsi.html",
            True,
        ),
        (
            "Text.\n\nData source:\n- Federal Reserve, Effective Federal Funds Rate (DFF): https://fred.stlouisfed.org",
            True,
        ),
        (
            "Text.\n\nFor more information, see the documentation of the\nsource:\n\n- Author",
            False,
        ),
        ("Text.\n\nReferences:\n\nArgs:\n    x", False),
        ("No references at all.", False),
    ],
)
def test_a_reference_section_is_a_header_with_bullets(docstring, expected):
    assert has_references(docstring) is expected
