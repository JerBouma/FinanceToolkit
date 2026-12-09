"""File Encoding Tests"""

# A text file read without an encoding takes the system's: cp1252 on most Windows installs,
# which fails on a character such as the subscript in a docstring and misreads others. Every
# text read and write in the package names its encoding.

import ast
import pathlib

import financetoolkit

PACKAGE = pathlib.Path(financetoolkit.__file__).parent


def _is_text_mode(call: ast.Call) -> bool:
    mode = next(
        (keyword.value for keyword in call.keywords if keyword.arg == "mode"),
        call.args[1] if len(call.args) > 1 else None,
    )
    return not (
        isinstance(mode, ast.Constant)
        and isinstance(mode.value, str)
        and "b" in mode.value
    )


def _calls_without_encoding(path: pathlib.Path) -> list[str]:
    found = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if not isinstance(node, ast.Call) or any(
            keyword.arg == "encoding" for keyword in node.keywords
        ):
            continue
        function = node.func
        builtin_open = isinstance(function, ast.Name) and function.id == "open"
        path_text = isinstance(function, ast.Attribute) and function.attr in (
            "read_text",
            "write_text",
        )
        if (builtin_open and _is_text_mode(node)) or path_text:
            found.append(f"{path.relative_to(PACKAGE)}:{node.lineno}")

    return found


def test_every_text_file_is_read_and_written_with_an_encoding():
    found = [
        location
        for path in sorted(PACKAGE.rglob("*.py"))
        for location in _calls_without_encoding(path)
    ]

    assert found == []
