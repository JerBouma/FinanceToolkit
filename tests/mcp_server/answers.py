"""Reads the answers of the MCP tools in the tests."""

import asyncio
import json

from mcp.server.fastmcp.exceptions import ToolError


def answer_text(tool: str, arguments: dict) -> str:
    """
    The text of a tool's answer, or of its refusal: a refused call (an unknown indicator, an
    invalid value) raises a ToolError, which a client receives flagged as an error.
    """
    from financetoolkit.mcp_server import mcp_controller  # noqa: PLC0415

    try:
        return asyncio.run(mcp_controller.mcp.call_tool(tool, arguments))[0].text
    except ToolError as refusal:
        return str(refusal)


def records(table: dict) -> list[dict]:
    """A table of an answer ({"columns": [...], "rows": [[...], ...]}) as records."""
    return [dict(zip(table["columns"], row, strict=True)) for row in table["rows"]]


def read_answer(text: str):
    """
    An answer with each table as records: a list of records for a table alone, else the
    answer with the table's records under "data" next to its _notes and _sources, and a
    table per name for an answer of several tables (or of several indicators, each read the
    same way). The _calculated_by statement is left out: tests/mcp_server/test_calculated_by.py
    checks it.
    """
    return _read(json.loads(text))


def _read(answer):
    """An answer, or the answer of one indicator in a call of several, with its tables as
    records."""
    if not isinstance(answer, dict):
        return answer
    if "columns" in answer and "rows" in answer:
        rest = {
            key: value
            for key, value in answer.items()
            if key not in ("columns", "rows", "_calculated_by")
        }
        return {"data": records(answer), **rest} if rest else records(answer)

    return {
        key: _read(value) if isinstance(value, dict) else value
        for key, value in answer.items()
        if key != "_calculated_by"
    }
