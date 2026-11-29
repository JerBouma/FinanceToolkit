"""The analyses the server offers as prompts."""

import asyncio
import re

import pytest
from mcp.shared.memory import create_connected_server_and_client_session

from financetoolkit.mcp_server import mcp_controller
from financetoolkit.mcp_server.registry import prompts_model


async def _prompts_and_tools():
    async with create_connected_server_and_client_session(
        mcp_controller.mcp._mcp_server
    ) as client:
        prompts = (await client.list_prompts()).prompts
        texts = {}
        for prompt in prompts:
            arguments = {
                argument.name: "X" for argument in prompt.arguments if argument.required
            }
            rendered = await client.get_prompt(prompt.name, arguments)
            texts[prompt.name] = rendered.messages[0].content.text
        tools = (await client.list_tools()).tools
    return prompts, texts, tools


def test_every_prompt_names_tools_and_indicators_that_exist():
    prompts, texts, tools = asyncio.run(_prompts_and_tools())
    indicators = {
        tool.name: set(re.findall(r"get_[a-z0-9_]+", str(tool.inputSchema)))
        for tool in tools
    }

    assert [prompt.name for prompt in prompts] == [
        "company_analysis",
        "financial_strength",
        "portfolio_check",
        "economy_check",
        "week_ahead",
    ]
    for name, text in texts.items():
        # Every "tool get_indicator" and every indicator of a "tool with indicator=[...]"
        # list must be an indicator of that tool.
        for tool, indicator in re.findall(r"\b([a-z_]+) (get_[a-z0-9_]+)", text):
            if tool in indicators:
                assert indicator in indicators[tool], (name, tool, indicator)
        for tool, listed in re.findall(
            r"\b([a-z_]+) with indicator=\[([^\]]+)\]", text
        ):
            for indicator in re.findall(r"get_[a-z0-9_]+", listed):
                assert indicator in indicators[tool], (name, tool, indicator)
        assert set(re.findall(r"get_[a-z0-9_]+", text)) <= set().union(
            *indicators.values()
        ), name


def test_a_prompt_fills_its_arguments_and_the_defaults_of_those_left_out():
    prompt = prompts_model.build_prompts(
        [
            {
                "name": "check",
                "description": "A check.",
                "arguments": [
                    {
                        "name": "tickers",
                        "description": "The tickers.",
                        "required": True,
                    },
                    {
                        "name": "weights",
                        "description": "The weights.",
                        "default": "equal weights",
                    },
                ],
                "text": "Check {tickers} with {weights}.",
            }
        ],
        rules="Read the notes.",
    )[0]

    assert [(argument.name, argument.required) for argument in prompt.arguments] == [
        ("tickers", True),
        ("weights", False),
    ]
    rendered = asyncio.run(prompt.render({"tickers": "AAPL", "weights": " "}))
    assert rendered[0].content.text == "Check AAPL with equal weights. Read the notes."
    with pytest.raises(ValueError, match="tickers"):
        asyncio.run(prompt.render({}))


def test_every_prompt_ends_with_the_rules_for_the_answer():
    _, texts, _ = asyncio.run(_prompts_and_tools())

    for text in texts.values():
        assert "read the _notes of every answer" in text
        assert text.endswith("do not recommend buying or selling.")


def test_a_prompt_needs_at_most_its_subject_and_defaults_the_rest():
    prompts, _, _ = asyncio.run(_prompts_and_tools())

    for prompt in prompts:
        required = [argument.name for argument in prompt.arguments if argument.required]
        assert set(required) <= {"ticker", "tickers"}, prompt.name
        assert len(required) <= 1, prompt.name
