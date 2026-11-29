"""
The analyses the MCP server offers as prompts.

A prompt is a ready-made start for a client: its text names the calls to make in order,
with the arguments that give correct answers. The texts live in config.yaml under
``prompts``; ``prompt_rules`` is added to the end of each.
"""

from __future__ import annotations

from functools import partial

from mcp.server.fastmcp.prompts.base import Prompt, PromptArgument


def fill_prompt(text: str, defaults: dict[str, str], **arguments: object) -> str:
    """
    Fills the arguments into a prompt's text; an empty or missing one takes its default.

    Args:
        text (str): The text, with {name} where an argument goes.
        defaults (dict[str, str]): Per argument the text used when it is left out.
        **arguments (object): The arguments the client passed.

    Returns:
        str: The text with every argument filled in.
    """
    given = {
        name: str(value).strip()
        for name, value in arguments.items()
        if value is not None
    }
    return text.format(
        **{name: given.get(name) or default for name, default in defaults.items()}
    )


def build_prompts(prompts: list[dict], rules: str = "") -> list[Prompt]:
    """
    Builds the prompts of the configuration.

    Args:
        prompts (list[dict]): Per prompt its name, title, description, arguments (each with
            a name, a description and either required: true or a default) and text.
        rules (str): The text added to the end of every prompt.

    Returns:
        list[Prompt]: The prompts, in the order of the configuration.
    """
    built = []
    for prompt in prompts:
        arguments = prompt.get("arguments", [])
        built.append(
            Prompt(
                name=prompt["name"],
                title=prompt.get("title"),
                description=" ".join(prompt["description"].split()),
                arguments=[
                    PromptArgument(
                        name=argument["name"],
                        description=argument.get("description"),
                        required=bool(argument.get("required", False)),
                    )
                    for argument in arguments
                ],
                fn=partial(
                    fill_prompt,
                    " ".join(f"{prompt['text']} {rules}".split()),
                    {
                        argument["name"]: str(argument.get("default", ""))
                        for argument in arguments
                    },
                ),
            )
        )
    return built
