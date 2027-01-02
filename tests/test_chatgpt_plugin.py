"""Tests for the ChatGPT plugin package: it must build and pass the rules of the submission."""

import importlib.util
import json
import re
import zipfile
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def plugin_build():
    spec = importlib.util.spec_from_file_location(
        "chatgpt_plugin_build", ROOT / "plugins" / "chatgpt" / "build.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_package_passes_the_rules_of_the_submission(plugin_build):
    assert plugin_build.validate(plugin_build.files()) == []


def test_every_prompt_of_the_server_is_a_skill_with_its_calls(plugin_build):
    config = yaml.safe_load(
        (ROOT / "financetoolkit" / "mcp_server" / "config.yaml").read_text()
    )
    skills = plugin_build.generated_skills()

    assert {path.split("/")[1] for path in skills} == {
        prompt["name"].replace("_", "-") for prompt in config["prompts"]
    }
    for prompt in config["prompts"]:
        text = skills[f"skills/{prompt['name'].replace('_', '-')}/SKILL.md"]
        steps = re.split(r"\s(?=\d+\. )", " ".join(prompt["text"].split()))[1:]
        # Every numbered step of the prompt is in the skill, in order, and no placeholder is left.
        position = 0
        for step in steps:
            position = text.index(step.split()[1], position)
        assert re.search(r"\{\w+\}", text) is None


def test_the_zip_has_the_plugin_at_its_root_and_readable_files(plugin_build, tmp_path):
    target = tmp_path / "plugin.zip"
    assert plugin_build.build(target) == []

    with zipfile.ZipFile(target) as archive:
        names = archive.namelist()
        assert archive.testzip() is None
        assert {
            "plugin.json",
            "mcp.json",
            "assets/logo.png",
            "assets/icon.png",
            "skills/get-started/SKILL.md",
        } <= set(names)
        assert all(info.external_attr >> 16 == 0o644 for info in archive.infolist())
        assert json.loads(archive.read("mcp.json"))["mcpServers"]["finance-toolkit"][
            "url"
        ] == ("https://financetoolkit.jeroenbouma.com/mcp")


def test_a_checkout_with_crlf_line_endings_builds_the_same_package(
    plugin_build, tmp_path, monkeypatch
):
    # Git for Windows checks text files out with CRLF (core.autocrlf).
    expected = plugin_build.files()
    for name in ("plugin.json", "mcp.json", "skills/get-started/SKILL.md"):
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        text = (plugin_build.PLUGIN / name).read_bytes().replace(b"\r\n", b"\n")
        target.write_bytes(text.replace(b"\n", b"\r\n"))
    monkeypatch.setattr(plugin_build, "PLUGIN", tmp_path)

    package = plugin_build.files()

    assert plugin_build.validate(package) == []
    assert package == expected
    assert b"\r" not in package["skills/get-started/SKILL.md"]


def test_the_validator_rejects_what_the_submission_rejects(plugin_build):
    package = plugin_build.files()
    manifest = json.loads(package["plugin.json"])

    def problems_with(change) -> list[str]:
        changed = json.loads(json.dumps(manifest))
        change(changed)
        return plugin_build.validate(
            {**package, "plugin.json": json.dumps(changed).encode()}
        )

    assert problems_with(
        lambda m: m["extensions"]["com.openai"]["interface"].update(
            displayName="x" * 31
        )
    )
    assert problems_with(
        lambda m: m["extensions"]["com.openai"]["interface"].update(
            privacyPolicyURL="http://example.com"
        )
    )
    assert problems_with(lambda m: m.update(name="Finance Toolkit"))
    assert problems_with(
        lambda m: m["extensions"]["com.openai"]["interface"].update(
            brandColor="#EEEEEE"
        )
    )
    assert problems_with(
        lambda m: m["extensions"]["com.openai"]["review"]["test_cases"][
            "negative"
        ].pop()
    )
    assert plugin_build.validate({**package, "skills/bad/SKILL.md": b"no front matter"})


def test_the_codex_format_has_the_same_content_in_the_places_the_codex_format_reads(
    plugin_build,
):
    portable = plugin_build.files()
    codex = plugin_build.codex_files(portable)
    manifest = json.loads(codex[".codex-plugin/plugin.json"])
    connection = json.loads(codex[".mcp.json"])["mcpServers"]["finance-toolkit"]
    source = json.loads(portable["plugin.json"])["extensions"]["com.openai"]

    assert "plugin.json" not in codex and "mcp.json" not in codex
    assert "$schema" not in manifest
    assert (manifest["skills"], manifest["mcpServers"]) == ("./skills/", "./.mcp.json")
    assert manifest["interface"] == source["interface"]
    assert set(manifest["extensions"]["com.openai"]) == {
        "onboardingSkill",
        "review",
        "publication",
    }
    assert "type" not in connection
    assert (
        connection["extensions"]
        == json.loads(portable["mcp.json"])["mcpServers"]["finance-toolkit"][
            "extensions"
        ]
    )
    assert manifest["interface"]["logo"].removeprefix("./") in codex


def test_a_malformed_colour_is_a_problem_and_no_crash(plugin_build):
    package = plugin_build.files()
    manifest = json.loads(package["plugin.json"])
    manifest["extensions"]["com.openai"]["interface"]["brandColor"] = "teal"
    del manifest["extensions"]["com.openai"]["interface"]["brandColorDark"]

    problems = plugin_build.validate(
        {**package, "plugin.json": json.dumps(manifest).encode()}
    )

    assert "brandColor format" in problems and "brandColorDark format" in problems


def test_numbered_steps_split_in_sequence_only(plugin_build):
    text = "Do this. 1. Take limit=-5. 2. Use top 5. 3. Finish. Then say so."

    assert plugin_build.numbered_steps(text).split("\n\n") == [
        "Do this.",
        "1. Take limit=-5.",
        "2. Use top 5.",
        "3. Finish.",
        "Then say so.",
    ]
