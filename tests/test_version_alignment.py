"""Version Alignment Tests"""

# The package version is declared in three places that all reach users through a
# different channel: pyproject.toml (PyPI), the MCPB manifest (the desktop extension
# bundle) and server.json (the MCP registry). They have drifted apart before, which
# is invisible locally and confusing publicly, so this asserts they move together.

import json
import tomllib
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).parent.parent


def test_versions_are_aligned():
    pyproject_version = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text())[
        "project"
    ]["version"]

    manifest_version = json.loads(
        (
            PROJECT_ROOT / "financetoolkit" / "mcp_server" / "mcpb" / "manifest.json"
        ).read_text()
    )["version"]

    server_metadata = json.loads((PROJECT_ROOT / "server.json").read_text())
    server_versions = [server_metadata["version"]] + [
        package["version"] for package in server_metadata["packages"]
    ]

    assert (
        manifest_version == pyproject_version
    ), f"manifest.json ({manifest_version}) does not match pyproject.toml ({pyproject_version})"
    for server_version in server_versions:
        assert (
            server_version == pyproject_version
        ), f"server.json ({server_version}) does not match pyproject.toml ({pyproject_version})"

    # The bundle installs the pinned financetoolkit[mcp] from PyPI, so its pyproject.toml
    # has to name the version being released.
    bundle_project = tomllib.loads(
        (
            PROJECT_ROOT / "financetoolkit" / "mcp_server" / "mcpb" / "pyproject.toml"
        ).read_text()
    )["project"]
    assert (
        bundle_project["version"] == pyproject_version
    ), f"mcpb/pyproject.toml ({bundle_project['version']}) does not match pyproject.toml ({pyproject_version})"
    assert (
        f"financetoolkit[mcp]=={pyproject_version}" in bundle_project["dependencies"]
    ), f"mcpb/pyproject.toml does not pin financetoolkit[mcp]=={pyproject_version}"

    # The Claude directory follows the plugin's version: it has to rise with every release.
    plugin_version = json.loads(
        (
            PROJECT_ROOT
            / "plugins"
            / "financetoolkit"
            / ".claude-plugin"
            / "plugin.json"
        ).read_text()
    )["version"]
    assert (
        plugin_version == pyproject_version
    ), f"plugin.json ({plugin_version}) does not match pyproject.toml ({pyproject_version})"

    # The Gemini CLI extension shows its version in the extension gallery.
    gemini_version = json.loads((PROJECT_ROOT / "gemini-extension.json").read_text())[
        "version"
    ]
    assert (
        gemini_version == pyproject_version
    ), f"gemini-extension.json ({gemini_version}) does not match pyproject.toml ({pyproject_version})"

    # uv.lock records the project's own version too; the release builds from it.
    locked_version = next(
        package["version"]
        for package in tomllib.loads((PROJECT_ROOT / "uv.lock").read_text())["package"]
        if package["name"] == "financetoolkit"
    )
    assert (
        locked_version == pyproject_version
    ), f"uv.lock ({locked_version}) does not match pyproject.toml ({pyproject_version})"


def test_gemini_context_is_the_plugin_skill():
    # Gemini CLI and Claude get the same guidance: assets/skills/GEMINI.md is the plugin skill without
    # its frontmatter. Regenerate it by copying the skill's text after the second "---".
    skill = (
        PROJECT_ROOT
        / "plugins"
        / "financetoolkit"
        / "skills"
        / "financial-analysis"
        / "SKILL.md"
    ).read_text()
    body = skill.split("---\n", 2)[2].lstrip("\n")
    manifest = json.loads((PROJECT_ROOT / "gemini-extension.json").read_text())

    assert (PROJECT_ROOT / manifest["contextFileName"]).read_text() == body, (
        "assets/skills/GEMINI.md differs from plugins/financetoolkit/skills/financial-analysis/SKILL.md; "
        "copy the skill's text after its frontmatter into assets/skills/GEMINI.md"
    )


def test_bundle_manifest_lists_the_server_tools():
    # The bundle's manifest.json shows the tools in the MCP directories and Claude Desktop before
    # anything is installed, so it lists the server's tools with the same descriptions.
    config = yaml.safe_load(
        (PROJECT_ROOT / "financetoolkit" / "mcp_server" / "config.yaml").read_text()
    )
    manifest = json.loads(
        (
            PROJECT_ROOT / "financetoolkit" / "mcp_server" / "mcpb" / "manifest.json"
        ).read_text()
    )
    expected = [
        {"name": tool["tool_name"], "description": tool["description"]}
        for tool in config["tool_groups"] + config["utility_tools"]
    ]

    assert manifest["tools"] == expected
