# ChatGPT plugin

The package behind the [Finance Toolkit in ChatGPT's plugin directory](https://chatgpt.com/plugins/plugin_asdk_app_6b23ddd0d210819196d330324292a37e). It holds no server of its own: `mcp.json` connects to the hosted Finance Toolkit server at `https://financetoolkit.jeroenbouma.com/mcp`, and each user signs in there with their own Financial Modeling Prep API key.

## Contents

- `plugin.json`: the manifest, with the listing text, the review test cases and the release notes.
- `mcp.json`: the connection to the hosted server (OAuth with dynamic client registration, as the server publishes it).
- `skills/get-started/SKILL.md`: the onboarding skill.
- The other skills are written from the prompts of the server in `financetoolkit/mcp_server/config.yaml` when the ZIP is built, so they follow the server.
- The icon is `plugins/claude/mcpb/finance_toolkit_icon.png`.

## Build

```bash
python plugins/chatgpt/build.py finance-toolkit-plugin.zip
```

This writes the portable-format ZIP and, next to it, `finance-toolkit-plugin-codex-format.zip`: the same package in the Codex format (`.codex-plugin/plugin.json` and `.mcp.json`), to upload instead when the dashboard refuses the first. The build checks the package against the rules of the submission (names, lengths, HTTPS URLs, icons, skills, test cases) and only writes the ZIP when it passes. Raise `version` in `plugin.json` for every new upload.

## Outside the ZIP

These belong in the dashboard, not in the package: the reviewer's sign-in details (a working Financial Modeling Prep API key), the demo recording URL and the domain verification. The verification token is served by the server from `/.well-known/openai-apps-challenge` once `FT_MCP_OPENAI_APPS_CHALLENGE` is set on it; the server reads the variable at start, so it needs a restart.
