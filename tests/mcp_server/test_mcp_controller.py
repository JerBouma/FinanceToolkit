"""MCP controller tests."""

import importlib
import sys
import types


def test_build_mcp_app_uses_global_cache_path(monkeypatch, tmp_path):
    """Ensure the MCP bootstrap points SQLite cache storage at the global config dir."""

    # Pre-imported so the real `mcp` is cached before the stub below replaces it.
    import fastmcp.server.dependencies  # noqa: F401

    captured = {}

    fastmcp_module = types.ModuleType("mcp.server.fastmcp")

    class StubFastMCP:
        def __init__(self, *args, **kwargs):
            pass

        def add_tool(self, *args, **kwargs):
            pass

    fastmcp_module.FastMCP = StubFastMCP
    server_module = types.ModuleType("mcp.server")
    server_module.fastmcp = fastmcp_module
    mcp_module = types.ModuleType("mcp")
    mcp_module.server = server_module
    monkeypatch.setitem(sys.modules, "mcp", mcp_module)
    monkeypatch.setitem(sys.modules, "mcp.server", server_module)
    monkeypatch.setitem(sys.modules, "mcp.server.fastmcp", fastmcp_module)
    # The modules are imported again against the stub. Through monkeypatch, the real modules
    # (and the package attributes pointing at them) come back afterwards; otherwise later tests in
    # the same worker would import a server built on the stub, which has no call_tool.
    import financetoolkit.mcp_server as mcp_server_package  # noqa: PLC0415

    for mod in [
        "financetoolkit.mcp_server.mcp_controller",
        "financetoolkit.mcp_server.registry.registry_controller",
        "financetoolkit.mcp_server.registry.tools_model",
    ]:
        name = mod.rsplit(".", 1)[1]
        if hasattr(mcp_server_package, name):
            monkeypatch.setattr(
                mcp_server_package, name, getattr(mcp_server_package, name)
            )
        monkeypatch.delitem(sys.modules, mod, raising=False)

    mcp_controller = importlib.import_module("financetoolkit.mcp_server.mcp_controller")

    class DummyProvider:
        def __init__(
            self,
            *,
            api_key,
            fred_api_key,
            cache_ttl,
            database_location,
            cache_enabled,
            excluded_sources,
        ):
            captured["api_key"] = api_key
            captured["fred_api_key"] = fred_api_key
            captured["cache_ttl"] = cache_ttl
            captured["database_location"] = database_location
            captured["cache_enabled"] = cache_enabled
            captured["excluded_sources"] = excluded_sources

    class DummyInspector:
        def __init__(self, *args, **kwargs):
            pass

    class DummyRegistry:
        def __init__(self, *args, **kwargs):
            pass

        def register_all_tools(self):
            return 0

    class DummyUtilityRegistry:
        def __init__(self, *args, **kwargs):
            pass

        def register_all_tools(self):
            return 0

    class DummyMCP:
        def __init__(self, *args, **kwargs):
            pass

        def add_prompt(self, prompt):
            pass

    monkeypatch.delenv("FINANCE_TOOLKIT_CACHE_DB", raising=False)
    monkeypatch.delenv("FINANCE_TOOLKIT_CACHE_ENABLED", raising=False)
    monkeypatch.delenv("MCP_TRANSPORT", raising=False)
    monkeypatch.setattr(
        mcp_controller.setup_model,
        "get_global_cache_db_path",
        lambda: tmp_path / "financetoolkit_cache.db",
    )
    monkeypatch.setattr(mcp_controller, "ToolkitProvider", DummyProvider)
    monkeypatch.setattr(mcp_controller, "ControllerInspector", DummyInspector)
    monkeypatch.setattr(mcp_controller, "ToolRegistry", DummyRegistry)
    monkeypatch.setattr(mcp_controller, "UtilityToolRegistry", DummyUtilityRegistry)
    monkeypatch.setattr(mcp_controller, "FastMCP", DummyMCP)

    mcp_controller._build_mcp_app()

    assert captured["database_location"] == str(tmp_path / "financetoolkit_cache.db")
    assert captured["cache_ttl"] > 0

    # No transport set means stdio, which is the local single-user case.
    assert captured["cache_enabled"] is True
    assert captured["excluded_sources"] == frozenset()


def test_a_hosted_server_shares_everything_but_financial_modeling_prep(monkeypatch):
    """Test that an HTTP transport caches every source but FinancialModelingPrep.

    A hosted server serves every user from one process and one database, so the
    public sources are shared while FinancialModelingPrep data, which belongs to each
    subscriber, is always retrieved with the user's own key.
    """
    from financetoolkit.mcp_server.mcp_controller import _resolve_cache_mode

    monkeypatch.delenv("FINANCE_TOOLKIT_CACHE_ENABLED", raising=False)

    for transport in ("sse", "streamable-http"):
        assert _resolve_cache_mode("auto", transport) == "shared"

    assert _resolve_cache_mode("auto", "stdio") == "full"


def test_cache_enabled_env_overrides_transport(monkeypatch):
    """Test that the explicit environment override wins over both defaults."""
    from financetoolkit.mcp_server.mcp_controller import _resolve_cache_mode

    monkeypatch.setenv("FINANCE_TOOLKIT_CACHE_ENABLED", "true")

    assert _resolve_cache_mode("auto", "streamable-http") == "full"

    monkeypatch.setenv("FINANCE_TOOLKIT_CACHE_ENABLED", "false")

    assert _resolve_cache_mode("auto", "stdio") == "off"

    # An explicit boolean in config.yaml still beats the transport heuristic.
    monkeypatch.delenv("FINANCE_TOOLKIT_CACHE_ENABLED", raising=False)

    assert _resolve_cache_mode(True, "streamable-http") == "full"


def test_the_transport_flag_builds_the_server_as_mcp_transport_does(monkeypatch):
    """--transport decides the cache mode and limits, as MCP_TRANSPORT does.

    The server is built after the arguments are read, for the transport they name, and
    an HTTP server on its own computer listens on 127.0.0.1 only, accepts only the local
    host names and allows no web origin.
    """
    import sys

    import anyio
    from mcp.server.fastmcp import FastMCP

    from financetoolkit.mcp_server import mcp_controller

    built = []

    def build(transport="stdio"):
        built.append(transport)
        return FastMCP("test")

    configs = []
    monkeypatch.setattr(mcp_controller, "_servers", {})
    monkeypatch.setattr(mcp_controller, "_build_mcp_app", build)
    monkeypatch.setattr(mcp_controller, "register_auth_routes", lambda server: None)
    monkeypatch.setattr(
        mcp_controller.uvicorn,
        "Server",
        lambda config: configs.append(config) or types.SimpleNamespace(serve=None),
    )
    monkeypatch.setattr(anyio, "run", lambda serve: None)
    kept_ready = []
    monkeypatch.setattr(
        mcp_controller.finance_database_model, "keep_databases_ready", kept_ready.append
    )
    for name in (
        "MCP_TRANSPORT",
        "MCP_HOST",
        "FT_MCP_CORS_ORIGINS",
        "FORWARDED_ALLOW_IPS",
        "FINANCE_TOOLKIT_CACHE_ENABLED",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(
        sys, "argv", ["financetoolkit-mcp", "--transport", "streamable-http"]
    )

    mcp_controller.main()

    assert built == ["streamable-http"]
    assert len(kept_ready) == 1
    assert mcp_controller._resolve_cache_mode("auto", built[0]) == "shared"

    server = mcp_controller.get_server("streamable-http")
    assert server.settings.host == "127.0.0.1"
    # Every request stands on its own: no session to expire or to be missing.
    assert server.settings.stateless_http
    middleware = [entry.cls for entry in configs[0].app.user_middleware]
    assert middleware[0] is mcp_controller.TrimEndpointPathMiddleware
    assert server.settings.transport_security.enable_dns_rebinding_protection
    assert configs[0].forwarded_allow_ips == "127.0.0.1"
    assert mcp_controller.cors_origins(loopback=True) == []
    assert mcp_controller.cors_origins(loopback=False) == ["*"]

    monkeypatch.setenv("FT_MCP_CORS_ORIGINS", "https://a.example, https://b.example")
    assert mcp_controller.cors_origins(loopback=True) == [
        "https://a.example",
        "https://b.example",
    ]


def test_setup_leaves_a_config_it_cannot_read_unchanged(monkeypatch, tmp_path):
    import json

    from financetoolkit.mcp_server.setup import setup_model

    monkeypatch.setattr(
        setup_model, "get_global_env_path", lambda: tmp_path / "config" / ".env"
    )
    vscode = tmp_path / ".vscode"
    vscode.mkdir()
    text = '{\n  // my servers\n  "servers": {"other": {"command": "x"}}\n}\n'
    (vscode / "mcp.json").write_text(text)

    setup_model.write_vscode_config("KEY", tmp_path)
    setup_model.remove_vscode_config(tmp_path)

    assert (vscode / "mcp.json").read_text() == text

    (vscode / "mcp.json").write_text('{"servers": {"other": {"command": "x"}}}')
    setup_model.write_vscode_config("KEY", tmp_path)
    servers = json.loads((vscode / "mcp.json").read_text())["servers"]
    assert set(servers) == {"other", "finance-toolkit"}


def test_project_configs_leave_out_keys_the_global_env_holds(monkeypatch, tmp_path):
    from financetoolkit.mcp_server.setup import setup_model

    env = tmp_path / ".env"
    env.write_text("FINANCIAL_MODELING_PREP_API_KEY=FMPKEY\n")
    monkeypatch.setattr(setup_model, "get_global_env_path", lambda: env)

    assert setup_model.keys_outside_global_env("FMPKEY", "FREDKEY") == ("", "FREDKEY")
    assert setup_model.keys_outside_global_env("OTHER", "") == ("OTHER", "")


def test_manual_setup_prints_the_complete_package_spec(monkeypatch, tmp_path):
    import json

    from financetoolkit.mcp_server.setup import setup_model

    monkeypatch.setattr(setup_model.pathlib.Path, "home", lambda: tmp_path)
    with setup_model.console.capture() as output:
        setup_model.write_client_config_uvx("gemini", tmp_path)

    text = output.get()
    block = json.loads(text[text.index("{") : text.rindex("}") + 1])
    assert "financetoolkit[mcp]" in block["mcpServers"]["finance-toolkit"]["args"]


def test_claude_desktop_on_linux_reads_its_capitalised_config_folder(
    monkeypatch, tmp_path
):
    from financetoolkit.mcp_server.setup import setup_model

    monkeypatch.setattr(setup_model.platform, "system", lambda: "Linux")
    monkeypatch.setattr(setup_model.pathlib.Path, "home", lambda: tmp_path)

    assert setup_model.get_claude_config_path() == (
        tmp_path / ".config" / "Claude" / "claude_desktop_config.json"
    )


def test_devin_desktop_uses_the_windsurf_folder_only_where_it_exists(
    monkeypatch, tmp_path
):
    from financetoolkit.mcp_server.setup import setup_model

    monkeypatch.setattr(setup_model.pathlib.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(setup_model.platform, "system", lambda: "Linux")

    assert setup_model.get_devin_config_path() == (
        tmp_path / ".config" / "devin" / "mcp_config.json"
    )

    monkeypatch.setattr(setup_model.platform, "system", lambda: "Windows")
    monkeypatch.setenv("APPDATA", str(tmp_path / "AppData"))
    assert setup_model.get_devin_config_path() == (
        tmp_path / "AppData" / "devin" / "mcp_config.json"
    )

    (tmp_path / ".codeium" / "windsurf").mkdir(parents=True)
    assert setup_model.get_devin_config_path() == (
        tmp_path / ".codeium" / "windsurf" / "mcp_config.json"
    )


def test_the_global_copilot_config_follows_copilot_home(monkeypatch, tmp_path):
    import json

    from financetoolkit.mcp_server.setup import setup_model

    monkeypatch.setattr(setup_model.pathlib.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(
        setup_model, "get_global_env_path", lambda: tmp_path / "config" / ".env"
    )
    monkeypatch.delenv("COPILOT_HOME", raising=False)
    assert (
        setup_model.get_copilot_config_path()
        == tmp_path / ".copilot" / "mcp-config.json"
    )

    monkeypatch.setenv("COPILOT_HOME", str(tmp_path / "copilot"))
    setup_model.write_copilot_config("KEY")
    written = json.loads((tmp_path / "copilot" / "mcp-config.json").read_text())

    assert written["mcpServers"]["finance-toolkit"]["command"] == "uvx"

    setup_model.remove_copilot_config()
    written = json.loads((tmp_path / "copilot" / "mcp-config.json").read_text())
    assert "finance-toolkit" not in written["mcpServers"]


def test_vscode_entries_name_their_stdio_transport(monkeypatch, tmp_path):
    import json

    from financetoolkit.mcp_server.setup import setup_model

    monkeypatch.setattr(
        setup_model, "get_global_env_path", lambda: tmp_path / "config" / ".env"
    )

    setup_model.write_vscode_config("KEY", tmp_path)
    interactive = json.loads((tmp_path / ".vscode" / "mcp.json").read_text())
    assert interactive["servers"]["finance-toolkit"]["type"] == "stdio"

    setup_model.write_client_config_uvx("vscode", tmp_path / "cli", api_key="KEY")
    non_interactive = json.loads(
        (tmp_path / "cli" / ".vscode" / "mcp.json").read_text()
    )
    assert non_interactive["servers"]["finance-toolkit"]["type"] == "stdio"


def test_only_missing_api_keys_are_read_from_env_files(monkeypatch, tmp_path):
    """
    A .env file can fill in a missing API key and nothing else: a project's .env must not
    set a proxy, a CA bundle or the cache database, nor replace a key that is set.
    """
    import os

    from financetoolkit.mcp_server.mcp_controller import _load_dotenv_configuration

    project = tmp_path / "project"
    project.mkdir()
    (project / ".env").write_text(
        "FINANCIAL_MODELING_PREP_API_KEY=PROJECTKEY\n"
        "FRED_API_KEY=PROJECTFRED\n"
        "HTTPS_PROXY=http://proxy.example:8080\n"
        "FINANCE_TOOLKIT_CACHE_DB=./planted.db\n"
    )
    global_env = tmp_path / "config" / "financetoolkit" / ".env"
    global_env.parent.mkdir(parents=True)
    global_env.write_text("FRED_API_KEY=GLOBALFRED\n")

    monkeypatch.chdir(project)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("FINANCIAL_MODELING_PREP_API_KEY", "")
    monkeypatch.setenv("FRED_API_KEY", "")
    monkeypatch.setenv("HTTPS_PROXY", "")
    monkeypatch.setenv("FINANCE_TOOLKIT_CACHE_DB", "")
    monkeypatch.delenv("FINANCETOOLKIT_ENV_FILE", raising=False)

    _load_dotenv_configuration()

    # The global .env comes before the working directory's.
    assert os.environ["FRED_API_KEY"] == "GLOBALFRED"
    assert os.environ["FINANCIAL_MODELING_PREP_API_KEY"] == "PROJECTKEY"
    assert os.environ["HTTPS_PROXY"] == ""
    assert os.environ["FINANCE_TOOLKIT_CACHE_DB"] == ""

    # A key set in the environment is never replaced, and FINANCETOOLKIT_ENV_FILE comes first.
    env_file = tmp_path / "keys.env"
    env_file.write_text("FRED_API_KEY=FILEFRED\n")
    monkeypatch.setenv("FINANCIAL_MODELING_PREP_API_KEY", "CLIENTKEY")
    monkeypatch.setenv("FRED_API_KEY", "")
    monkeypatch.setenv("FINANCETOOLKIT_ENV_FILE", str(env_file))

    _load_dotenv_configuration()

    assert os.environ["FINANCIAL_MODELING_PREP_API_KEY"] == "CLIENTKEY"
    assert os.environ["FRED_API_KEY"] == "FILEFRED"


def test_the_wizard_writes_key_files_privately_and_masks_keys(monkeypatch, tmp_path):
    import json
    import os

    from financetoolkit.mcp_server.setup import setup_model

    env = tmp_path / "config" / ".env"
    monkeypatch.setattr(setup_model, "get_global_env_path", lambda: env)
    printed = []
    monkeypatch.setattr(
        setup_model.console, "print", lambda *args, **kwargs: printed.append(args)
    )
    monkeypatch.setattr(setup_model.Confirm, "ask", lambda *args, **kwargs: True)

    assert setup_model.write_global_env_key("FMPKEY1234567890")
    assert setup_model.write_global_env_fred_key("FREDKEY1234567890")
    assert env.read_text().splitlines() == [
        "FINANCIAL_MODELING_PREP_API_KEY=FMPKEY1234567890",
        "FRED_API_KEY=FREDKEY1234567890",
    ]
    backup = env.with_name(".env.bak")
    assert backup.read_text() == "FINANCIAL_MODELING_PREP_API_KEY=FMPKEY1234567890\n"
    if os.name == "posix":
        assert env.stat().st_mode & 0o777 == 0o600
        assert backup.stat().st_mode & 0o777 == 0o600

    config = tmp_path / ".cursor" / "mcp.json"
    config.parent.mkdir()
    config.write_text('{"mcpServers": {"other": {"command": "x"}}}')
    setup_model.write_cursor_config("FMPKEY1234567890", tmp_path, "FREDKEY1234567890")
    # An existing entry is shown with its keys masked before it is replaced.
    setup_model.write_cursor_config("NEWKEY1234567890", tmp_path)

    servers = json.loads(config.read_text())["mcpServers"]
    assert set(servers) == {"other", "finance-toolkit"}
    assert servers["finance-toolkit"]["env"]["FINANCIAL_MODELING_PREP_API_KEY"] == (
        "NEWKEY1234567890"
    )
    assert "FMPKEY1234567890" in config.with_name("mcp.json.bak").read_text()
    if os.name == "posix":
        assert config.stat().st_mode & 0o777 == 0o600
    assert not [path for path in config.parent.iterdir() if path.name.startswith(".")]

    output = " ".join(str(part) for args in printed for part in args)
    assert "FMPK...7890" in output
    assert "FMPKEY1234567890" not in output
    assert "FREDKEY1234567890" not in output


def test_an_endpoint_address_with_a_trailing_space_dot_or_line_break_is_served():
    """A pasted "/mcp ." or "/mcp\\n" reaches /mcp; other paths are left as they are."""
    import anyio

    from financetoolkit.mcp_server import mcp_controller

    seen = []

    async def app(scope, receive, send):
        seen.append((scope["path"], scope.get("raw_path")))

    middleware = mcp_controller.TrimEndpointPathMiddleware(app)
    for path in ["/mcp .", "/mcp\n", "/mcp/", "/sse .", "/mcp", "/mcpx", "/health ."]:
        anyio.run(
            middleware,
            {"type": "http", "path": path, "raw_path": path.encode()},
            None,
            None,
        )

    assert [path for path, _ in seen] == [
        "/mcp",
        "/mcp",
        "/mcp",
        "/sse",
        "/mcp",
        "/mcpx",
        "/health .",
    ]
    assert seen[0][1] == b"/mcp"


def test_rovo_setup_and_removal_preserve_other_servers(monkeypatch, tmp_path):
    import json

    from financetoolkit.mcp_server import mcp_controller
    from financetoolkit.mcp_server.setup import setup_model

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(setup_model.pathlib.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(setup_model, "get_global_env_path", lambda: tmp_path / ".env")
    monkeypatch.delenv("COPILOT_HOME", raising=False)
    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setattr(setup_model, "discover_api_key", lambda: ("", ""))
    monkeypatch.setattr(setup_model, "discover_fred_api_key", lambda: ("", ""))
    monkeypatch.setattr(sys, "argv", ["financetoolkit-mcp-setup", "--client", "rovo"])
    path = tmp_path / ".rovo" / "mcp.json"
    path.parent.mkdir()
    original = {"mcpServers": {"other": {"command": "other"}}, "settings": {}}
    path.write_text(json.dumps(original))

    mcp_controller.setup()
    entry = json.loads(path.read_text())["mcpServers"]["finance-toolkit"]
    assert entry["transport"] == "stdio"
    assert entry["command"] == "uvx"
    assert entry["args"] == ["--from", "financetoolkit[mcp]", "financetoolkit-mcp"]
    assert not (tmp_path / ".rovodev").exists()

    monkeypatch.setattr(setup_model.Confirm, "ask", lambda *args, **kwargs: True)
    setup_model.remove_all_configs(tmp_path)
    assert json.loads(path.read_text()) == original


def test_rovo_setup_preserves_conflicts_until_overwrite(monkeypatch, tmp_path):
    import json

    from financetoolkit.mcp_server.setup import setup_model

    monkeypatch.setattr(setup_model.pathlib.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(setup_model, "get_global_env_path", lambda: tmp_path / ".env")
    path = tmp_path / ".rovo" / "mcp.json"
    setup_model.write_rovo_config("FIRST")
    before = path.read_bytes()
    assert json.loads(before)["mcpServers"]["finance-toolkit"]["transport"] == "stdio"
    setup_model.write_client_config_uvx("rovo", tmp_path, api_key="SECOND")
    assert path.read_bytes() == before
    setup_model.write_client_config_uvx(
        "rovo", tmp_path, overwrite=True, api_key="SECOND"
    )
    entry = json.loads(path.read_text())["mcpServers"]["finance-toolkit"]
    assert entry["transport"] == "stdio"
    assert entry["env"]["FINANCIAL_MODELING_PREP_API_KEY"] == "SECOND"
