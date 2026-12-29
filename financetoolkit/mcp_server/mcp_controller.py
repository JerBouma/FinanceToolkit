"""
Finance Toolkit MCP Server
"""

import argparse
import base64
import contextlib
import logging
import os
import pathlib
import subprocess
import sys
from importlib import metadata
from typing import Literal

import anyio
import uvicorn
import yaml
from dotenv import dotenv_values
from fastmcp.server.dependencies import (  # noqa: PLC0415
    get_http_headers,
    get_http_request,
)
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import Icon
from starlette.middleware.cors import CORSMiddleware

from financetoolkit import fmp_model
from financetoolkit.cache import cache_controller, policy_model
from financetoolkit.discovery.sources import finance_database_model
from financetoolkit.mcp_server.analytics import analytics_model
from financetoolkit.mcp_server.auth.auth_model import (
    ANONYMOUS_ACCESS_ENVIRONMENT_VARIABLE,
    MCPAuthMiddleware,
    allows_anonymous_access,
    get_secret_key,
    register_auth_routes,
    resolve_api_key,
    resolve_client_app,
)
from financetoolkit.mcp_server.inspection.inspection_controller import (
    ControllerInspector,
)
from financetoolkit.mcp_server.registry import prompts_model
from financetoolkit.mcp_server.registry.provider_model import ToolkitProvider
from financetoolkit.mcp_server.registry.registry_controller import ToolRegistry
from financetoolkit.mcp_server.registry.tools_model import UtilityToolRegistry
from financetoolkit.mcp_server.setup import setup_model
from financetoolkit.options import helpers as options_helpers
from financetoolkit.utilities import requests_model
from financetoolkit.utilities.logger_model import (
    add_redaction,
    get_logger,
    redact,
    setup_logger,
)

# The transports FastMCP serves on, keyed by the name used on the command line and
# in MCP_TRANSPORT; the values carry the literal type FastMCP's `run` is typed with.
TRANSPORTS: dict[str, Literal["stdio", "sse", "streamable-http"]] = {
    "stdio": "stdio",
    "sse": "sse",
    "streamable-http": "streamable-http",
}

# Attached before any module-level log call and before FastMCP is imported.
setup_logger()


# The only variables the server reads from a .env file. Everything else (proxies, CA
# bundles, the cache location, the server's own settings) comes from the environment alone.
ENV_FILE_KEYS = ("FINANCIAL_MODELING_PREP_API_KEY", "FRED_API_KEY")


def _load_dotenv_configuration() -> None:
    """Fill in the API keys the environment doesn't set from .env files.

    MCP clients pass ``FINANCIAL_MODELING_PREP_API_KEY`` and the optional ``FRED_API_KEY``
    in the ``env`` block of their config; a key set in the environment is always used as
    it is. A key the environment lacks is taken from the first of these files that has it:

    1. The file ``FINANCETOOLKIT_ENV_FILE`` points to.
    2. The global Finance Toolkit ``.env`` (see ``setup_model.get_global_env_path``).
    3. A ``.env`` file in the working directory.

    Only these two keys are read from a file. An MCP client starts the server in the
    project that is open, so a ``.env`` there may come from anyone: reading other
    variables from it (a proxy, a CA bundle, the cache database) would let that project
    redirect the requests that carry the keys, and overriding the environment would let it
    replace a key the user set.
    """
    env_files = [
        os.environ.get("FINANCETOOLKIT_ENV_FILE", ""),
        setup_model.get_global_env_path(),
        pathlib.Path.cwd() / ".env",
    ]

    for env_file in env_files:
        missing = [name for name in ENV_FILE_KEYS if not os.environ.get(name)]
        if not missing:
            return
        if not env_file or not pathlib.Path(env_file).is_file():
            continue

        values = dotenv_values(env_file)
        for name in missing:
            if values.get(name):
                os.environ[name] = str(values[name])


_load_dotenv_configuration()


CACHE_MODES = ("full", "shared", "off")
# The interfaces that serve this computer only.
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")


class TrimEndpointPathMiddleware:
    """
    Serve "/mcp " followed by spaces, line breaks, dots or slashes as "/mcp" (and "/sse" alike).

    Clients pass the server address as typed or pasted, and an address copied from a sentence
    ("https://financetoolkit.jeroenbouma.com/mcp .") or with its line break otherwise gets a
    404 on every request.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            trimmed = scope["path"].rstrip(" \t\r\n./") or "/"
            if trimmed != scope["path"] and trimmed in ("/mcp", "/sse"):
                scope = dict(scope, path=trimmed, raw_path=trimmed.encode())
        await self.app(scope, receive, send)


def is_hosted(transport: str) -> bool:
    """Whether a transport serves over HTTP, where one process serves every user."""
    return transport in ("sse", "streamable-http")


def _resolve_cache_mode(configured: object, transport: str) -> str:
    """
    Decide what this server caches.

    - "full": everything, the source data as well as the tool responses. The default
      for a local server (stdio transport), which is one user on their own machine.
    - "shared": the source data of every source except FinancialModelingPrep, and no
      tool responses. The default for a hosted server (the sse or streamable-http
      transport), which serves every user from one process and one database:
      FinancialModelingPrep data belongs to each subscriber, so it is always retrieved
      with the user's own key, while official statistics, Yahoo Finance and the other
      public sources are shared. A tool response is not cached because it may be
      calculated from FinancialModelingPrep data.
    - "off": nothing.

    ``FINANCE_TOOLKIT_CACHE_ENABLED`` wins when set: true caches everything, false
    nothing. Otherwise the config.yaml value is used: true, false, one of the modes or
    ``auto``, which picks "full" locally and "shared" when hosted.

    Args:
        configured (object): The ``cache.enabled`` value from config.yaml.
        transport (str): The transport the server runs on.

    Returns:
        str: "full", "shared" or "off".
    """
    override = os.environ.get("FINANCE_TOOLKIT_CACHE_ENABLED", "").strip().lower()

    if override in ("1", "true", "yes", "on"):
        return "full"
    if override in ("0", "false", "no", "off"):
        return "off"

    if isinstance(configured, bool):
        return "full" if configured else "off"

    if configured in CACHE_MODES:
        return str(configured)

    return "shared" if is_hosted(transport) else "full"


def cors_origins(loopback: bool) -> list[str]:
    """
    The web origins that may call the server from a browser: FT_MCP_CORS_ORIGINS
    (comma-separated) when set, otherwise every origin for a server on a public interface,
    which authenticates each call with a bearer token, and none for one on this computer
    only, so a web page cannot use a local server and the API key it holds.

    Args:
        loopback (bool): Whether the server listens on this computer only.

    Returns:
        list[str]: The allowed origins.
    """
    configured = os.environ.get("FT_MCP_CORS_ORIGINS", "")
    if configured.strip():
        return [origin.strip() for origin in configured.split(",") if origin.strip()]

    return [] if loopback else ["*"]


def _resolve_max_response_characters(configured: object) -> int | None:
    """
    The size a tool response may have: FT_MCP_MAX_RESPONSE_CHARACTERS when set, otherwise
    the config.yaml value. Zero switches the limit off.

    Args:
        configured (object): The ``responses.max_characters`` value from config.yaml.

    Returns:
        int | None: The number of characters, or None for no limit.
    """
    override = os.environ.get("FT_MCP_MAX_RESPONSE_CHARACTERS", "").strip()
    value = override if override.isdigit() else configured

    try:
        characters = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None

    return characters if characters > 0 else None


def _build_mcp_app(transport: str = "stdio") -> FastMCP:
    """
    Bootstrap the MCP application and return the configured FastMCP instance.

    Reads the server configuration from config.yaml, instantiates the
    ToolkitProvider, ControllerInspector, ToolRegistry, and UtilityToolRegistry,
    registers all tools, and returns the ready-to-run FastMCP instance. The
    FINANCIAL_MODELING_PREP_API_KEY environment variable (or .env file via
    python-dotenv) is loaded before any component is initialized.

    The transport decides what is cached and which limits apply: a hosted server (sse or
    streamable-http) serves every user from one process, so it shares only the public
    sources, limits the time and the number of calls of each user, and never retries a
    request without verifying the certificate (that data would reach every user).

    Args:
        transport (str): The transport the server runs on. Defaults to "stdio".

    Returns:
        FastMCP: A fully configured FastMCP instance with all toolkit and utility
            tools registered and ready to serve requests.
    """
    _load_dotenv_configuration()
    logger = get_logger()

    configuration_path = pathlib.Path(__file__).parent / "config.yaml"

    with open(configuration_path, encoding="utf-8") as _f:
        configuration: dict = yaml.safe_load(_f)

    _cache_db_env = os.environ.get("FINANCE_TOOLKIT_CACHE_DB", "")
    _cache_ttl_env = os.environ.get("FINANCE_TOOLKIT_CACHE_TTL", "")
    _cache_mode = _resolve_cache_mode(
        configuration["cache"].get("enabled", True), transport
    )

    if is_hosted(transport):
        hosted_limits = configuration.get("hosted_limits", {})
        analytics_model.limit_calls(
            timeout_seconds=hosted_limits.get("call_timeout_seconds"),
            calls_per_user=hosted_limits.get("calls_per_user"),
            identify_user=resolve_api_key,
        )
        # Data fetched over a connection that was not verified could have been altered
        # by whoever intercepted it, and on a hosted server it reaches every user through
        # the shared cache. An explicit setting of the operator still wins.
        os.environ.setdefault(requests_model.UNVERIFIED_SSL_ENVIRONMENT_VARIABLE, "0")
        if allows_anonymous_access():
            logger.warning(
                "%s is set: callers without credentials use this server's "
                "FinancialModelingPrep key. Only do this on a server that untrusted callers "
                "can't reach.",
                ANONYMOUS_ACCESS_ENVIRONMENT_VARIABLE,
            )
        elif os.environ.get("FINANCIAL_MODELING_PREP_API_KEY"):
            logger.info(
                "Callers sign in or pass their own key; set %s=1 to let callers without "
                "credentials use this server's FinancialModelingPrep key.",
                ANONYMOUS_ACCESS_ENVIRONMENT_VARIABLE,
            )

    logger.info(
        "Caching is %s for this server.",
        {
            "full": "enabled",
            "shared": "enabled for every source except FinancialModelingPrep",
            "off": "disabled, every request is fetched live",
        }[_cache_mode],
    )

    provider = ToolkitProvider(
        api_key=os.environ.get("FINANCIAL_MODELING_PREP_API_KEY", ""),
        fred_api_key=os.environ.get("FRED_API_KEY", ""),
        cache_ttl=(
            0
            if _cache_mode != "full"
            else (
                int(_cache_ttl_env)
                if _cache_ttl_env.isdigit()
                else configuration["cache"]["ttl_seconds"]
            )
        ),
        database_location=_cache_db_env or str(setup_model.get_global_cache_db_path()),
        cache_enabled=_cache_mode != "off",
        excluded_sources=(
            frozenset({policy_model.FINANCIAL_MODELING_PREP})
            if _cache_mode == "shared"
            else frozenset()
        ),
    )

    # A hosted server keeps no FinancialModelingPrep data on disk or between users, but one
    # session's calculations ask for the same statements and prices of a company again and
    # again: those are kept in memory for fifteen minutes, per API key.
    if _cache_mode == "shared":
        fmp_model.keep_recent_responses()

    mcp = FastMCP(
        name="Finance Toolkit",
        instructions=configuration.get("instructions"),
        website_url="https://www.jeroenbouma.com/projects/financetoolkit/mcp",
        # A small icon travels inside the server info for clients that load no images from
        # other hosts (Gemini's web app showed the linked icon as a broken image).
        icons=[
            Icon(
                src="data:image/png;base64,"
                + base64.b64encode(
                    (
                        pathlib.Path(__file__).parent
                        / "auth"
                        / "static"
                        / "finance_toolkit_icon_96.png"
                    ).read_bytes()
                ).decode(),
                mimeType="image/png",
                sizes=["96x96"],
            ),
            Icon(
                src="https://financetoolkit.jeroenbouma.com/oauth/icon",
                mimeType="image/png",
                sizes=["512x512"],
            ),
        ],
        log_level="CRITICAL",
        # The interface is set by main(). A loopback host here would switch on the
        # SDK's DNS rebinding protection, which refuses a public server's own host name.
        host="0.0.0.0",  # noqa: S104
    )

    # FastMCP takes no version, so the server would report the MCP SDK's version to
    # clients; it reports the Finance Toolkit's instead.
    with contextlib.suppress(AttributeError, metadata.PackageNotFoundError):
        mcp._mcp_server.version = metadata.version("financetoolkit")

    # Off unless FT_MCP_ANALYTICS is set, so a local installation writes no statistics.
    analytics = analytics_model.create_from_environment(
        default_server_name="Finance Toolkit MCP Server",
        default_location=setup_model.get_global_env_path().parent / "mcp_stats.json",
        secret=get_secret_key(),
        resolve_api_key=resolve_api_key,
        resolve_client=resolve_client_app,
    )

    controller_inspector = ControllerInspector(
        categories=configuration["categories"],
        skip_params=configuration["skip_params"],
        init_handled_params=configuration["init_handled_params"],
    )

    # The option grids of a call (strike prices times expirations per ticker) are capped in
    # the package; the server lowers the cap to what it computes within its time limit.
    if option_values := configuration.get("parameter_limits", {}).get("option_values"):
        options_helpers.MAX_OPTION_VALUES = min(
            options_helpers.MAX_OPTION_VALUES, int(option_values)
        )

    toolkit_registry = ToolRegistry(
        mcp=mcp,
        provider=provider,
        inspector=controller_inspector,
        module_class_map=configuration["module_class_map"],
        skip_methods=configuration["skip_methods"],
        direct_methods=configuration["direct_methods"],
        tool_groups=configuration["tool_groups"],
        blocked_periods=configuration.get("blocked_periods", {}),
        method_defaults=configuration.get("method_defaults", {}),
        noted_defaults=configuration.get("noted_defaults", []),
        countries_optional=configuration.get("countries_optional", []),
        analytics=analytics,
        max_response_characters=_resolve_max_response_characters(
            configuration.get("responses", {}).get("max_characters")
        ),
        full_text_methods=configuration.get("full_text_methods", []),
        tickers_optional=configuration.get("tickers_optional", []),
        parameter_limits=configuration.get("parameter_limits", {}),
        undated_methods=configuration.get("undated_methods", []),
        full_history_methods=configuration.get("full_history_methods", []),
    )

    utility_registry = UtilityToolRegistry(
        mcp=mcp,
        registry=toolkit_registry,
        search_stop_words=configuration["search_stop_words"],
        category_descriptions=configuration["category_descriptions"],
        analytics=analytics,
    )

    if analytics is not None:
        analytics.register_route(mcp)

    toolkit_count = toolkit_registry.register_all_tools()
    utility_count = utility_registry.register_all_tools()
    for prompt in prompts_model.build_prompts(
        configuration.get("prompts", []), configuration.get("prompt_rules", "")
    ):
        mcp.add_prompt(prompt)

    # Diagnostic tool for hosted platforms; never exposes the full key.
    if os.environ.get("FT_MCP_DIAG"):

        def diagnostics() -> str:
            """Report what the server sees for API-key resolution (debug)."""

            report: dict = {}
            try:
                headers = get_http_headers(include={"authorization"})
                report["header_names"] = sorted(headers.keys())
                report["has_x_fmp_api_key"] = "x-fmp-api-key" in headers
                report["mcp_session_id"] = headers.get("mcp-session-id", "")
                try:
                    request = get_http_request()
                    report["query_string"] = redact(str(request.url.query))
                    report["query_keys"] = sorted(request.query_params.keys())
                except RuntimeError as exc:
                    report["request_err"] = repr(exc)
            except Exception as exc:  # pragma: no cover - diagnostic only
                report["error"] = repr(exc)

            resolved = resolve_api_key()
            report["resolved_present"] = bool(resolved)
            report["resolved_len"] = len(resolved)
            report["resolved_tail"] = resolved[-4:] if resolved else ""
            return str(report)

        mcp.add_tool(
            diagnostics,
            name="diagnostics",
            description=diagnostics.__doc__ or "",
            structured_output=False,
        )
        logger.info("Diagnostic tool registered (FT_MCP_DIAG set).")

    logger.info(
        f"Finance Toolkit MCP Server ready. Registered {toolkit_count} router tools, "
        f"{utility_count} utility tools and {len(configuration.get('prompts', []))} prompts."
    )

    return mcp


# The server built per transport. It is built when first used rather than on import, so
# the transport chosen on the command line decides the cache mode and the limits as much
# as MCP_TRANSPORT does.
_servers: dict[str, FastMCP] = {}


def get_server(transport: str | None = None) -> FastMCP:
    """
    The MCP server for a transport, built on first use.

    Args:
        transport (str | None): The transport; defaults to MCP_TRANSPORT, then stdio.

    Returns:
        FastMCP: The configured server.
    """
    transport = transport or os.environ.get("MCP_TRANSPORT", "stdio")
    if transport not in _servers:
        server = _build_mcp_app(transport)
        register_auth_routes(server)
        _servers[transport] = server

    return _servers[transport]


def __getattr__(name: str) -> FastMCP:
    """``mcp`` is the server for MCP_TRANSPORT, so ``mcp_controller.mcp`` keeps working."""
    if name == "mcp":
        return get_server()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# The handlers FastMCP and the MCP SDK log through, which can repeat a failed request.
for _logger_name in ("", "fastmcp", "mcp"):
    add_redaction(logging.getLogger(_logger_name))


def main() -> None:
    """
    Start the Finance Toolkit MCP server.

    Bootstraps the MCP application via _build_mcp_app() and starts the server
    using the transport defined by `--transport`, falling back to the
    MCP_TRANSPORT environment variable and then to stdio, which is the correct
    setting for use with VS Code and other MCP clients.

    The server contains the following optional arguments:

    --transport {stdio,sse,streamable-http}
        The transport to serve on. Defaults to MCP_TRANSPORT, then stdio.
    --host HOST
        The interface to bind to, for the sse and streamable-http transports
        only. Defaults to MCP_HOST, then 127.0.0.1 (this computer only).
    --port PORT
        The port to bind to, for the sse and streamable-http transports only.
        Defaults to MCP_PORT, then 8000.

    Behind a reverse proxy, FORWARDED_ALLOW_IPS names the proxy addresses whose
    X-Forwarded-For and X-Forwarded-Proto headers are trusted (127.0.0.1 by default).
    FT_MCP_CORS_ORIGINS lists the web origins that may call the server from a browser,
    comma-separated; it defaults to every origin when the server listens on a public
    interface and to none on 127.0.0.1.
    On the sse and streamable-http transports every caller signs in (OAuth) or passes
    their own key, also when the server has FINANCIAL_MODELING_PREP_API_KEY. To let callers
    without credentials use the server's key, on a server only trusted callers can reach,
    set FT_MCP_ALLOW_ANONYMOUS=1.
    """
    parser = argparse.ArgumentParser(
        prog="financetoolkit-mcp",
        description="Start the Finance Toolkit MCP server.",
        epilog=(
            "Every option falls back to its environment variable, so an MCP client "
            "that can only set the environment (MCP_TRANSPORT, MCP_HOST, MCP_PORT) "
            "keeps working unchanged. API keys are read from FINANCIAL_MODELING_PREP_API_KEY "
            "and FRED_API_KEY; a key the environment lacks is read from FINANCETOOLKIT_ENV_FILE, "
            "the global Finance Toolkit .env file or a .env file in the working directory, in "
            "that order (only these two keys are read from a file). Caching is "
            "controlled with FINANCE_TOOLKIT_CACHE_ENABLED; a server on the sse or "
            "streamable-http transport shares only the public sources between its users, "
            "and its callers sign in or pass their own key unless FT_MCP_ALLOW_ANONYMOUS=1 "
            "lets them use the server's key."
        ),
    )
    parser.add_argument(
        "--transport",
        choices=list(TRANSPORTS),
        help="The transport to serve on. Defaults to MCP_TRANSPORT, then stdio.",
    )
    parser.add_argument(
        "--host",
        help=(
            "The interface to bind to, for the sse and streamable-http transports "
            "only. Defaults to MCP_HOST, then 127.0.0.1."
        ),
    )
    parser.add_argument(
        "--port",
        type=int,
        help=(
            "The port to bind to, for the sse and streamable-http transports only. Defaults to MCP_PORT, then 8000."
        ),
    )

    arguments = parser.parse_args()

    transport = arguments.transport or os.environ.get("MCP_TRANSPORT", "stdio")

    # The command line is restricted by argparse, but the environment variable is
    # not, and FastMCP only accepts these three transports.
    if transport not in TRANSPORTS:
        raise ValueError(
            f"Unknown MCP transport {transport!r}; choose one of {', '.join(TRANSPORTS)}."
        )
    get_logger().info(f"Starting MCP server on transport {transport}")

    # Built for the transport chosen here, which decides the cache mode and the limits.
    server = get_server(transport)

    # The search and lists of instruments read local copies of the Finance Database, which take
    # half a minute to make: they are ready before someone asks, and refreshed before they expire.
    finance_database_model.keep_databases_ready(cache_controller.get_active_cache())

    if is_hosted(transport):
        # Apply command line, then environment variable overrides for host/port
        host = arguments.host or os.environ.get("MCP_HOST", "127.0.0.1")
        port_env = os.environ.get("MCP_PORT", "8000")
        # Compared against None rather than truth-tested: --port 0 is a valid request for an ephemeral port and must not fall through to the default.  # noqa: E501
        port = (
            arguments.port
            if arguments.port is not None
            else (int(port_env) if port_env.isdigit() else 8000)
        )

        server.settings.host = host
        server.settings.port = port
        loopback = host in LOOPBACK_HOSTS
        # On this computer only, a web page could still reach the server through a
        # domain name that resolves to 127.0.0.1, so only the local host names are
        # accepted (the MCP SDK's DNS rebinding protection).
        if loopback:
            server.settings.transport_security = TransportSecuritySettings(
                enable_dns_rebinding_protection=True,
                allowed_hosts=["127.0.0.1:*", "localhost:*", "[::1]:*"],
                allowed_origins=[
                    "http://127.0.0.1:*",
                    "http://localhost:*",
                    "http://[::1]:*",
                ],
            )

        # Every request stands on its own: the tools keep no state between calls, and with
        # sessions a client that resumes after the 30-minute idle timeout, or sends a call
        # without its session header (as hosted clients behind a pool of addresses do), is
        # refused with "Session not found" or "Missing session ID" and has to start over.
        server.settings.stateless_http = True

        starlette_app = (
            server.streamable_http_app()
            if transport == "streamable-http"
            else server.sse_app()
        )

        # MCPAuthMiddleware is innermost (runs after CORS)
        starlette_app.add_middleware(MCPAuthMiddleware)
        # CORSMiddleware is outermost — handles OPTIONS before auth check
        starlette_app.add_middleware(
            CORSMiddleware,
            allow_origins=cors_origins(loopback),
            allow_methods=["*"],
            allow_headers=["*"],
            expose_headers=["WWW-Authenticate"],
        )
        # Outermost, so the authentication sees the path the request is served on: a server
        # address copied with the end of its sentence ("/mcp .") or a line break ("/mcp\n")
        # is the same endpoint, where it otherwise only ever gets a 404.
        starlette_app.add_middleware(TrimEndpointPathMiddleware)

        # The client address and scheme are taken from X-Forwarded-For and
        # X-Forwarded-Proto only when the request comes from a trusted proxy, which
        # uvicorn reads from FORWARDED_ALLOW_IPS (127.0.0.1 by default); from anyone
        # else they could be made up.
        config = uvicorn.Config(
            starlette_app,
            host=server.settings.host,
            port=server.settings.port,
            log_level="info",
            access_log=True,
            proxy_headers=True,
        )
        # The access log prints each request's path with its query string, which can hold
        # the caller's FMP or FRED key (?fmp_api_key=...), and the error log the
        # tracebacks of failed requests. Added after the Config, which sets up uvicorn's
        # handlers.
        for logger_name in ("uvicorn", "uvicorn.access", "uvicorn.error"):
            add_redaction(logging.getLogger(logger_name))
        anyio.run(uvicorn.Server(config).serve)
    else:
        server.run(transport=TRANSPORTS[transport])


def inspector() -> None:
    """
    Launch the MCP Inspector UI for interactive testing of the server.

    Invokes the MCP Inspector via npx, pointing it at this module so that all
    registered tools can be explored and tested interactively in a browser.
    Exits with the same return code as the Inspector process.

    The Inspector takes no arguments of its own beyond --help.
    """
    argparse.ArgumentParser(
        prog="financetoolkit-mcp-inspector",
        description=(
            "Launch the MCP Inspector against the Finance Toolkit MCP server. Requires npx, which ships with Node.js."
        ),
    ).parse_args()

    server_path = str(pathlib.Path(__file__).resolve())
    # A fixed Inspector version: npx would otherwise run whatever npm serves as "latest" at that moment,
    # and Inspector versions below 0.14.1 allow remote code execution (CVE-2025-49596).
    command = ["npx", "@modelcontextprotocol/inspector@2.12.0", "python", server_path]
    sys.exit(subprocess.call(command))  # noqa: S603


def setup() -> None:
    """Entry point for ``financetoolkit-mcp-setup``.

    When called **without** arguments the interactive setup wizard is launched.

    When called **with** ``--client`` the configuration is written
    non-interactively using a uvx-based server invocation so the entry works
    without a pre-installed local package.

    The setup contains the following optional arguments:

    --client {claude-desktop,claude-code,vscode,cursor,gemini,devin,copilot,rovo}
        Configure a single client without opening the interactive menu.
    --overwrite
        Silently overwrite an existing configuration.  Without this flag the
        command exits with a warning if the target already contains a
        ``finance-toolkit`` entry.
    """
    parser = argparse.ArgumentParser(
        prog="financetoolkit-mcp-setup",
        description="Finance Toolkit MCP Setup Wizard",
        add_help=True,
    )
    parser.add_argument(
        "--client",
        choices=[
            "claude-desktop",
            "claude-code",
            "vscode",
            "cursor",
            "gemini",
            "devin",
            "copilot",
            "rovo",
        ],
        metavar="CLIENT",
        help=(
            "Configure a specific client non-interactively. "
            "Choices: claude-desktop, claude-code, vscode, cursor, gemini, devin "
            "(Devin Desktop / Windsurf), copilot (GitHub Copilot, global), rovo (Rovo CLI)."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing configuration without prompting.",
    )

    args = parser.parse_args()

    if args.client:
        _setup_cli(args.client, args.overwrite)
    else:
        _setup_interactive()


def _setup_cli(client: str, overwrite: bool) -> None:
    """Non-interactive setup: write uvx-based config for *client*."""
    setup_model.print_banner()

    api_key, key_source = setup_model.discover_api_key()
    fred_api_key, fred_key_source = setup_model.discover_fred_api_key()
    global_env = setup_model.get_global_env_path()

    if api_key:
        masked = setup_model.mask_key(api_key)
        setup_model.ok(
            f"API key found  [dim]·[/]  [dim]{key_source}[/]  [dim]·[/]  [dim cyan]{masked}[/]"
        )
        if client != "claude-desktop" and (
            not global_env.exists() or key_source != "global config"
        ):
            global_values = dotenv_values(global_env) if global_env.exists() else {}
            if global_values.get("FINANCIAL_MODELING_PREP_API_KEY") != api_key:
                setup_model.info(f"Syncing key to global config ({global_env})…")
                if not setup_model.write_global_env_key(api_key):
                    setup_model.warn(
                        "Could not write the global config file — "
                        "the API key will be embedded directly in the client config instead."
                    )
    else:
        setup_model.warn(
            "No API key found.  "
            "Set FINANCIAL_MODELING_PREP_API_KEY in your environment or run without "
            "--client to use the interactive wizard."
        )

    if fred_api_key:
        masked_fred = setup_model.mask_key(fred_api_key)
        setup_model.ok(
            f"FRED API key found (optional)  [dim]·[/]  [dim]{fred_key_source}[/]  [dim]·[/]  [dim cyan]{masked_fred}[/]"
        )
        if client != "claude-desktop" and (
            not global_env.exists() or fred_key_source != "global config"
        ):
            global_values = dotenv_values(global_env) if global_env.exists() else {}
            if global_values.get("FRED_API_KEY") != fred_api_key:
                setup_model.info(f"Syncing FRED key to global config ({global_env})…")
                if not setup_model.write_global_env_fred_key(fred_api_key):
                    setup_model.warn(
                        "Could not write the global config file — "
                        "the FRED API key will be embedded directly in the client config instead."
                    )
    else:
        setup_model.info(
            "No FRED API key found — optional, free, only unlocks a handful of "
            "US-only economic indicators. Set FRED_API_KEY in your environment "
            "to include it, or get one at "
            "https://fred.stlouisfed.org/docs/api/api_key.html"
        )

    if client in ("vscode", "cursor"):
        api_key, fred_api_key = setup_model.keys_outside_global_env(
            api_key, fred_api_key
        )

    setup_model.console.print()
    setup_model.write_client_config_uvx(
        client,
        pathlib.Path.cwd(),
        overwrite,
        api_key=api_key,
        fred_api_key=fred_api_key,
    )

    setup_model.console.print()


def _setup_interactive() -> None:
    """Launch the full interactive setup wizard."""
    setup_model.print_banner()

    # Discover an existing key from all known sources before prompting.
    api_key, key_source = setup_model.discover_api_key()
    fred_api_key, fred_key_source = setup_model.discover_fred_api_key()
    global_env = setup_model.get_global_env_path()

    if api_key:
        masked_key = setup_model.mask_key(api_key)
        setup_model.ok(
            f"API key found  [dim]·[/]  [dim]{key_source}[/]  [dim]·[/]  [dim cyan]{masked_key}[/]"
        )
    else:
        setup_model.warn(
            "No API key found.  Get one at [cyan]https://www.jeroenbouma.com/fmp[/]  [dim](15% discount)[/]"
        )
        setup_model.info("Press [bold]Enter[/] to skip and configure via .env later.")
        setup_model.console.print()
        api_key = setup_model.console.input(
            "  [bold]API Key[/]  [dim cyan]›[/] ", password=True
        ).strip()

        if api_key and not setup_model.write_global_env_key(api_key):
            setup_model.warn(
                "Could not write the global config file — "
                "the API key will be embedded directly in the client config instead."
            )

    setup_model.console.print()

    if fred_api_key:
        masked_fred_key = setup_model.mask_key(fred_api_key)
        setup_model.ok(
            f"FRED API key found (optional)  [dim]·[/]  [dim]{fred_key_source}[/]"
            f"  [dim]·[/]  [dim cyan]{masked_fred_key}[/]"
        )
    else:
        setup_model.info(
            "FRED API key — [bold]optional[/], free, unlocks a handful of "
            "US-only economic indicators (nonfarm payrolls, jobless claims, "
            "the real TIPS yield curve, and similar). Get one at "
            "[cyan]https://fred.stlouisfed.org/docs/api/api_key.html[/]"
        )
        setup_model.info("Press [bold]Enter[/] to skip — everything else still works.")
        setup_model.console.print()
        fred_api_key = setup_model.console.input(
            "  [bold]FRED API Key (optional)[/]  [dim cyan]›[/] ", password=True
        ).strip()

        if fred_api_key and not setup_model.write_global_env_fred_key(fred_api_key):
            setup_model.warn(
                "Could not write the global config file — "
                "the FRED API key will be embedded directly in the client config instead."
            )

    setup_model.console.print()
    setup_model.print_menu()
    setup_model.console.print()
    choice_str = setup_model.console.input("  [cyan]›[/] ").strip()

    if not choice_str or "0" in choice_str:
        setup_model.console.print()
        setup_model.info("Setup cancelled.")
        setup_model.console.print()
        return

    cwd = pathlib.Path.cwd()

    # Option 8 is handled as a distinct removal flow.
    if "8" in choice_str:
        setup_model.remove_all_configs(cwd)
        return

    # Extract unique valid choices from the input string (e.g., '13' -> ['1', '3'])
    valid_map = {
        "1": ("Claude Desktop", setup_model.write_claude_config),
        "2": ("Claude Code", setup_model.write_claude_code_config),
        "3": (
            "VS Code",
            lambda k, fk: setup_model.write_vscode_config(k, cwd, fk),
        ),
        "4": (
            "Cursor",
            lambda k, fk: setup_model.write_cursor_config(k, cwd, fk),
        ),
        "5": ("Gemini", setup_model.write_gemini_config),
        "6": ("Devin Desktop (Windsurf)", setup_model.write_devin_config),
        "7": ("GitHub Copilot (global)", setup_model.write_copilot_config),
        "9": ("Rovo CLI", setup_model.write_rovo_config),
    }

    # Filter only valid numeric choices from input
    to_process = [c for c in dict.fromkeys(choice_str) if c in valid_map]

    if not to_process:
        setup_model.console.print()
        setup_model.err("No valid options selected.")
        return

    needs_global_env = any(c in to_process for c in ("2", "3", "4", "5", "6", "7", "9"))
    if (
        api_key
        and needs_global_env
        and (not global_env.exists() or key_source != "global config")
    ):
        global_values = dotenv_values(global_env) if global_env.exists() else {}
        if global_values.get("FINANCIAL_MODELING_PREP_API_KEY") != api_key:
            setup_model.info(f"Syncing key to global config ({global_env})…")
            if not setup_model.write_global_env_key(api_key):
                setup_model.warn(
                    "Could not write the global config file — "
                    "the API key will be embedded directly in the client config instead."
                )

    if (
        fred_api_key
        and needs_global_env
        and (not global_env.exists() or fred_key_source != "global config")
    ):
        global_values = dotenv_values(global_env) if global_env.exists() else {}
        if global_values.get("FRED_API_KEY") != fred_api_key:
            setup_model.info(f"Syncing FRED key to global config ({global_env})…")
            if not setup_model.write_global_env_fred_key(fred_api_key):
                setup_model.warn(
                    "Could not write the global config file — "
                    "the FRED API key will be embedded directly in the client config instead."
                )

    setup_model.console.print()
    # VS Code and Cursor keep their config in the project, so they only get the keys the
    # global .env file doesn't hold.
    project_keys = setup_model.keys_outside_global_env(api_key, fred_api_key)
    for char in to_process:
        name, func = valid_map[char]
        try:
            func(*(project_keys if char in ("3", "4") else (api_key, fred_api_key)))
        except Exception as e:
            setup_model.err(f"Error configuring {name}: {e}")

    # Final summary
    setup_model.console.print()
    setup_model.console.rule("[dim]Done[/]", style="dim")
    setup_model.console.print()
    setup_model.ok("[bold]All selected configurations updated![/]")
    setup_model.info("Restart your client(s) to apply changes.")

    setup_model.console.print()


if __name__ == "__main__":
    main()
