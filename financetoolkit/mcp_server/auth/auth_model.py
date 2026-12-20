"""Per-request Financial Modeling Prep API key resolution and OAuth 2.1 authentication for hosted deployments."""

from __future__ import annotations

import base64
import hashlib
import hmac
import html
import ipaddress
import json
import os
import pathlib
import re
import secrets
import threading
import time
from string import Template
from typing import Any
from urllib.parse import urlencode, urlsplit

import fastmcp.server.dependencies as deps
from cryptography.fernet import Fernet, InvalidToken
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, RedirectResponse, Response

from financetoolkit.mcp_server.auth.setup_steps_model import render_full_steps
from financetoolkit.mcp_server.setup.setup_model import get_global_env_path
from financetoolkit.utilities.logger_model import get_logger

logger = get_logger()

_JWT_PART_COUNT = 3

# Authorization codes are random strings that point to the submitted keys held here, so the
# keys never travel through the browser's address bar, history or the redirect target's logs.
# Each code is exchanged once and expires after five minutes. The codes live in this process
# only, so the server must run as a single process (as main() starts it): with several
# workers, a token request could reach a worker that never saw the code.
AUTH_CODE_LIFETIME = 300
_MAX_PENDING_CODES = 10_000
# The most codes one client address may have pending: a sign-in exchanges its code within
# seconds, so only a flood of authorizations comes near it.
_MAX_PENDING_CODES_PER_CLIENT = 20

# The longest value each authorization field may have; a form field may otherwise be up to
# a megabyte, and every pending code keeps its fields in memory.
FIELD_LIMITS = {
    "fmp_api_key": 128,
    # A registered client_id carries its redirect URIs (see register_client).
    "client_id": 4096,
    "redirect_uri": 2048,
    "state": 1024,
}
# A S256 code challenge is the base64url SHA-256 of the verifier, without padding.
CODE_CHALLENGE_PATTERN = re.compile(r"^[A-Za-z0-9_-]{43}$")
_auth_codes: dict[str, tuple[float, str, dict[str, Any]]] = {}
_auth_codes_lock = threading.Lock()

# The secret signing the access tokens, read once per process.
_secret_key: bytes | None = None
MINIMUM_SECRET_BYTES = 32

# Access and refresh tokens hold the user's API keys encrypted (Fernet: AES-128-CBC with an
# HMAC-SHA256) under a key derived from the server secret, so a token that shows up in a log,
# a proxy or another client doesn't reveal the keys. Nothing is stored per user: each request
# decrypts its token. An access token lasts a day and a refresh token, renewed with every
# refresh, 90 days, so a client in use stays signed in while a leaked access token soon stops
# working. Rotating FT_MCP_SECRET_KEY ends every token at once.
TOKEN_PREFIX = "ftk_"
ACCESS_TOKEN_LIFETIME = 24 * 60 * 60
REFRESH_TOKEN_LIFETIME = 90 * 24 * 60 * 60

# A registered client_id is "ftc_" with its name and redirect URIs, signed with a key derived
# from the server secret, so registration stores nothing and the redirect URIs can't be
# swapped: an authorization for a registered client only goes back to one of its own URIs.
REGISTERED_CLIENT_PREFIX = "ftc_"
MAXIMUM_REDIRECT_URIS = 10
MAXIMUM_CLIENT_NAME_LENGTH = 100

# Headers for every page: no framing by another site (so a visitor can't be tricked into
# typing a key into an invisible overlay), no MIME sniffing, and no Referer, which would
# carry the authorization request's address to the sites the page links to.
PAGE_HEADERS = {
    "X-Frame-Options": "DENY",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": (
        "default-src 'none'; img-src 'self'; font-src 'self'; style-src 'unsafe-inline'; "
        "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    ),
}

# Checked in order. FastMCP forwards `x-*`; `authorization` must be opted in.
_HEADER_NAMES: tuple[str, ...] = (
    "x-fmp-api-key",
    "x-financial-modeling-prep-api-key",
)

# Query-string parameter names checked in order. A key in the URL also lands in proxy and
# access logs, browser history and client configs, so the authorization page and the
# headers are the recommended ways; the query string is accepted for clients that can't
# set either.
_QUERY_NAMES: tuple[str, ...] = (
    "fmp_api_key",
    "api_key",
    "fmp_key",
)

# The pages a browser sees: the server's address and /mcp, the sign-in page of the OAuth flow,
# its error page and the usage page share one frame (header, footer and styles) that follows
# the website's design, in light or dark with the browser's setting. MCP clients never see them;
# they ask for JSON or an event stream. Each page loads only the font and the icon of this
# server; the assistants' logos are inline SVG.
SERVER_URL = "https://financetoolkit.jeroenbouma.com/mcp"
SETUP_GUIDE_URL = "https://www.jeroenbouma.com/projects/financetoolkit/mcp"
# Lobe Icons (MIT, licence next to the files).
_LOGO_PATH = pathlib.Path(__file__).parent / "static" / "logos"
LOGOS = {
    f"logo_{name}": (_LOGO_PATH / f"{name}.svg").read_text(encoding="utf-8").strip()
    for name in ("openai", "claude", "gemini", "grok", "copilot")
}

PAGE_STYLE = """
@font-face { font-family: "Inter"; font-style: normal; font-weight: 400 700; font-display: swap;
    src: url("/fonts/inter-latin.woff2") format("woff2"); }
:root { --bg: linear-gradient(135deg, #0f172a 0%, #020617 100%); --text: #f8fafc; --text-2: #cbd5e1; --muted: #94a3b8;
        --accent: #38bdf8; --card: rgba(30, 41, 59, 0.6); --border: rgba(255, 255, 255, 0.1); --hover: rgba(56, 189, 248, 0.3);
        --chip: rgba(56, 189, 248, 0.14); --code: rgba(148, 163, 184, 0.1); --on-accent: #0b1220; --plate: #fff;
        --shadow: 0 10px 30px rgba(0, 0, 0, 0.25); --danger: #f87171; color-scheme: dark; }
@media (prefers-color-scheme: light) {
  :root { --bg: linear-gradient(135deg, #f8fafc 0%, #e2e8f0 100%); --text: #0f172a; --text-2: #334155; --muted: #64748b;
          --accent: #0284c7; --card: rgba(255, 255, 255, 0.85); --border: rgba(15, 23, 42, 0.1); --hover: rgba(2, 132, 199, 0.4);
          --chip: rgba(2, 132, 199, 0.1); --code: rgba(15, 23, 42, 0.05); --on-accent: #fff; --shadow: 0 8px 24px rgba(15, 23, 42, 0.08);
          --danger: #dc2626; color-scheme: light; }
}
* { box-sizing: border-box; }
html { -webkit-text-size-adjust: 100%; }
body { margin: 0; min-height: 100vh; background: var(--bg); background-attachment: fixed; color: var(--text);
       font-family: Inter, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; line-height: 1.5; }
a { color: var(--accent); }
.i { width: 18px; height: 18px; flex: none; fill: none; stroke: currentColor; stroke-width: 2; stroke-linecap: round;
    stroke-linejoin: round; }
.top { display: flex; align-items: center; gap: 10px; max-width: 60rem; margin: 0 auto; padding: 18px 16px 0;
    font-weight: 700; }
.top img { width: 28px; height: 28px; border-radius: 8px; }
.top span { color: var(--muted); font-weight: 500; }
.top a { color: inherit; text-decoration: none; }
.btn { display: inline-flex; align-items: center; justify-content: center; gap: 8px; padding: 11px 16px; border: 0;
    border-radius: 10px;
       background: var(--accent); color: var(--on-accent); font: inherit; font-size: 0.95rem; font-weight: 700; text-decoration: none;
       cursor: pointer; transition: filter .15s ease, transform .15s ease; }
.btn:hover { filter: brightness(1.08); transform: translateY(-1px); }
.btn .i { width: 16px; height: 16px; }
code { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.84em; }
.foot { max-width: 60rem; margin: 0 auto; padding: 0 16px 32px; color: var(--muted); font-size: 0.82rem;
    text-align: center; }
.foot a { color: var(--muted); text-decoration: none; margin: 0 6px; }
.foot a:hover { color: var(--accent); }
"""

PAGE_HEAD = Template("""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>$title</title>
<meta name="description" content="$description">
<link rel="icon" type="image/png" sizes="32x32" href="/favicon-32.png">
<link rel="icon" type="image/png" sizes="512x512" href="/oauth/icon">
<link rel="apple-touch-icon" href="/apple-touch-icon.png">
""")

PAGE_HEADER = (
    '<header class="top"><a href="/mcp"><img src="/oauth/icon" alt=""></a>'
    '<a href="/mcp">Finance Toolkit</a><span>MCP server</span></header>\n'
)

PAGE_FOOTER = (
    '<footer class="foot">Open source under the MIT license &middot; by Jeroen Bouma<br>\n'
    f'<a href="{SETUP_GUIDE_URL}">Setup guide</a>'
    '<a href="https://www.jeroenbouma.com/projects/financetoolkit/docs">Documentation</a>'
    '<a href="https://www.jeroenbouma.com/privacy">Privacy</a>'
    '<a href="https://github.com/JerBouma/FinanceToolkit">GitHub</a></footer>\n'
)


def framed_page(
    title: str, description: str, style: str, body: str, extra_head: str = ""
) -> str:
    """
    Put a page's body in the frame every page of the server shares: the head, the shared
    styles with the page's own, the header and the footer. The result ends at the footer,
    so a page can add its script before closing it with "</body></html>".
    """
    return (
        PAGE_HEAD.substitute(title=title, description=description)
        + extra_head
        + "<style>"
        + PAGE_STYLE
        + style
        + "</style>\n</head>\n<body>\n"
        + PAGE_HEADER
        + body
        + "\n"
        + PAGE_FOOTER
    )


ROOT_PAGE = Template(
    framed_page(
        "Finance Toolkit MCP",
        "Add the Finance Toolkit MCP server to ChatGPT, Claude, Gemini, Grok, Microsoft Copilot "
        "and other AI assistants.",
        """
main { max-width: 60rem; margin: 0 auto; padding: 2.4rem 16px 3rem; }
.hero h1 { margin: 0; font-size: clamp(1.9rem, 5vw, 2.6rem); line-height: 1.15; letter-spacing: -0.02em; }
.hero h1 span { color: var(--accent); }
.hero .lead { max-width: 44rem; margin: 0.9rem 0 0; color: var(--text-2); font-size: 1.06rem; line-height: 1.65; }
.facts { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; margin: 1.6rem 0 0; }
.fact { padding: 12px 14px; border: 1px solid var(--border); border-radius: 12px; background: var(--card); }
.fact strong { display: block; font-size: 1.15rem; }
.fact span { color: var(--muted); font-size: 0.82rem; }
.ask { margin: 1.6rem 0 0; }
.ask small { display: block; margin-bottom: 6px; color: var(--muted); font-size: 0.8rem; }
.ask p { margin: 0; max-width: 46rem; padding: 12px 16px; border: 1px solid var(--hover);
    border-radius: 16px 16px 16px 4px; background: var(--chip); line-height: 1.55; }
h2 { margin: 2.4rem 0 0.4rem; font-size: 1.3rem; letter-spacing: -0.01em; }
.sub { margin: 0 0 1rem; color: var(--muted); font-size: 0.93rem; }
.big { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; }
.card { --brand: var(--accent); display: flex; flex-direction: column; gap: 12px; padding: 20px;
    border: 1px solid var(--border);
        border-top: 3px solid var(--brand); border-radius: 16px; background: var(--card); }
.card:hover { border-color: var(--hover); border-top-color: var(--brand); }
.card p { flex: 1; margin: 0; color: var(--text-2); font-size: 0.95rem; }
.head { display: flex; align-items: center; gap: 12px; }
.head div strong { display: block; font-size: 1.2rem; line-height: 1.2; }
.head div span { display: block; color: var(--muted); font-size: 0.85rem; }
.plate { display: grid; place-items: center; flex: 0 0 46px; height: 46px; border: 1px solid var(--border);
    border-radius: 12px; background: var(--plate); }
.plate svg { width: 26px; height: 26px; }
ol { flex: 1; margin: 0; padding: 0; list-style: none; counter-reset: s; }
ol li { counter-increment: s; position: relative; margin: 0 0 8px; padding-left: 30px; color: var(--text-2);
    font-size: 0.93rem; }
ol li::before { content: counter(s); position: absolute; left: 0; top: 1px; display: grid; place-items: center;
    width: 21px; height: 21px;
                border-radius: 50%; background: color-mix(in srgb, var(--brand) 16%, transparent); color: var(--brand); font-size: 11.5px; font-weight: 700; }
.card .btn { background: var(--brand); color: #fff; }
code.url { padding: 1px 6px; border: 1px solid var(--border); border-radius: 6px; background: var(--code);
    overflow-wrap: anywhere; user-select: all; }
.claude { --brand: #d97757; } .chatgpt { --brand: #10a37f; } .gemini { --brand: #3186ff; } .copilot { --brand: #2870ea; }
.grok { --brand: #111; }
@media (prefers-color-scheme: dark) { .grok { --brand: #f5f5f5; } .grok .btn { color: #0b1220; } }
.wide { grid-column: 1 / -1; display: grid; grid-template-columns: auto 1fr auto; align-items: center; gap: 20px;
    padding: 16px 20px; }
.wide ol li:last-child { margin-bottom: 0; }
.wide .act { display: flex; flex-direction: column; align-items: center; gap: 8px; }
details summary { cursor: pointer; font-weight: 600; }
details p { margin: 10px 0; color: var(--text-2); font-size: 0.92rem; }
.more summary { color: var(--muted); font-size: 0.85rem; text-align: center; }
.more summary:hover { color: var(--brand); }
.more[open] summary { margin-bottom: 4px; }
.wide .more { grid-column: 1 / -1; }
ol.steps { margin-top: 10px; }
ol.steps li { margin-bottom: 10px; }
.local { margin: 1.4rem 0 0; padding: 14px 16px; border: 1px dashed var(--border); border-radius: 12px;
    color: var(--text-2); font-size: 0.92rem; }
.links { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px; }
.links a { display: flex; align-items: center; gap: 10px; padding: 14px 16px; border: 1px solid var(--border);
    border-radius: 12px; background: var(--card); color: var(--text); text-decoration: none; }
.links a .i { color: var(--accent); }
.links a b { display: block; font-size: 0.95rem; }
.links a small { display: block; color: var(--muted); font-size: 0.8rem; }
.links a:hover { border-color: var(--hover); }
@media (max-width: 860px) { .wide { grid-template-columns: 1fr; } .wide .act { align-items: stretch; } }
@media (max-width: 700px) { .big, .links { grid-template-columns: 1fr;
    } .facts { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
@media (max-width: 520px) { main { padding-top: 1.6rem; } }
""",
        """<main>
<section class="hero">
  <h1>Finance Toolkit <span>MCP</span></h1>
  <p class="lead">Connect your AI assistant to 1400+ financial metrics, models and macro series. The assistant decides what to calculate and explains the result; every number comes from the open-source Finance Toolkit, so you get the same answer in any model and can look up how it was calculated.</p>
  <div class="facts">
    <div class="fact"><strong>1400+</strong><span>metrics in 33 tools</span></div>
    <div class="fact"><strong>Calculated</strong><span>not recalled by the model</span></div>
    <div class="fact"><strong>Free</strong><span>hosted, MIT-licensed</span></div>
    <div class="fact"><strong>Your key</strong><span>encrypted, never stored</span></div>
  </div>
  <div class="ask"><small>For example, ask:</small><p>Analyze ASML: how have its margins, return on invested capital and free cash flow developed over the last five years, how does its valuation compare with Applied Materials, and what does a discounted cash flow model say it is worth?</p></div>
</section>
<h2>Add it to your assistant</h2>
<p class="sub">Nothing to install. The first time your assistant uses it, a page asks for your <a href="https://www.jeroenbouma.com/fmp">FMP API key</a>, once. On the free plan, or want to switch keys later? See <a href="/plans">plans and keys</a>.</p>
<div class="big">
<div class="card chatgpt"><div class="head"><span class="plate">$logo_openai</span><div><strong>ChatGPT</strong><span>As a custom plugin</span></div></div><ol><li>Open Plugins, click <b>+</b> and choose <b>Add custom MCP server</b></li><li>Paste <code class="url">$url</code></li><li>Choose <b>OAuth</b> and create it as a plugin</li></ol><a class="btn" href="https://chatgpt.com/plugins">Open ChatGPT plugins <svg class="i" viewBox="0 0 24 24" aria-hidden="true"><path d="M5 12h14M13 6l6 6-6 6"/></svg></a>"""
        + render_full_steps("chatgpt")
        + """</div>
<div class="card claude"><div class="head"><span class="plate">$logo_claude</span><div><strong>Claude</strong><span>Claude.ai, Desktop and mobile</span></div></div><p>The Finance Toolkit is in Claude&rsquo;s connector directory. Open it, click <b>Connect</b> and enter your FMP API key.</p><a class="btn" href="https://claude.ai/directory/financetoolkit">Connect in Claude <svg class="i" viewBox="0 0 24 24" aria-hidden="true"><path d="M5 12h14M13 6l6 6-6 6"/></svg></a>"""
        + render_full_steps("claude", "Or add it by hand as a custom connector")
        + """</div>
<div class="card gemini"><div class="head"><span class="plate">$logo_gemini</span><div><strong>Gemini</strong><span>As a custom MCP server in Developer Mode</span></div></div><ol><li>Open <b>Settings &rarr; Developer Mode</b> and click <b>Create new</b></li><li>Paste <code class="url">$url</code> and click <b>Next</b></li><li>Link your Google account and enter your FMP API key</li></ol><a class="btn" href="https://gemini.google.com">Open Gemini <svg class="i" viewBox="0 0 24 24" aria-hidden="true"><path d="M5 12h14M13 6l6 6-6 6"/></svg></a>"""
        + render_full_steps("gemini")
        + """</div>
<div class="card grok"><div class="head"><span class="plate">$logo_grok</span><div><strong>Grok</strong><span>As a custom connector</span></div></div><ol><li>Open <b>Connectors</b>, click <b>New connector</b> and choose <b>Custom</b></li><li>Paste <code class="url">$url</code></li><li>Save it and sign in with your FMP API key</li></ol><a class="btn" href="https://grok.com/connectors">Open Grok connectors <svg class="i" viewBox="0 0 24 24" aria-hidden="true"><path d="M5 12h14M13 6l6 6-6 6"/></svg></a>"""
        + render_full_steps("grok")
        + """</div>
<div class="card wide copilot"><div class="head"><span class="plate">$logo_copilot</span><div><strong>Microsoft Copilot</strong><span>Through a Copilot Studio agent</span></div></div><ol><li>In an agent: <b>Add a tool &rarr; Model Context Protocol</b></li><li>Paste <code class="url">$url</code>, choose <b>OAuth 2.0</b></li><li>Sign in with your FMP key and publish the agent</li></ol><div class="act"><a class="btn" href="https://copilotstudio.microsoft.com">Open Copilot Studio <svg class="i" viewBox="0 0 24 24" aria-hidden="true"><path d="M5 12h14M13 6l6 6-6 6"/></svg></a></div>"""
        + render_full_steps("copilot")
        + """</div>
</div>
<p class="local">Using Claude Code, Codex, VS Code, Cursor or another client, or running it on your own machine? The <a href="$guide#installation">setup guide</a> has the steps for each.</p>
<h2>Learn more</h2>
<div class="links">
  <a href="$guide"><svg class="i" viewBox="0 0 24 24" aria-hidden="true"><path d="M4 4h10a4 4 0 0 1 4 4v12H8a4 4 0 0 1-4-4z"/><path d="M4 16a4 4 0 0 1 4-4h10"/></svg><span><b>Setup guide</b><small>Every client, step by step</small></span></a>
  <a href="https://www.jeroenbouma.com/projects/financetoolkit/docs"><svg class="i" viewBox="0 0 24 24" aria-hidden="true"><path d="M21 12a8 8 0 0 1-11.6 7.1L4 20l1-4.6A8 8 0 1 1 21 12z"/></svg><span><b>Documentation</b><small>Every metric and formula</small></span></a>
  <a href="https://github.com/JerBouma/FinanceToolkit"><svg class="i" viewBox="0 0 24 24" aria-hidden="true"><path d="M9 19c-4 1.5-4-2-6-2.5M15 21v-3.5a3 3 0 0 0-.9-2.4c3-.3 6-1.5 6-6.6a5 5 0 0 0-1.4-3.6 4.7 4.7 0 0 0-.1-3.6s-1.1-.3-3.7 1.4a12.6 12.6 0 0 0-6.6 0C5.7 1 4.6 1.3 4.6 1.3a4.7 4.7 0 0 0-.1 3.6A5 5 0 0 0 3 8.5c0 5.1 3 6.3 6 6.6a3 3 0 0 0-.9 2.4V21"/></svg><span><b>GitHub</b><small>The code, MIT-licensed</small></span></a>
</div>
</main>""",
    )
    + "</body>\n</html>\n"
).substitute(url=SERVER_URL, guide=SETUP_GUIDE_URL, **LOGOS)

# The sign-in page of the OAuth flow. Every value is HTML-escaped before it is substituted.
# Where a user who connected once finds the plans and the way to a new key again: the
# sign-in page only appears when a client connects, and the server keeps no key.
PLANS_PAGE = (
    framed_page(
        "Plans and API keys &middot; Finance Toolkit MCP",
        "What the free plan of Financial Modeling Prep covers, how to upgrade it with a discount and how to "
        "give the Finance Toolkit MCP server a new API key.",
        """
main { max-width: 46rem; margin: 0 auto; padding: 2.4rem 16px 3rem; }
h1 { margin: 0; font-size: clamp(1.7rem, 5vw, 2.2rem); line-height: 1.15; letter-spacing: -0.02em; }
h2 { margin: 2rem 0 0.4rem; font-size: 1.2rem; letter-spacing: -0.01em; }
p, li { color: var(--text-2); line-height: 1.65; }
ul, ol { padding-left: 1.3rem; }
.lead { margin: 0.9rem 0 0; font-size: 1.04rem; }
.offer { margin: 1rem 0 0; padding: 16px 18px; border: 1px solid var(--border); border-radius: 14px;
    background: var(--card); }
.offer p { margin: 0 0 12px; }
.offer small { display: block; margin-top: 10px; color: var(--muted); font-size: 0.8rem; }
""",
        """<main>
<h1>Plans and API keys</h1>
<p class="lead">The Finance Toolkit calculates with the data of your own <a href="https://www.jeroenbouma.com/fmp">Financial Modeling Prep</a> (FMP) key. The free plan is enough to try it, and a paid plan lifts its limits.</p>
<h2>What the free plan covers</h2>
<ul>
<li>250 requests a day</li>
<li>5 years of data</li>
<li>Companies listed on US exchanges only</li>
</ul>
<p>Prices, ratios, valuation and risk calculations all work within this. Longer histories, other exchanges and a higher request limit need a paid plan. Country data such as rates, inflation and jobs does not use your FMP key.</p>
<div class="offer">
<p>Plans of FMP are <b>15% cheaper</b> through this link.</p>
<a class="btn" href="https://www.jeroenbouma.com/fmp" target="_blank" rel="noopener noreferrer">Get 15% off an FMP plan</a>
<small>This is an affiliate link: it costs you nothing extra and supports the project.</small>
</div>
<h2>Using a new key</h2>
<p>The server does not store your key. It is encrypted into the sign-in your assistant keeps, so a new key is entered when the assistant signs in again:</p>
<ol>
<li>Remove the Finance Toolkit connector (or custom MCP server) in your assistant's settings.</li>
<li>Add it again with <code>https://financetoolkit.jeroenbouma.com/mcp</code>; the <a href="https://www.jeroenbouma.com/projects/financetoolkit/mcp">setup guide</a> has the steps for each assistant.</li>
<li>When the sign-in page asks for your FMP API key, paste the new one.</li>
</ol>
<p>A client that sends headers can instead pass the key as an <code>X-FMP-API-Key</code> header, and a new key then takes effect on its next request.</p>
</main>""",
    )
    + "</body>\n</html>\n"
)

AUTHORIZE_PAGE = Template(
    framed_page(
        "Sign in &middot; Finance Toolkit MCP",
        "Sign in to the Finance Toolkit MCP server with your FMP API key.",
        """
main { display: grid; place-items: center; min-height: calc(100vh - 140px); padding: 2rem 16px; }
.box { width: 100%; max-width: 30rem; padding: 28px; border: 1px solid var(--border); border-radius: 18px;
    background: var(--card); box-shadow: var(--shadow); }
.client { display: flex; align-items: center; gap: 10px; padding: 10px 12px; border: 1px solid var(--border);
    border-radius: 12px; background: var(--code); font-size: 0.86rem; color: var(--text-2); }
.client .i { color: var(--accent); }
.client b { color: var(--text); overflow-wrap: anywhere; }
h1 { margin: 20px 0 6px; font-size: 1.55rem; letter-spacing: -0.01em; }
.sub { margin: 0; color: var(--text-2); font-size: 0.95rem; }
form { margin-top: 20px; }
label { display: block; margin: 0 0 6px; font-size: 0.86rem; font-weight: 600; }
label span { color: var(--muted); font-weight: 400; }
.hint { margin: 6px 0 0; color: var(--muted); font-size: 0.8rem; }
.hint a { color: var(--accent); text-decoration: none; } .hint a:hover { text-decoration: underline; }
.field { margin-bottom: 16px; }
.input-wrapper { position: relative; }
.key-input { width: 100%; padding: 11px 44px 11px 12px; border: 1px solid var(--border); border-radius: 10px;
    background: var(--code); color: var(--text);
             font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.92rem; outline: none; transition: border-color .15s ease, box-shadow .15s ease; }
.key-input::placeholder { color: var(--muted); font-family: Inter, system-ui, sans-serif; }
.key-input:focus { border-color: var(--accent); box-shadow: 0 0 0 3px var(--chip); }
.toggle-btn { position: absolute; top: 50%; right: 6px; transform: translateY(-50%); display: grid;
    place-items: center; width: 32px; height: 32px;
              border: 0; border-radius: 8px; background: transparent; color: var(--muted); cursor: pointer; }
.toggle-btn:hover { background: var(--chip); color: var(--accent); }
.toggle-btn .icon-hidden { display: none; }
.toggle-btn.revealed .icon-visible { display: none; }
.toggle-btn.revealed .icon-hidden { display: block; }
.trust { display: grid; gap: 8px; margin: 4px 0 18px; padding: 12px 14px; border: 1px solid var(--border);
    border-radius: 12px; font-size: 0.84rem; color: var(--text-2); }
.trust div { display: flex; gap: 9px; align-items: flex-start; }
.trust .i { width: 16px; height: 16px; margin-top: 2px; color: var(--accent); }
.btn-authorize { width: 100%; padding: 12px 16px; font-size: 1rem; }
.return { margin: 14px 0 0; color: var(--muted); font-size: 0.8rem; text-align: center; }
.return b { color: var(--text-2); font-weight: 600; overflow-wrap: anywhere; }
""",
        """<main>
<div class="box">
  <div class="client"><svg class="i" viewBox="0 0 24 24" aria-hidden="true"><path d="M9 2v6M15 2v6M7 8h10v4a5 5 0 0 1-10 0zM12 17v5"/></svg><span><b>$client_name</b> is asking to connect</span></div>
  <h1>Sign in with your API key</h1>
  <p class="sub">Your assistant uses your Financial Modeling Prep key to fetch the data the Finance Toolkit calculates with.</p>
  <form action="/oauth/authorize" method="POST">
    <input type="hidden" name="client_id" value="$client_id">
    <input type="hidden" name="redirect_uri" value="$redirect_uri">
    <input type="hidden" name="code_challenge" value="$code_challenge">
    <input type="hidden" name="code_challenge_method" value="$code_challenge_method">
    <input type="hidden" name="state" value="$state">
    <div class="field">
      <label for="fmp_api_key">FMP API key</label>
      <div class="input-wrapper"><input class="key-input" type="password" id="fmp_api_key" name="fmp_api_key" placeholder="Paste your key" required autocomplete="current-password" spellcheck="false"><button type="button" class="toggle-btn" id="toggleBtn" aria-label="Show or hide the key"><svg class="i icon-visible" viewBox="0 0 24 24" aria-hidden="true"><path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"/><circle cx="12" cy="12" r="3"/></svg><svg class="i icon-hidden" viewBox="0 0 24 24" aria-hidden="true"><path d="M17.9 17.9A10 10 0 0 1 12 20c-7 0-11-8-11-8a18.5 18.5 0 0 1 5-5.9M9.9 4.2A9 9 0 0 1 12 4c7 0 11 8 11 8a18.5 18.5 0 0 1-2.2 3.2M14.1 14.1a3 3 0 1 1-4.2-4.2M1 1l22 22"/></svg></button></div>
      <p class="hint">No key yet? <a href="https://www.jeroenbouma.com/fmp" target="_blank" rel="noopener noreferrer">Get one with 15% off</a>; the free plan is enough to try it.</p>
      <p class="hint">Switching keys, or on the free plan? Signing in again replaces the old key. <a href="/plans" target="_blank" rel="noopener noreferrer">Plans and limits</a>.</p>
    </div>
    <div class="trust">
      <div><svg class="i" viewBox="0 0 24 24" aria-hidden="true"><rect x="4" y="11" width="16" height="10" rx="2"/><path d="M8 11V7a4 4 0 0 1 8 0v4"/></svg><span>Your key is encrypted into the token your assistant keeps. The server doesn&rsquo;t store it.</span></div>
      <div><svg class="i" viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3l8 3v6c0 5-3.5 8-8 9-4.5-1-8-4-8-9V6z"/><path d="M9 12l2 2 4-4"/></svg><span>Open source: <a href="https://github.com/JerBouma/FinanceToolkit">read the code</a> or the <a href="https://www.jeroenbouma.com/privacy">privacy statement</a>.</span></div>
    </div>
    <button type="submit" class="btn btn-authorize">Authorize</button>
    <p class="return">Afterwards you return to <b>$redirect_host</b>. Only continue if you started connecting there yourself.</p>
  </form>
</div>
</main>""",
    )
    + "<script>$script</script>\n</body>\n</html>\n"
)

# One page for every sign-in that can't go on, with the reason ($message, escaped) and what
# to do next ($next).
ERROR_PAGE = Template(
    framed_page(
        "Sign-in failed &middot; Finance Toolkit MCP",
        "The sign-in to the Finance Toolkit MCP server didn't go through.",
        """
main { display: grid; place-items: center; min-height: calc(100vh - 140px); padding: 2rem 16px; }
.box { width: 100%; max-width: 30rem; padding: 28px; border: 1px solid var(--border); border-radius: 18px;
    background: var(--card); box-shadow: var(--shadow); }
h1 { margin: 20px 0 6px; font-size: 1.55rem; letter-spacing: -0.01em; }
.err { display: grid; place-items: center; width: 44px; height: 44px; border-radius: 12px;
    background: color-mix(in srgb, var(--danger) 14%, transparent); color: var(--danger); }
.err .i { width: 22px; height: 22px; }
.msg { margin: 14px 0 0; padding: 12px 14px; border: 1px solid color-mix(in srgb, var(--danger) 35%, transparent);
    border-radius: 12px; background: color-mix(in srgb, var(--danger) 8%, transparent); font-size: 0.92rem; }
.next { margin: 16px 0 0; color: var(--text-2); font-size: 0.92rem; }
""",
        """<main>
<div class="box">
  <span class="err"><svg class="i" viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="9"/><path d="M12 7v6M12 16.5v.5"/></svg></span>
  <h1>The sign-in didn&rsquo;t go through</h1>
  <p class="msg">$message</p>
  <p class="next">$next If it keeps failing, the <a href="https://www.jeroenbouma.com/projects/financetoolkit/mcp#installation">setup guide</a> has the steps per assistant, or <a href="https://github.com/JerBouma/FinanceToolkit/issues">open an issue</a>.</p>
</div>
</main>""",
    )
    + "</body>\n</html>\n"
)

# The authorization page's only script (showing and hiding the typed key), allowed by its
# hash in the page's Content-Security-Policy so that no other script can run there.
AUTHORIZE_SCRIPT = """
(function () {
    function wireToggle(buttonId, inputId) {
        var btn = document.getElementById(buttonId);
        var inp = document.getElementById(inputId);
        btn.addEventListener('click', function () {
            var isHidden = inp.type === 'password';
            inp.type = isHidden ? 'text' : 'password';
            btn.classList.toggle('revealed', isHidden);
        });
    }
    wireToggle('toggleBtn', 'fmp_api_key');
})();
"""
AUTHORIZE_SCRIPT_HASH = base64.b64encode(
    hashlib.sha256(AUTHORIZE_SCRIPT.encode()).digest()
).decode()


def _restrict_to_owner(secret_file: pathlib.Path) -> None:
    """
    Make an existing secret file readable by its owner only, when others can read it.

    Only ever tightens: a file that is already private (or owned by someone else, such as a
    mounted secret) is left as it is, and a failure is logged rather than raised.

    Args:
        secret_file (pathlib.Path): The stored secret.
    """
    try:
        # Windows has no owner and group bits to clear: its files are guarded by access lists.
        if not hasattr(os, "getuid"):
            return
        status = secret_file.stat()
        if status.st_uid == os.getuid() and status.st_mode & 0o077:
            # Clear the group and other bits only, so a read-only file stays read-only.
            secret_file.chmod(status.st_mode & 0o700)
            logger.warning(
                "The MCP secret file %s was readable by others and is now private.",
                secret_file,
            )
    except OSError as error:
        logger.warning(
            "The MCP secret file could not be made private (%s).", type(error).__name__
        )


def get_secret_key() -> bytes:
    """Load or generate a stable secret key stored in the global configuration directory."""
    global _secret_key  # noqa: PLW0603

    env_key = os.environ.get("FT_MCP_SECRET_KEY")
    if env_key:
        return env_key.encode("utf-8")

    if _secret_key is not None:
        return _secret_key

    # A file in the global config directory keeps the tokens valid across restarts. When it
    # can't be written, a random key for this process only is safer than any fixed fallback:
    # tokens then stop working after a restart, but nobody can forge them.
    try:
        config_dir = get_global_env_path().parent
        config_dir.mkdir(parents=True, exist_ok=True)
        secret_file = config_dir / ".mcp_secret"
        stored = secret_file.read_bytes() if secret_file.exists() else b""
        # An empty or truncated file (an interrupted first write) counts as missing.
        if len(stored) >= MINIMUM_SECRET_BYTES:
            _restrict_to_owner(secret_file)
            _secret_key = stored
        else:
            key = secrets.token_bytes(32)
            # Created private, so the key is never readable by others, not even briefly.
            # The mode only applies to a new file, so a short file that already existed is
            # made private before the key goes in.
            descriptor = os.open(
                secret_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600
            )
            with os.fdopen(descriptor, "wb") as handle:
                if hasattr(os, "fchmod"):
                    os.fchmod(handle.fileno(), 0o600)
                handle.write(key)
            _secret_key = key
    except OSError as error:
        logger.warning(
            "The MCP secret could not be stored (%s), so a key for this process is used and "
            "access tokens stop working after a restart. Set FT_MCP_SECRET_KEY to keep them.",
            type(error).__name__,
        )
        _secret_key = secrets.token_bytes(32)

    return _secret_key


def _base64url_encode(data: bytes) -> str:
    """Encode bytes to a URL-safe base64 string without padding."""
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _base64url_decode(data: str) -> bytes:
    """Decode a URL-safe base64 string without padding."""
    padding = "=" * (4 - (len(data) % 4))
    return base64.urlsafe_b64decode(data + padding)


def _derived_key(purpose: bytes) -> bytes:
    """
    Derive a key for one purpose from the server secret, so the token encryption and the
    client registrations never share a key.

    Args:
        purpose (bytes): What the key is for.

    Returns:
        bytes: A 32-byte key.
    """
    return hmac.new(get_secret_key(), purpose, hashlib.sha256).digest()


def _token_cipher() -> Fernet:
    """The cipher that encrypts the access and refresh tokens."""
    return Fernet(base64.urlsafe_b64encode(_derived_key(b"financetoolkit-token")))


def issue_token(keys: dict[str, Any], kind: str, lifetime: int) -> str:
    """
    Create an encrypted access or refresh token that holds the user's API keys.

    Args:
        keys (dict[str, Any]): The FMP key and the client it was given to.
        kind (str): "access" or "refresh"; a token only works as its own kind.
        lifetime (int): Seconds until the token expires.

    Returns:
        str: The token.
    """
    content = {**keys, "typ": kind, "exp": int(time.time()) + lifetime}

    return TOKEN_PREFIX + _token_cipher().encrypt(json.dumps(content).encode()).decode()


def read_token(token: str, kind: str = "access") -> dict[str, Any] | None:
    """
    Read the keys from a token this server issued, when it is valid and of the kind asked.

    A signed JWT (the unencrypted access token format) is read too until it expires, so
    connections made with one keep working.

    Args:
        token (str): The token.
        kind (str): "access" or "refresh". Defaults to "access".

    Returns:
        dict[str, Any] | None: The token's content, or None when it is not a valid token of
            this kind (expired, forged, issued under another secret or another kind).
    """
    if token.startswith(TOKEN_PREFIX):
        try:
            content = json.loads(_token_cipher().decrypt(token[len(TOKEN_PREFIX) :]))
        except (InvalidToken, ValueError):
            return None
        if content.get("typ") != kind or int(content.get("exp", 0)) < time.time():
            return None
        return content

    return _read_signed_jwt(token) if kind == "access" else None


def _read_signed_jwt(token: str) -> dict[str, Any] | None:
    """Verify a signed (HS256) JWT access token and its expiry. Returns its payload or None."""
    try:
        parts = token.split(".")
        if len(parts) != _JWT_PART_COUNT:
            return None

        header_b64, payload_b64, signature_b64 = parts

        message = f"{header_b64}.{payload_b64}".encode()
        secret = get_secret_key()
        expected_signature = hmac.new(secret, message, hashlib.sha256).digest()
        expected_signature_b64 = _base64url_encode(expected_signature)

        if not hmac.compare_digest(signature_b64, expected_signature_b64):
            return None

        payload = json.loads(_base64url_decode(payload_b64).decode("utf-8"))

        if "exp" in payload and int(payload["exp"]) < time.time():
            return None

        return payload
    except Exception:
        return None


def register_client(client_name: str, redirect_uris: list[str]) -> str:
    """
    Create the client_id of a registration: its name and redirect URIs, signed.

    Args:
        client_name (str): The name the client registered with.
        redirect_uris (list[str]): The redirect URIs it registered.

    Returns:
        str: The client_id.
    """
    body = _base64url_encode(
        json.dumps(
            {"name": client_name, "redirect_uris": redirect_uris},
            separators=(",", ":"),
        ).encode()
    )
    signature = hmac.new(
        _derived_key(b"financetoolkit-client"), body.encode(), hashlib.sha256
    ).digest()

    return f"{REGISTERED_CLIENT_PREFIX}{body}.{_base64url_encode(signature)}"


def read_client_registration(client_id: str) -> dict[str, Any] | None:
    """
    Read the name and redirect URIs from a client_id that register_client created.

    Args:
        client_id (str): The client_id.

    Returns:
        dict[str, Any] | None: The registration, or None for any other client_id, including
            one whose signature doesn't verify.
    """
    if not client_id.startswith(REGISTERED_CLIENT_PREFIX):
        return None

    body, _, signature = client_id[len(REGISTERED_CLIENT_PREFIX) :].partition(".")
    expected = hmac.new(
        _derived_key(b"financetoolkit-client"), body.encode(), hashlib.sha256
    ).digest()
    if not hmac.compare_digest(signature, _base64url_encode(expected)):
        return None

    try:
        registration = json.loads(_base64url_decode(body))
    except ValueError:
        return None

    return registration if isinstance(registration, dict) else None


# The apps counted apart in the usage statistics, each with words that appear in the name
# or redirect address an app registers with. A fixed list, so no other name is ever stored.
CLIENT_APPS = (
    ("Claude", ("claude", "anthropic")),
    ("ChatGPT", ("chatgpt", "openai")),
    ("Codex", ("codex",)),
    ("Cursor", ("cursor",)),
    ("VS Code", ("visual studio code", "vscode", "vs code", "copilot")),
    ("Windsurf", ("windsurf", "codeium", "devin")),
    ("Gemini", ("gemini",)),
)


def client_app(client_id: str) -> str:
    """
    The app a client registered as, from the name and redirect addresses in its client_id.

    Args:
        client_id (str): The client_id the access token was issued to.

    Returns:
        str: One of the apps of CLIENT_APPS, "Other" for a registration that names none
            of them, and "" for a client_id this server did not create.
    """
    registration = read_client_registration(client_id)
    if registration is None:
        return ""

    described = " ".join(
        [str(registration.get("name") or "")]
        + [str(uri) for uri in registration.get("redirect_uris") or []]
    ).lower()

    return next(
        (app for app, words in CLIENT_APPS if any(word in described for word in words)),
        "Other",
    )


def resolve_client_app() -> str:
    """
    The app the active request comes from, read from its access token.

    Returns:
        str: The app (see client_app), or "" when the request has no access token of this
            server, such as a call with the API key in a header.
    """
    try:
        authorization = deps.get_http_headers(include={"authorization"}).get(
            "authorization", ""
        )
    except Exception:  # noqa: BLE001
        return ""

    if not authorization.lower().startswith("bearer "):
        return ""

    payload = read_token(authorization[7:].strip())

    return client_app(str(payload.get("client_id") or "")) if payload else ""


def get_api_key_from_headers(headers: Any) -> str:
    """Extract and validate the FMP API key from request headers."""
    # 1. Custom headers
    for name in _HEADER_NAMES:
        value = headers.get(name)
        if value:
            return key_from_credential(value, "fmp_api_key")

    # 2. Authorization header
    auth_header = headers.get("authorization", "")
    if auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()
        if token:
            return key_from_credential(token, "fmp_api_key")

    return ""


def key_from_credential(credential: str, field: str) -> str:
    """Read an API key from a credential: an access token issued here, or the key itself.

    Args:
        credential (str): The header, bearer or query value.
        field (str): The key an access token holds it under ("fmp_api_key").

    Returns:
        str: The key; "" for an access token that doesn't verify or doesn't hold it.
    """
    credential = credential.strip()
    payload = read_token(credential)
    if payload is not None:
        return str(payload.get(field) or "")
    # An access token that no longer verifies (expired, or signed with another secret) is
    # not an API key: MCPAuthMiddleware answers it with a 401 so the client signs in again,
    # and its contents are never sent on to FinancialModelingPrep.
    if is_invalid_access_token(credential):
        return ""
    return credential


def is_invalid_access_token(token: str) -> bool:
    """Whether a bearer token has the shape of an access token but is not a valid one.

    API keys are plain strings without dots or the token prefix, so a token with either is
    one this server (or an earlier secret) issued, and one that isn't valid is expired,
    forged or a refresh token.

    Args:
        token (str): The bearer token.

    Returns:
        bool: True for a token of this server that is not a valid access token.
    """
    issued_here = (
        token.startswith(TOKEN_PREFIX) or len(token.split(".")) == _JWT_PART_COUNT
    )
    return issued_here and read_token(token) is None


def get_api_key_from_request(request: Request) -> str:
    """Extract and validate the FMP API key from request headers, auth header, or query params."""
    # Try headers first
    key = get_api_key_from_headers(request.headers)
    if key:
        return key

    # Try query parameters
    for name in _QUERY_NAMES:
        value = request.query_params.get(name)
        if value:
            return key_from_credential(value, "fmp_api_key")

    return ""


def resolve_api_key() -> str:
    """Resolve the FMP API key from the active HTTP request, if any.

    Returns:
        str: The resolved API key, or ``""`` when none is present.
    """
    # Try headers via deps (highest priority)
    try:
        headers = deps.get_http_headers(include={"authorization"})
        key = get_api_key_from_headers(headers)
        if key:
            return key
    except Exception:  # noqa: S110
        pass

    # Try query parameters via deps
    try:
        request = deps.get_http_request()
        for name in _QUERY_NAMES:
            value = request.query_params.get(name)
            if value:
                return key_from_credential(value, "fmp_api_key")
    except RuntimeError:
        pass

    return ""


def validate_redirect_uri(redirect_uri: str) -> str:
    """Check where the authorization may send the browser back to.

    The browser is sent to the redirect URI with the authorization code, so it must be an
    https address, or http on the user's own machine (loopback) for local clients.

    Args:
        redirect_uri (str): The redirect URI the client asked for.

    Returns:
        str: An explanation of what is wrong, or "" when the redirect URI is acceptable.
    """
    if not redirect_uri:
        return "redirect_uri is required."

    parts = urlsplit(redirect_uri)
    if not parts.scheme or parts.fragment:
        return "redirect_uri must be an absolute URL without a fragment."
    # Native apps register a private-use scheme (cursor://..., or com.example.app:/callback
    # without a host as in RFC 8252), which the operating system hands to the app itself.
    if parts.scheme not in {"http", "https"}:
        if parts.scheme in {"javascript", "data", "file", "vbscript"}:
            return "redirect_uri must use https (http is only allowed for localhost)."
        return ""
    if not parts.hostname:
        return "redirect_uri must be an absolute URL without a fragment."
    if parts.scheme == "https" or _is_loopback(redirect_uri):
        return ""
    return "redirect_uri must use https (http is only allowed for localhost)."


def _is_loopback(redirect_uri: str) -> bool:
    """Whether a redirect URI is http on the user's own machine (localhost or loopback)."""
    parts = urlsplit(redirect_uri)
    if parts.scheme != "http":
        return False
    try:
        return (
            parts.hostname == "localhost"
            or ipaddress.ip_address(parts.hostname or "").is_loopback
        )
    except ValueError:
        return False


def is_registered_redirect(redirect_uri: str, registered: list[str]) -> bool:
    """
    Whether a redirect URI is one the client registered.

    The match is exact, except for the port of a loopback redirect: a native app listens
    on a port it picks when the sign-in starts (RFC 8252, section 7.3).

    Args:
        redirect_uri (str): The redirect URI of the authorization request.
        registered (list[str]): The redirect URIs of the client's registration.

    Returns:
        bool: True when the redirect URI is registered.
    """
    if redirect_uri in registered:
        return True
    if not _is_loopback(redirect_uri):
        return False

    def without_port(uri: str) -> tuple:
        parts = urlsplit(uri)
        return parts.scheme, parts.hostname, parts.path, parts.query

    return any(
        _is_loopback(uri) and without_port(uri) == without_port(redirect_uri)
        for uri in registered
    )


def describe_redirect(redirect_uri: str) -> str:
    """
    Name where an authorization returns to, as shown on the authorization page: the host
    of a web address, or the scheme and host of an app's private-use scheme.

    Args:
        redirect_uri (str): The redirect URI.

    Returns:
        str: The host, e.g. "claude.ai" or "cursor://anysphere.cursor-retrieval".
    """
    parts = urlsplit(redirect_uri)
    if parts.scheme in {"http", "https"}:
        return parts.hostname or redirect_uri
    return (
        f"{parts.scheme}://{parts.hostname}" if parts.hostname else f"{parts.scheme}:"
    )


def authorize_page_headers(redirect_uri: str) -> dict[str, str]:
    """
    The headers of the authorization page: those of every page, with a policy that runs
    only the page's own script and submits the form only to this server, which then sends
    the browser on to the redirect URI. Browsers check that step and every redirect after it
    against form-action, and some clients' redirect URIs send the browser on to another host
    (Gemini's oauth-redirect.googleusercontent.com), so any https address is allowed, and
    the redirect URI's own address for a custom scheme or a local http address.

    Args:
        redirect_uri (str): The validated redirect URI of the authorization request.

    Returns:
        dict[str, str]: The response headers.
    """
    parts = urlsplit(redirect_uri)
    destination = f"{parts.scheme}:"
    # Only a plain host name or IPv4 address is named; anything else allows the scheme.
    if parts.scheme in {"http", "https"} and re.fullmatch(
        r"[A-Za-z0-9.-]+", parts.hostname or ""
    ):
        try:
            port = f":{parts.port}" if parts.port else ""
            destination = f"{parts.scheme}://{parts.hostname}{port}"
        except ValueError:
            pass

    return {
        **PAGE_HEADERS,
        "Content-Security-Policy": (
            "default-src 'none'; img-src 'self'; font-src 'self'; style-src 'unsafe-inline'; "
            f"script-src 'sha256-{AUTHORIZE_SCRIPT_HASH}'; "
            f"form-action 'self' https: {destination}; base-uri 'none'; frame-ancestors 'none'"
        ),
    }


def build_redirect_url(redirect_uri: str, **params: str) -> str:
    """Add query parameters to a redirect URI, keeping any query it already has.

    Args:
        redirect_uri (str): The redirect URI.
        **params (str): The parameters to add; empty values are left out.

    Returns:
        str: The redirect URI with the parameters URL-encoded.
    """
    query = urlencode({key: value for key, value in params.items() if value})
    separator = "&" if urlsplit(redirect_uri).query else "?"
    return f"{redirect_uri}{separator}{query}"


def issue_authorization_code(payload: dict[str, Any], client: str = "") -> str | None:
    """Store the submitted keys and return a random code that refers to them.

    One client address may hold _MAX_PENDING_CODES_PER_CLIENT codes at a time. When the
    store is full, the oldest code makes way, so a flood of authorizations cannot keep
    others from signing in: a code is exchanged within seconds of being issued.

    Args:
        payload (dict[str, Any]): The keys and the client binding of the authorization.
        client (str): The address of the client asking for the code. Defaults to "".

    Returns:
        str | None: The single-use authorization code, or None when the client already
            has too many pending.
    """
    code = secrets.token_urlsafe(32)
    now = time.time()
    with _auth_codes_lock:
        for expired in [
            key for key, (expires, _, _) in _auth_codes.items() if expires < now
        ]:
            del _auth_codes[expired]
        if (
            sum(owner == client for _, owner, _ in _auth_codes.values())
            >= _MAX_PENDING_CODES_PER_CLIENT
        ):
            return None
        # The codes are kept in the order they were issued, so the first is the oldest.
        while len(_auth_codes) >= _MAX_PENDING_CODES:
            del _auth_codes[next(iter(_auth_codes))]
        _auth_codes[code] = (now + AUTH_CODE_LIFETIME, client, payload)
    return code


def redeem_authorization_code(code: str) -> dict[str, Any] | None:
    """Take an authorization code out of the store, so it can be exchanged only once.

    Args:
        code (str): The authorization code.

    Returns:
        dict[str, Any] | None: The stored payload, or None when the code is unknown,
            already used or expired.
    """
    with _auth_codes_lock:
        entry = _auth_codes.pop(code, None)
    if entry is None or entry[0] < time.time():
        return None
    return entry[2]


def _is_browser(request: Request) -> bool:
    """Whether a request comes from a browser rather than an MCP client."""
    accept = request.headers.get("accept", "")
    return "text/html" in accept and "text/event-stream" not in accept


ANONYMOUS_ACCESS_ENVIRONMENT_VARIABLE = "FT_MCP_ALLOW_ANONYMOUS"
DOMAIN_CHALLENGE_ENVIRONMENT_VARIABLE = "FT_MCP_OPENAI_APPS_CHALLENGE"


def allows_anonymous_access() -> bool:
    """
    Whether the MCP endpoints accept callers without credentials, who then use the server's
    own FINANCIAL_MODELING_PREP_API_KEY.

    That takes both the server key and FT_MCP_ALLOW_ANONYMOUS set to 1 (or true, yes): an
    explicit choice for a single-user or deliberately public server. With only the key,
    callers still sign in or pass their own key.

    Returns:
        bool: True when callers without credentials are let through.
    """
    chosen = os.environ.get(ANONYMOUS_ACCESS_ENVIRONMENT_VARIABLE, "").strip().lower()
    return chosen in {"1", "true", "yes"} and bool(
        os.environ.get("FINANCIAL_MODELING_PREP_API_KEY")
    )


class MCPAuthMiddleware(BaseHTTPMiddleware):
    """Starlette middleware to protect MCP endpoints in hosted deployments."""

    async def dispatch(self, request: Request, call_next: Any) -> Any:
        path = request.url.path

        # CORS preflight — always allow so CORSMiddleware can respond
        if request.method == "OPTIONS":
            return await call_next(request)

        # Bypass authorization checks for discovery, oauth, health, diagnostic and usage statistics endpoints
        if (
            path.startswith("/.well-known")
            or path.startswith("/oauth")
            or path in {"/health", "/diagnostics", "/stats"}
        ):
            return await call_next(request)

        # Someone who opens the server's URL in a browser gets the setup page instead of a 401.
        # MCP clients never ask for HTML: they send JSON (POST) or ask for an event stream (GET).
        if path == "/mcp" and request.method == "GET" and _is_browser(request):
            return HTMLResponse(ROOT_PAGE, headers=PAGE_HEADERS)

        # Protect the MCP endpoints: SSE (/sse, /messages) and streamable-HTTP (/mcp).
        if path == "/sse" or path.startswith("/messages") or path == "/mcp":
            # Anonymous callers only when the operator chose that: a server key alone doesn't
            # switch off authentication, or anyone who reaches the server would spend that key.
            if allows_anonymous_access():
                return await call_next(request)

            base_url = str(request.base_url).rstrip("/")
            metadata_url = f"{base_url}/.well-known/oauth-protected-resource"
            auth_header = request.headers.get("authorization", "")
            bearer = (
                auth_header[7:].strip()
                if auth_header.lower().startswith("bearer ")
                else ""
            )

            # An expired or foreign access token gets invalid_token, the signal for a client to
            # run the authorization again instead of failing every call with a dead key.
            if bearer and is_invalid_access_token(bearer):
                return JSONResponse(
                    {
                        "error": "invalid_token",
                        "error_description": "The access token is expired or invalid. Please authorize again.",
                    },
                    status_code=401,
                    headers={
                        "WWW-Authenticate": f'Bearer error="invalid_token", resource_metadata="{metadata_url}"'
                    },
                )

            api_key = get_api_key_from_request(request)
            if not api_key:
                # WWW-Authenticate header pointing to our protected resource metadata
                headers = {
                    "WWW-Authenticate": f'Bearer resource_metadata="{metadata_url}"'
                }
                return JSONResponse(
                    {
                        "error": "unauthorized",
                        "error_description": "FMP API Key or Access Token is required. Please authorize via OAuth.",
                    },
                    status_code=401,
                    headers=headers,
                )

        return await call_next(request)


def _authorization_problem(
    redirect_uri: str,
    code_challenge: str,
    code_challenge_method: str,
    client_id: str,
    **fields: str,
) -> str:
    """Explain what makes an authorization request unacceptable, or return ""."""
    for name, value in {
        "redirect_uri": redirect_uri,
        "client_id": client_id,
        **fields,
    }.items():
        if len(value) > FIELD_LIMITS[name]:
            return f"{name} is longer than {FIELD_LIMITS[name]} characters."
    problem = validate_redirect_uri(redirect_uri)
    if problem:
        return problem
    # A client that registered here only gets authorizations sent to its own redirect URIs.
    # Other client_ids (clients that don't register) are accepted, and the page names
    # where the browser returns to.
    if client_id.startswith(REGISTERED_CLIENT_PREFIX):
        registration = read_client_registration(client_id)
        if registration is None:
            return "client_id is not a registration of this server."
        if not is_registered_redirect(
            redirect_uri, list(registration.get("redirect_uris", []))
        ):
            return "redirect_uri is not registered for this client."
    if code_challenge_method != "S256" or not CODE_CHALLENGE_PATTERN.match(
        code_challenge
    ):
        return (
            "PKCE is required: send a S256 code_challenge (43 base64url characters) with "
            "code_challenge_method=S256."
        )
    return ""


def error_page(message: str, status_code: int = 400, retry: str = "") -> HTMLResponse:
    """
    The page for a sign-in that can't go on: the reason, and either a link back to the same
    sign-in page (when only the form was incomplete) or the way to start a fresh one.
    """
    if retry:
        next_step = (
            f'<a href="{html.escape(retry, quote=True)}">Try again</a>, or go back to your '
            "assistant and connect the Finance Toolkit again."
        )
    else:
        next_step = (
            "Go back to your assistant and connect the Finance Toolkit again; it opens a fresh "
            "sign-in page."
        )
    return HTMLResponse(
        ERROR_PAGE.substitute(message=html.escape(message), next=next_step),
        status_code=status_code,
        headers=PAGE_HEADERS,
    )


def _registration_error(description: str) -> JSONResponse:
    """The answer to a client registration with unusable redirect URIs (RFC 7591)."""
    return JSONResponse(
        {"error": "invalid_redirect_uri", "error_description": description},
        status_code=400,
    )


def _token_response(grant: dict[str, Any]) -> JSONResponse:
    """
    Answer a token request with a new access token and refresh token for the keys of an
    authorization or of the refresh token presented.

    Args:
        grant (dict[str, Any]): The authorization's or refresh token's content.

    Returns:
        JSONResponse: The token response.
    """
    keys = {
        "fmp_api_key": grant.get("fmp_api_key"),
        "client_id": grant.get("client_id"),
    }

    return JSONResponse(
        {
            "access_token": issue_token(keys, "access", ACCESS_TOKEN_LIFETIME),
            "token_type": "Bearer",
            "expires_in": ACCESS_TOKEN_LIFETIME,
            "refresh_token": issue_token(keys, "refresh", REFRESH_TOKEN_LIFETIME),
            "scope": "financetoolkit",
        }
    )


def register_auth_routes(mcp: Any) -> None:
    """Register custom OAuth 2.1 routes on the FastMCP instance."""
    if not hasattr(mcp, "custom_route"):
        return

    @mcp.custom_route("/health", methods=["GET"])
    async def health(request: Request) -> JSONResponse:
        return JSONResponse({"status": "ok"})

    _icon_path = pathlib.Path(__file__).parent / "static" / "finance_toolkit_icon.png"

    @mcp.custom_route("/oauth/icon", methods=["GET"])
    async def oauth_icon(request: Request) -> Response:
        if not _icon_path.exists():
            return Response(status_code=404)
        return Response(content=_icon_path.read_bytes(), media_type="image/png")

    # Favicon lookups (claude.ai, Google's favicon service) read the root page and the
    # small sizes; a redirect to the website would make them pick up its icon instead.
    _static_path = pathlib.Path(__file__).parent / "static"
    _static_files = {
        "/favicon.ico": ("favicon.ico", "image/x-icon"),
        "/favicon-32.png": ("favicon-32.png", "image/png"),
        "/apple-touch-icon.png": ("apple-touch-icon.png", "image/png"),
        # Inter (SIL Open Font License, inter-OFL.txt), the website's font, for the setup page.
        "/fonts/inter-latin.woff2": ("inter-latin.woff2", "font/woff2"),
        "/fonts/inter-OFL.txt": ("inter-OFL.txt", "text/plain; charset=utf-8"),
    }

    def _register_static(route: str, file_name: str, media_type: str) -> None:
        @mcp.custom_route(route, methods=["GET"])
        async def static_file(request: Request) -> Response:
            file_path = _static_path / file_name
            if not file_path.exists():
                return Response(status_code=404)
            return Response(
                content=file_path.read_bytes(),
                media_type=media_type,
                headers={"Cache-Control": "public, max-age=86400"},
            )

    for route, (file_name, media_type) in _static_files.items():
        _register_static(route, file_name, media_type)

    @mcp.custom_route("/", methods=["GET"])
    async def root(request: Request) -> HTMLResponse:
        return HTMLResponse(ROOT_PAGE, headers=PAGE_HEADERS)

    @mcp.custom_route("/plans", methods=["GET"])
    async def plans(request: Request) -> HTMLResponse:
        return HTMLResponse(PLANS_PAGE, headers=PAGE_HEADERS)

    # The token the plugin directory of ChatGPT asks to be served as plain text to verify who runs
    # this host. It is no secret, but it is only served once it is set.
    domain_challenge = os.environ.get(DOMAIN_CHALLENGE_ENVIRONMENT_VARIABLE, "").strip()
    if domain_challenge:

        @mcp.custom_route("/.well-known/openai-apps-challenge", methods=["GET"])
        async def openai_apps_challenge(request: Request) -> Response:
            return Response(content=domain_challenge, media_type="text/plain")

    @mcp.custom_route("/.well-known/oauth-protected-resource", methods=["GET"])
    async def oauth_protected_resource(request: Request) -> JSONResponse:
        base_url = str(request.base_url).rstrip("/")
        return JSONResponse(
            {
                "resource": base_url,
                "authorization_servers": [base_url],
                "bearer_methods_supported": ["header"],
                "scopes_supported": ["financetoolkit"],
                "resource_name": "Finance Toolkit",
            }
        )

    @mcp.custom_route("/.well-known/oauth-authorization-server", methods=["GET"])
    async def oauth_authorization_server(request: Request) -> JSONResponse:
        base_url = str(request.base_url).rstrip("/")
        return JSONResponse(
            {
                "issuer": base_url,
                "authorization_endpoint": f"{base_url}/oauth/authorize",
                "token_endpoint": f"{base_url}/oauth/token",
                "registration_endpoint": f"{base_url}/oauth/register",
                "logo_uri": f"{base_url}/oauth/icon",
                "response_types_supported": ["code"],
                "grant_types_supported": ["authorization_code", "refresh_token"],
                "token_endpoint_auth_methods_supported": ["none"],
                "scopes_supported": ["financetoolkit"],
                "code_challenge_methods_supported": ["S256"],
            }
        )

    @mcp.custom_route("/oauth/register", methods=["POST"])
    async def oauth_register(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            body = None

        redirect_uris = body.get("redirect_uris") if isinstance(body, dict) else None
        if not (
            isinstance(redirect_uris, list)
            and 0 < len(redirect_uris) <= MAXIMUM_REDIRECT_URIS
            and all(isinstance(uri, str) for uri in redirect_uris)
        ):
            return _registration_error(
                f"redirect_uris must be a list of 1 to {MAXIMUM_REDIRECT_URIS} URLs."
            )
        for uri in redirect_uris:
            problem = (
                "A redirect URI is too long."
                if len(uri) > FIELD_LIMITS["redirect_uri"]
                else validate_redirect_uri(uri)
            )
            if problem:
                return _registration_error(problem)

        client_name = str(body.get("client_name") or "MCP Client")[
            :MAXIMUM_CLIENT_NAME_LENGTH
        ]
        client_id = register_client(client_name, redirect_uris)
        if len(client_id) > FIELD_LIMITS["client_id"]:
            return _registration_error("The redirect URIs are too long together.")

        base_url = str(request.base_url).rstrip("/")
        return JSONResponse(
            {
                "client_id": client_id,
                "client_name": client_name,
                "redirect_uris": redirect_uris,
                "logo_uri": f"{base_url}/oauth/icon",
                "token_endpoint_auth_method": "none",
                "grant_types": ["authorization_code", "refresh_token"],
                "response_types": ["code"],
            },
            status_code=201,
        )

    @mcp.custom_route("/oauth/authorize", methods=["GET"])
    async def authorize_get(request: Request) -> HTMLResponse:
        client_id = request.query_params.get("client_id", "")
        redirect_uri = request.query_params.get("redirect_uri", "")
        code_challenge = request.query_params.get("code_challenge", "")
        code_challenge_method = request.query_params.get(
            "code_challenge_method", "S256"
        )
        state = request.query_params.get("state", "")

        problem = _authorization_problem(
            redirect_uri,
            code_challenge,
            code_challenge_method,
            client_id=client_id,
            state=state,
        )
        if problem:
            return error_page(problem)

        # Every value comes from the URL, so it is escaped: a crafted link must not be able
        # to add markup or scripts to the page where users enter their API keys. The note
        # under the button names the site the browser returns to, so a link from elsewhere
        # stands out.
        registration = read_client_registration(client_id)
        name = registration.get("name") if registration else client_id
        redirect_host = describe_redirect(redirect_uri)
        page = AUTHORIZE_PAGE.substitute(
            client_id=html.escape(client_id, quote=True),
            client_name=html.escape(name or "MCP Client"),
            redirect_host=html.escape(redirect_host),
            script=AUTHORIZE_SCRIPT,
            redirect_uri=html.escape(redirect_uri, quote=True),
            code_challenge=html.escape(code_challenge, quote=True),
            code_challenge_method=html.escape(code_challenge_method, quote=True),
            state=html.escape(state, quote=True),
        )
        return HTMLResponse(content=page, headers=authorize_page_headers(redirect_uri))

    @mcp.custom_route("/oauth/authorize", methods=["POST"])
    async def authorize_post(request: Request) -> HTMLResponse | RedirectResponse:
        form = await request.form()
        fmp_api_key = str(form.get("fmp_api_key", "")).strip()
        client_id = str(form.get("client_id", ""))
        redirect_uri = str(form.get("redirect_uri", ""))
        code_challenge = str(form.get("code_challenge", ""))
        code_challenge_method = str(form.get("code_challenge_method", "S256"))
        state = str(form.get("state", ""))

        problem = _authorization_problem(
            redirect_uri,
            code_challenge,
            code_challenge_method,
            client_id=client_id,
            state=state,
            fmp_api_key=fmp_api_key,
        )
        if problem:
            return error_page(problem)
        if not fmp_api_key:
            # The request itself is sound, so the sign-in page can be opened again as it was.
            retry = "/oauth/authorize?" + urlencode(
                {
                    "client_id": client_id,
                    "redirect_uri": redirect_uri,
                    "code_challenge": code_challenge,
                    "code_challenge_method": code_challenge_method,
                    "state": state,
                }
            )
            return error_page("An FMP API key is required to sign in.", retry=retry)

        payload = {
            "fmp_api_key": fmp_api_key,
            "client_id": client_id,
            "redirect_uri": redirect_uri,
            "code_challenge": code_challenge,
            "code_challenge_method": code_challenge_method,
        }
        auth_code = issue_authorization_code(
            payload, request.client.host if request.client else ""
        )
        if auth_code is None:
            return error_page(
                "Too many authorizations are pending. Please try again in a few minutes.",
                status_code=429,
            )

        return RedirectResponse(
            url=build_redirect_url(redirect_uri, code=auth_code, state=state),
            status_code=303,
        )

    @mcp.custom_route("/oauth/token", methods=["POST"])
    async def oauth_token(request: Request) -> JSONResponse:
        try:
            form = await request.form()
        except Exception:
            form = {}

        if not form:
            try:
                form = await request.json()
            except Exception:
                form = {}

        grant_type = form.get("grant_type")
        if grant_type == "refresh_token":
            refreshed = read_token(str(form.get("refresh_token") or ""), "refresh")
            if refreshed is None:
                return JSONResponse(
                    {
                        "error": "invalid_grant",
                        "error_description": "The refresh token is invalid or expired",
                    },
                    status_code=400,
                )
            client_id = form.get("client_id")
            if client_id and refreshed.get("client_id") != client_id:
                return JSONResponse(
                    {
                        "error": "invalid_grant",
                        "error_description": "Client ID mismatch",
                    },
                    status_code=400,
                )
            return _token_response(refreshed)
        if grant_type != "authorization_code":
            return JSONResponse(
                {
                    "error": "unsupported_grant_type",
                    "error_description": "Only authorization_code and refresh_token are supported",
                },
                status_code=400,
            )

        code = form.get("code")
        if not code:
            return JSONResponse(
                {"error": "invalid_request", "error_description": "code is required"},
                status_code=400,
            )

        redirect_uri = form.get("redirect_uri")
        client_id = form.get("client_id")
        code_verifier = form.get("code_verifier")

        payload = redeem_authorization_code(str(code))
        if not payload:
            return JSONResponse(
                {
                    "error": "invalid_grant",
                    "error_description": "Authorization code is invalid or expired",
                },
                status_code=400,
            )

        # Check client id and redirect uri
        if client_id and payload.get("client_id") != client_id:
            return JSONResponse(
                {"error": "invalid_grant", "error_description": "Client ID mismatch"},
                status_code=400,
            )
        if payload.get("redirect_uri") != redirect_uri:
            return JSONResponse(
                {
                    "error": "invalid_grant",
                    "error_description": "Redirect URI mismatch",
                },
                status_code=400,
            )

        # PKCE (S256, required at /oauth/authorize): only the client that started the
        # authorization holds the verifier.
        if not code_verifier:
            return JSONResponse(
                {
                    "error": "invalid_grant",
                    "error_description": "code_verifier is required",
                },
                status_code=400,
            )
        sha256 = hashlib.sha256(str(code_verifier).encode("utf-8")).digest()
        if not hmac.compare_digest(
            _base64url_encode(sha256), str(payload.get("code_challenge", ""))
        ):
            return JSONResponse(
                {
                    "error": "invalid_grant",
                    "error_description": "PKCE S256 verification failed",
                },
                status_code=400,
            )

        return _token_response(payload)
