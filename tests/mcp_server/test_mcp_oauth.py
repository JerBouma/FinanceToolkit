"""Tests for OAuth 2.1 authentication flow and middleware on the MCP server."""

import base64
import contextlib
import hashlib
import hmac
import json
import os
import time
from collections.abc import Generator
from urllib.parse import parse_qs, urlsplit

import pytest
from mcp.server.fastmcp import FastMCP
from starlette.requests import Request
from starlette.testclient import TestClient

from financetoolkit.mcp_server.auth.auth_model import (
    MCPAuthMiddleware,
    allows_anonymous_access,
    get_api_key_from_request,
    issue_token,
    read_token,
    register_auth_routes,
)

# PKCE S256 pair used by the flows below.
VERIFIER = "challenge123-verifier-that-is-long-enough-for-pkce-0123456789"
CHALLENGE = (
    base64.urlsafe_b64encode(hashlib.sha256(VERIFIER.encode()).digest())
    .rstrip(b"=")
    .decode("ascii")
)


@pytest.fixture(autouse=True)
def setup_env() -> Generator[None, None, None]:
    """Ensure FINANCIAL_MODELING_PREP_API_KEY is not set in the environment by default for tests."""
    old_key = os.environ.get("FINANCIAL_MODELING_PREP_API_KEY")
    if old_key is not None:
        del os.environ["FINANCIAL_MODELING_PREP_API_KEY"]
    yield
    if old_key is not None:
        os.environ["FINANCIAL_MODELING_PREP_API_KEY"] = old_key


def _signed_jwt(payload: dict, expires_in: int) -> str:
    """A signed, unencrypted HS256 JWT access token, as clients may still hold."""
    from financetoolkit.mcp_server.auth.auth_model import (
        get_secret_key,
    )  # noqa: PLC0415

    def encode(data: bytes) -> str:
        return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")

    header = encode(json.dumps({"alg": "HS256", "typ": "JWT"}).encode())
    body = encode(
        json.dumps({**payload, "exp": int(time.time()) + expires_in}).encode()
    )
    signature = hmac.new(
        get_secret_key(), f"{header}.{body}".encode(), hashlib.sha256
    ).digest()
    return f"{header}.{body}.{encode(signature)}"


def test_tokens_are_encrypted_typed_and_expire() -> None:
    """The keys can't be read from a token, and a token only works as its own kind."""
    keys = {"fmp_api_key": "SECRETFMPKEY123"}

    token = issue_token(keys, "access", 60)
    assert "SECRET" not in token
    for part in token.split("_"):
        with contextlib.suppress(Exception):
            assert b"SECRET" not in base64.urlsafe_b64decode(part + "==")

    assert read_token(token)["fmp_api_key"] == "SECRETFMPKEY123"
    assert read_token(token, "refresh") is None
    assert read_token(issue_token(keys, "refresh", 60)) is None
    assert read_token(issue_token(keys, "access", -10)) is None
    assert read_token(token[:-4] + "AAAA") is None
    assert read_token("not_a_token") is None

    # A signed JWT access token keeps working until it expires.
    assert read_token(_signed_jwt(keys, 60))["fmp_api_key"] == "SECRETFMPKEY123"
    assert read_token(_signed_jwt(keys, -10)) is None
    assert read_token("three.dots.but_bad_sig") is None


def test_get_api_key_from_request() -> None:
    """Test key extraction from various parts of a Starlette Request."""

    def make_req(headers: dict[str, str] | None = None, query: str = "") -> Request:
        scope = {
            "type": "http",
            "http_version": "1.1",
            "method": "GET",
            "path": "/test",
            "raw_path": b"/test",
            "query_string": query.encode(),
            "headers": [
                (k.lower().encode(), v.encode()) for k, v in (headers or {}).items()
            ],
        }
        return Request(scope)

    # 1. Custom header
    req = make_req(headers={"X-FMP-API-Key": "my-header-key"})
    assert get_api_key_from_request(req) == "my-header-key"

    # 2. Authorization Bearer (raw)
    req = make_req(headers={"Authorization": "Bearer my-bearer-key"})
    assert get_api_key_from_request(req) == "my-bearer-key"

    # 3. Authorization Bearer (JWT)
    jwt_token = issue_token({"fmp_api_key": "my-jwt-key"}, "access", 60)
    req = make_req(headers={"Authorization": f"Bearer {jwt_token}"})
    assert get_api_key_from_request(req) == "my-jwt-key"

    # 4. Query param
    req = make_req(query="fmp_api_key=my-query-key")
    assert get_api_key_from_request(req) == "my-query-key"

    # 5. No fallback to environment key directly in get_api_key_from_request
    req = make_req()
    assert get_api_key_from_request(req) == ""


def test_oauth_routes_and_flow() -> None:
    """Perform a full test of the OAuth 2.1 authorization and token endpoints."""
    mcp = FastMCP("TestOAuthServer")
    register_auth_routes(mcp)
    app = mcp.sse_app()
    app.add_middleware(MCPAuthMiddleware)
    client = TestClient(app, base_url="http://127.0.0.1:8000")

    # 1. Test Protected Resource Metadata Endpoint
    resp = client.get("/.well-known/oauth-protected-resource")
    assert resp.status_code == 200  # noqa
    data = resp.json()
    assert "authorization_servers" in data
    assert "bearer_methods_supported" in data

    # 2. Test Authorization Server Metadata Endpoint
    resp = client.get("/.well-known/oauth-authorization-server")
    assert resp.status_code == 200  # noqa
    data = resp.json()
    assert data["authorization_endpoint"].endswith("/oauth/authorize")
    assert data["token_endpoint"].endswith("/oauth/token")
    assert "S256" in data["code_challenge_methods_supported"]

    # 3. Test Dynamic Client Registration Endpoint
    reg_resp = client.post(
        "/oauth/register",
        json={
            "client_name": "AI Agent CLI",
            "redirect_uris": ["http://localhost/callback"],
        },
    )
    assert reg_resp.status_code == 201  # noqa
    reg_data = reg_resp.json()
    assert "client_id" in reg_data
    client_id = reg_data["client_id"]

    # 4. Test GET Authorize Page
    auth_get_resp = client.get(
        f"/oauth/authorize?client_id={client_id}&redirect_uri=http://localhost/callback"
        f"&code_challenge={CHALLENGE}&code_challenge_method=S256&state=xyz"
    )
    assert auth_get_resp.status_code == 200  # noqa
    assert "Sign in with your API key" in auth_get_resp.text
    assert "fmp_api_key" in auth_get_resp.text

    # 5. Test POST Authorize
    auth_post_resp = client.post(
        "/oauth/authorize",
        data={
            "fmp_api_key": "my_fmp_api_key",
            "client_id": client_id,
            "redirect_uri": "http://localhost/callback",
            "code_challenge": CHALLENGE,
            "code_challenge_method": "S256",
            "state": "xyz",
        },
        follow_redirects=False,
    )
    assert auth_post_resp.status_code == 303  # noqa
    loc = auth_post_resp.headers["location"]
    assert loc.startswith("http://localhost/callback?code=")
    assert "state=xyz" in loc

    # Extract authorization code
    query_parts = loc.split("?")[1].split("&")
    auth_code = next(p.split("=")[1] for p in query_parts if p.startswith("code="))

    # 6. Test Token Endpoint
    token_resp = client.post(
        "/oauth/token",
        data={
            "grant_type": "authorization_code",
            "code": auth_code,
            "client_id": client_id,
            "redirect_uri": "http://localhost/callback",
            "code_verifier": VERIFIER,
        },
    )
    assert token_resp.status_code == 200  # noqa
    token_data = token_resp.json()
    assert "access_token" in token_data
    access_token = token_data["access_token"]
    assert token_data["token_type"] == "Bearer"

    # Verify access token yields the original FMP key
    payload = read_token(access_token)
    assert payload is not None
    assert payload["fmp_api_key"] == "my_fmp_api_key"

    # 7. Test S256 PKCE Flow
    code_verifier = "my_cryptographically_secure_code_verifier_123456"
    sha256_hash = hashlib.sha256(code_verifier.encode("utf-8")).digest()
    code_challenge = base64.urlsafe_b64encode(sha256_hash).rstrip(b"=").decode("ascii")

    auth_post_s256 = client.post(
        "/oauth/authorize",
        data={
            "fmp_api_key": "my_s256_fmp_api_key",
            "client_id": client_id,
            "redirect_uri": "http://localhost/callback",
            "code_challenge": code_challenge,
            "code_challenge_method": "S256",
            "state": "state123",
        },
        follow_redirects=False,
    )
    assert auth_post_s256.status_code == 303  # noqa
    loc_s256 = auth_post_s256.headers["location"]
    query_parts_s256 = loc_s256.split("?")[1].split("&")
    auth_code_s256 = next(
        p.split("=")[1] for p in query_parts_s256 if p.startswith("code=")
    )

    # 8. Test Token Endpoint (S256 Exchange)
    token_resp_s256 = client.post(
        "/oauth/token",
        data={
            "grant_type": "authorization_code",
            "code": auth_code_s256,
            "client_id": client_id,
            "redirect_uri": "http://localhost/callback",
            "code_verifier": code_verifier,
        },
    )
    assert token_resp_s256.status_code == 200  # noqa
    access_token_s256 = token_resp_s256.json()["access_token"]
    payload_s256 = read_token(access_token_s256)
    assert payload_s256 is not None
    assert payload_s256["fmp_api_key"] == "my_s256_fmp_api_key"


def test_the_sign_in_asks_for_the_fmp_key_only() -> None:
    """The server uses its own FRED key, so the sign-in page has no FRED field and a FRED
    key sent with the form does not end up in the access token."""
    mcp = FastMCP("TestOAuthFmpOnlyServer")
    register_auth_routes(mcp)
    app = mcp.sse_app()
    app.add_middleware(MCPAuthMiddleware)
    client = TestClient(app, base_url="http://127.0.0.1:8000")

    auth_get_resp = client.get(
        "/oauth/authorize?client_id=client_fmp&redirect_uri=http://localhost/callback"
        f"&code_challenge={CHALLENGE}&code_challenge_method=S256&state=xyz"
    )
    assert auth_get_resp.status_code == 200  # noqa
    assert "fmp_api_key" in auth_get_resp.text
    assert "fred" not in auth_get_resp.text.lower()

    auth_post_resp = client.post(
        "/oauth/authorize",
        data={
            "fmp_api_key": "my_fmp_api_key",
            "fred_api_key": "my_fred_api_key",
            "client_id": "client_fmp",
            "redirect_uri": "http://localhost/callback",
            "code_challenge": CHALLENGE,
            "code_challenge_method": "S256",
            "state": "xyz",
        },
        follow_redirects=False,
    )
    assert auth_post_resp.status_code == 303  # noqa
    auth_code = parse_qs(urlsplit(auth_post_resp.headers["location"]).query)["code"][0]

    token_resp = client.post(
        "/oauth/token",
        data={
            "grant_type": "authorization_code",
            "code": auth_code,
            "client_id": "client_fmp",
            "redirect_uri": "http://localhost/callback",
            "code_verifier": VERIFIER,
        },
    )
    assert token_resp.status_code == 200  # noqa
    payload = read_token(token_resp.json()["access_token"])
    assert payload is not None
    assert payload["fmp_api_key"] == "my_fmp_api_key"
    assert "fred_api_key" not in payload


def test_auth_middleware_protection() -> None:
    """Test that the MCPAuthMiddleware properly intercepts and restricts access."""
    mcp = FastMCP("TestMiddlewareServer")
    register_auth_routes(mcp)
    app = mcp.sse_app()
    app.add_middleware(MCPAuthMiddleware)
    client = TestClient(app, base_url="http://127.0.0.1:8000")

    # Public endpoints should be accessible
    assert (
        client.get("/.well-known/oauth-protected-resource").status_code == 200  # noqa
    )
    assert (
        client.get("/.well-known/oauth-authorization-server").status_code == 200  # noqa
    )

    # SSE endpoint should be blocked with 401 when no token is provided
    sse_resp = client.get("/sse")
    assert sse_resp.status_code == 401  # noqa
    assert "WWW-Authenticate" in sse_resp.headers
    assert "resource_metadata=" in sse_resp.headers["WWW-Authenticate"]

    # POST /messages/ rather than GET /sse, which would hang on the stream.
    jwt_token = issue_token({"fmp_api_key": "my-fmp-key"}, "access", 60)

    # The X-FMP-API-KEY header should bypass the middleware and reach FastMCP.
    resp = client.post("/messages/", headers={"X-FMP-API-KEY": "my-key"})
    assert resp.status_code != 401  # noqa

    # We test with Bearer Token (should bypass middleware and proceed to FastMCP)
    resp = client.post("/messages/", headers={"Authorization": f"Bearer {jwt_token}"})
    assert resp.status_code != 401  # noqa


def test_root_page_and_favicons_are_served_without_authorization() -> None:
    """Favicon lookups read the root page and the small icon sizes, without a token."""
    mcp = FastMCP("TestIconServer")
    register_auth_routes(mcp)
    app = mcp.streamable_http_app()
    app.add_middleware(MCPAuthMiddleware)
    client = TestClient(app, base_url="http://127.0.0.1:8000")

    root = client.get("/")
    assert root.status_code == 200  # noqa
    assert "text/html" in root.headers["content-type"]
    assert 'href="/favicon-32.png"' in root.text
    assert 'rel="apple-touch-icon"' in root.text

    favicon = client.get("/favicon.ico")
    assert favicon.status_code == 200  # noqa
    assert favicon.headers["content-type"] == "image/x-icon"
    # The ICO header: reserved 0, type 1 (icon), three images (16, 32 and 48 pixels).
    assert favicon.content[:6] == b"\x00\x00\x01\x00\x03\x00"

    for route in ("/favicon-32.png", "/apple-touch-icon.png", "/oauth/icon"):
        response = client.get(route)
        assert response.status_code == 200  # noqa
        assert response.content.startswith(b"\x89PNG")

    # The MCP endpoint itself stays protected.
    assert client.post("/mcp").status_code == 401  # noqa


def test_a_browser_opening_the_mcp_url_gets_the_setup_page() -> None:
    """A browser gets setup instructions at /mcp; MCP clients still get the OAuth challenge."""
    mcp = FastMCP("TestSetupPageServer")
    register_auth_routes(mcp)
    app = mcp.streamable_http_app()
    app.add_middleware(MCPAuthMiddleware)
    client = TestClient(app, base_url="http://127.0.0.1:8000")

    page = client.get(
        "/mcp", headers={"Accept": "text/html,application/xhtml+xml,*/*;q=0.8"}
    )
    assert page.status_code == 200  # noqa
    # The one place to set the server up: a card per assistant with its link and logo, the
    # URL, and the setup guide for every other client, on a page without scripts.
    for link in (
        "https://chatgpt.com/plugins",
        "https://claude.ai/directory/financetoolkit",
        "https://gemini.google.com",
        "https://grok.com/connectors",
        "https://copilotstudio.microsoft.com",
    ):
        assert f'href="{link}"' in page.text
    assert page.text.count('<span class="plate"><svg aria-hidden="true"') == 5  # noqa
    assert "https://financetoolkit.jeroenbouma.com/mcp" in page.text
    assert "$" not in page.text
    assert "https://www.jeroenbouma.com/projects/financetoolkit/mcp" in page.text
    assert "https://www.jeroenbouma.com/projects/financetoolkit/docs" in page.text
    assert "<script" not in page.text
    assert "script-src" not in page.headers["Content-Security-Policy"]

    # Its font comes from the server itself, with the font's licence next to it.
    assert "font-src 'self'" in page.headers["Content-Security-Policy"]
    font = client.get("/fonts/inter-latin.woff2")
    assert font.status_code == 200  # noqa
    assert font.content.startswith(b"wOF2")
    assert "SIL Open Font License" in client.get("/fonts/inter-OFL.txt").text

    # An MCP client asking for an event stream, or posting JSON, is still challenged.
    stream = client.get("/mcp", headers={"Accept": "text/event-stream"})
    assert stream.status_code == 401  # noqa
    assert "resource_metadata" in stream.headers["WWW-Authenticate"]
    assert client.post("/mcp", json={}).status_code == 401  # noqa


def test_the_authorization_page_escapes_its_parameters() -> None:
    """Query parameters are shown as text, never as markup."""
    mcp = FastMCP("TestEscapeServer")
    register_auth_routes(mcp)
    client = TestClient(mcp.sse_app(), base_url="http://127.0.0.1:8000")

    page = client.get(
        '/oauth/authorize?client_id="><script>alert(1)</script>'
        f"&redirect_uri=http://localhost/callback&code_challenge={CHALLENGE}"
        '&code_challenge_method=S256&state="><img src=x onerror=alert(1)>'
    )

    assert page.status_code == 200  # noqa
    assert "<script>alert(1)</script>" not in page.text
    assert "<img src=x" not in page.text
    assert "&lt;script&gt;" in page.text


def _oauth_client() -> TestClient:
    mcp = FastMCP("TestHardeningServer")
    register_auth_routes(mcp)
    app = mcp.sse_app()
    app.add_middleware(MCPAuthMiddleware)
    return TestClient(app, base_url="http://127.0.0.1:8000")


def _authorize(client: TestClient, redirect_uri: str, **extra: str):
    data = {
        "fmp_api_key": "SECRETFMPKEY123",
        "client_id": "client_x",
        "redirect_uri": redirect_uri,
        "code_challenge": CHALLENGE,
        "code_challenge_method": "S256",
        "state": "xyz",
    }
    data.update(extra)
    return client.post("/oauth/authorize", data=data, follow_redirects=False)


def test_the_authorization_code_does_not_carry_the_keys() -> None:
    client = _oauth_client()
    response = _authorize(client, "https://claude.ai/api/mcp/auth_callback")

    assert response.status_code == 303  # noqa
    location = response.headers["location"]
    code = parse_qs(urlsplit(location).query)["code"][0]
    assert "SECRET" not in location
    assert "." not in code
    for part in code.split("_") + code.split("-"):
        with contextlib.suppress(Exception):
            assert b"SECRET" not in base64.urlsafe_b64decode(part + "==")


def test_an_authorization_code_is_exchanged_once() -> None:
    client = _oauth_client()
    location = _authorize(client, "http://localhost/callback").headers["location"]
    code = parse_qs(urlsplit(location).query)["code"][0]
    exchange = {
        "grant_type": "authorization_code",
        "code": code,
        "client_id": "client_x",
        "redirect_uri": "http://localhost/callback",
        "code_verifier": VERIFIER,
    }

    first = client.post("/oauth/token", data=exchange)
    second = client.post("/oauth/token", data=exchange)

    assert first.status_code == 200  # noqa
    assert read_token(first.json()["access_token"])["fmp_api_key"] == "SECRETFMPKEY123"
    assert second.status_code == 400  # noqa
    assert second.json()["error"] == "invalid_grant"


def test_the_token_request_must_repeat_the_redirect_uri_and_verifier() -> None:
    client = _oauth_client()

    for missing in ("redirect_uri", "code_verifier"):
        location = _authorize(client, "http://localhost/callback").headers["location"]
        exchange = {
            "grant_type": "authorization_code",
            "code": parse_qs(urlsplit(location).query)["code"][0],
            "redirect_uri": "http://localhost/callback",
            "code_verifier": VERIFIER,
        }
        del exchange[missing]
        assert client.post("/oauth/token", data=exchange).status_code == 400  # noqa


def test_authorization_requires_a_safe_redirect_and_s256() -> None:
    client = _oauth_client()

    for redirect_uri in ("http://evil.example/cb", "javascript:alert(1)", ""):
        assert _authorize(client, redirect_uri).status_code == 400  # noqa
        page = client.get(
            "/oauth/authorize",
            params={
                "redirect_uri": redirect_uri,
                "code_challenge": CHALLENGE,
                "code_challenge_method": "S256",
            },
        )
        assert page.status_code == 400  # noqa

    assert (
        _authorize(client, "http://localhost/cb", code_challenge="").status_code
        == 400  # noqa
    )
    assert (
        _authorize(
            client, "http://localhost/cb", code_challenge_method="plain"
        ).status_code
        == 400  # noqa
    )
    assert _authorize(client, "http://127.0.0.1:3000/cb").status_code == 303  # noqa
    assert _authorize(client, "cursor://anysphere.cursor/cb").status_code == 303  # noqa


def test_the_consent_page_names_the_redirect_host_and_cannot_be_framed() -> None:
    client = _oauth_client()
    page = client.get(
        "/oauth/authorize",
        params={
            "client_id": "client_x",
            "redirect_uri": "https://claude.ai/api/mcp/auth_callback",
            "code_challenge": CHALLENGE,
            "code_challenge_method": "S256",
        },
    )

    assert page.status_code == 200  # noqa
    assert "you return to <b>claude.ai</b>" in page.text
    assert page.headers["X-Frame-Options"] == "DENY"
    assert "frame-ancestors 'none'" in page.headers["Content-Security-Policy"]
    assert client.get("/").headers["X-Frame-Options"] == "DENY"


def test_state_and_an_existing_query_are_encoded_into_the_redirect() -> None:
    client = _oauth_client()
    location = _authorize(
        client, "https://app.example/cb?x=1", state="s&code=INJECTED"
    ).headers["location"]

    query = parse_qs(urlsplit(location).query)
    assert location.startswith("https://app.example/cb?x=1&")
    assert query["x"] == ["1"]
    assert query["state"] == ["s&code=INJECTED"]
    assert len(query["code"]) == 1
    assert query["code"] != ["INJECTED"]


def test_an_expired_or_foreign_access_token_gets_invalid_token() -> None:
    client = _oauth_client()
    expired = issue_token({"fmp_api_key": "OLDKEY"}, "access", -10)

    for token in (expired, "a.b.c"):
        response = client.post(
            "/messages/", headers={"Authorization": f"Bearer {token}"}
        )
        assert response.status_code == 401  # noqa
        assert 'error="invalid_token"' in response.headers["WWW-Authenticate"]

    # A raw API key as bearer token is still accepted.
    response = client.post("/messages/", headers={"Authorization": "Bearer rawkey"})
    assert response.status_code != 401  # noqa


def test_the_secret_file_is_private_and_read_once(monkeypatch, tmp_path):
    from financetoolkit.mcp_server.auth import auth_model

    monkeypatch.delenv("FT_MCP_SECRET_KEY", raising=False)
    monkeypatch.setattr(auth_model, "_secret_key", None)
    monkeypatch.setattr(auth_model, "get_global_env_path", lambda: tmp_path / ".env")

    key = auth_model.get_secret_key()
    secret_file = tmp_path / ".mcp_secret"

    assert secret_file.read_bytes() == key
    assert secret_file.stat().st_mode & 0o777 == 0o600
    secret_file.write_bytes(b"changed")
    assert auth_model.get_secret_key() == key


def test_authorization_fields_are_bounded_and_the_challenge_is_s256_shaped() -> None:
    client = _oauth_client()

    assert (
        _authorize(client, "http://localhost/cb", state="s" * 1025).status_code == 400
    )  # noqa
    assert (
        _authorize(client, "http://localhost/cb", fmp_api_key="k" * 129).status_code
        == 400  # noqa
    )
    assert (
        _authorize(client, "https://a.example/" + "p" * 2048).status_code == 400  # noqa
    )
    assert (
        _authorize(client, "http://localhost/cb", code_challenge="abc").status_code
        == 400  # noqa
    )
    assert _authorize(client, "http://localhost/cb").status_code == 303  # noqa


def test_a_full_code_store_makes_way_for_new_codes(monkeypatch) -> None:
    """A full store drops its oldest code, so a flood cannot block every sign-in."""
    from financetoolkit.mcp_server.auth import auth_model

    monkeypatch.setattr(auth_model, "_MAX_PENDING_CODES", 1)
    monkeypatch.setattr(auth_model, "_auth_codes", {})
    client = _oauth_client()

    first = _authorize(client, "http://localhost/callback")
    second = _authorize(client, "http://localhost/callback")
    assert first.status_code == second.status_code == 303  # noqa

    def exchange(response) -> int:
        code = parse_qs(urlsplit(response.headers["location"]).query)["code"][0]
        return client.post(
            "/oauth/token",
            data={
                "grant_type": "authorization_code",
                "code": code,
                "redirect_uri": "http://localhost/callback",
                "code_verifier": VERIFIER,
            },
        ).status_code

    assert exchange(first) == 400  # noqa
    assert exchange(second) == 200  # noqa


def test_one_client_address_has_a_limited_number_of_pending_codes(monkeypatch) -> None:
    from financetoolkit.mcp_server.auth import auth_model

    monkeypatch.setattr(auth_model, "_MAX_PENDING_CODES_PER_CLIENT", 2)
    monkeypatch.setattr(auth_model, "_auth_codes", {})

    assert auth_model.issue_authorization_code({}, "203.0.113.1")
    assert auth_model.issue_authorization_code({}, "203.0.113.1")
    assert auth_model.issue_authorization_code({}, "203.0.113.1") is None
    # Another address still gets a code.
    assert auth_model.issue_authorization_code({}, "203.0.113.2")

    client = _oauth_client()
    monkeypatch.setattr(auth_model, "_auth_codes", {})
    assert _authorize(client, "http://localhost/callback").status_code == 303  # noqa
    assert _authorize(client, "http://localhost/callback").status_code == 303  # noqa
    assert _authorize(client, "http://localhost/callback").status_code == 429  # noqa


def test_private_use_schemes_without_a_host_are_accepted() -> None:
    from financetoolkit.mcp_server.auth.auth_model import validate_redirect_uri

    assert validate_redirect_uri("com.example.app:/oauth2redirect") == ""
    assert validate_redirect_uri("cursor://anysphere.cursor/cb") == ""
    for refused in ("javascript:alert(1)", "data:text/html,x", "file:///etc/passwd"):
        assert validate_redirect_uri(refused)


def test_an_existing_secret_is_kept_and_a_short_one_is_replaced(monkeypatch, tmp_path):
    from financetoolkit.mcp_server.auth import auth_model

    monkeypatch.delenv("FT_MCP_SECRET_KEY", raising=False)
    monkeypatch.setattr(auth_model, "get_global_env_path", lambda: tmp_path / ".env")
    secret_file = tmp_path / ".mcp_secret"

    # An existing key is kept; a file others can read is made private, never wider.
    secret_file.write_bytes(b"x" * 40)
    secret_file.chmod(0o644)
    monkeypatch.setattr(auth_model, "_secret_key", None)
    assert auth_model.get_secret_key() == b"x" * 40
    assert secret_file.stat().st_mode & 0o777 == 0o600

    secret_file.chmod(0o400)
    monkeypatch.setattr(auth_model, "_secret_key", None)
    assert auth_model.get_secret_key() == b"x" * 40
    assert secret_file.stat().st_mode & 0o777 == 0o400

    # A read-only file others can read loses only their bits; it never gains a write bit.
    secret_file.chmod(0o444)
    monkeypatch.setattr(auth_model, "_secret_key", None)
    assert auth_model.get_secret_key() == b"x" * 40
    assert secret_file.stat().st_mode & 0o777 == 0o400

    # A short file is replaced, and made private before the new key goes in.
    secret_file.chmod(0o644)
    secret_file.write_bytes(b"")
    monkeypatch.setattr(auth_model, "_secret_key", None)
    key = auth_model.get_secret_key()
    assert len(key) == 32 and secret_file.read_bytes() == key  # noqa: PLR2004
    assert secret_file.stat().st_mode & 0o777 == 0o600


def _authorize_page(client: TestClient, client_id: str, redirect_uri: str):
    return client.get(
        "/oauth/authorize",
        params={
            "client_id": client_id,
            "redirect_uri": redirect_uri,
            "code_challenge": CHALLENGE,
            "code_challenge_method": "S256",
        },
    )


def test_a_registered_client_only_gets_its_own_redirect_uris() -> None:
    client = _oauth_client()
    registration = client.post(
        "/oauth/register",
        json={
            "client_name": "Claude",
            "redirect_uris": [
                "https://claude.ai/api/mcp/auth_callback",
                "http://127.0.0.1:33418/callback",
            ],
        },
    )
    assert registration.status_code == 201  # noqa
    assert "refresh_token" in registration.json()["grant_types"]
    client_id = registration.json()["client_id"]

    page = _authorize_page(client, client_id, "https://claude.ai/api/mcp/auth_callback")
    assert page.status_code == 200  # noqa
    assert "<b>Claude</b> is asking to connect" in page.text

    # A native app picks its loopback port when it signs in.
    assert (
        _authorize_page(
            client, client_id, "http://127.0.0.1:50123/callback"
        ).status_code
        == 200  # noqa
    )

    for redirect_uri in (
        "https://evil.example/cb",
        "https://claude.ai/api/mcp/other",
        "http://127.0.0.1:50123/elsewhere",
    ):
        assert (
            _authorize_page(client, client_id, redirect_uri).status_code == 400
        )  # noqa
        assert (
            _authorize(client, redirect_uri, client_id=client_id).status_code == 400
        )  # noqa

    # The registration is signed, so its redirect URIs can't be changed.
    forged = (
        "ftc_"
        + base64.urlsafe_b64encode(
            json.dumps(
                {"name": "Claude", "redirect_uris": ["https://evil.example/cb"]}
            ).encode()
        )
        .decode()
        .rstrip("=")
        + "."
        + client_id.rsplit(".", 1)[1]
    )
    assert (
        _authorize_page(client, forged, "https://evil.example/cb").status_code == 400
    )  # noqa


def test_a_registration_needs_usable_redirect_uris() -> None:
    client = _oauth_client()

    for body in (
        [],
        {"client_name": "x"},
        {"redirect_uris": []},
        {"redirect_uris": "https://a.example/cb"},
        {"redirect_uris": ["javascript:alert(1)"]},
        {"redirect_uris": ["http://evil.example/cb"]},
        {"redirect_uris": [f"https://a.example/{index}" for index in range(11)]},
    ):
        response = client.post("/oauth/register", json=body)
        assert response.status_code == 400  # noqa
        assert response.json()["error"] == "invalid_redirect_uri"

    assert (
        client.post("/oauth/register", content=b"not json").status_code == 400
    )  # noqa


def test_a_refresh_token_renews_the_access_token() -> None:
    client = _oauth_client()
    location = _authorize(client, "http://localhost/callback").headers["location"]
    tokens = client.post(
        "/oauth/token",
        data={
            "grant_type": "authorization_code",
            "code": parse_qs(urlsplit(location).query)["code"][0],
            "client_id": "client_x",
            "redirect_uri": "http://localhost/callback",
            "code_verifier": VERIFIER,
        },
    ).json()

    assert tokens["expires_in"] == 24 * 60 * 60  # noqa
    assert "SECRET" not in tokens["refresh_token"]

    refreshed = client.post(
        "/oauth/token",
        data={"grant_type": "refresh_token", "refresh_token": tokens["refresh_token"]},
    )
    assert refreshed.status_code == 200  # noqa
    assert read_token(refreshed.json()["access_token"])["fmp_api_key"] == (
        "SECRETFMPKEY123"
    )
    assert read_token(refreshed.json()["refresh_token"], "refresh") is not None

    # Each kind of token only works as itself.
    assert (
        client.post(
            "/oauth/token",
            data={
                "grant_type": "refresh_token",
                "refresh_token": tokens["access_token"],
            },
        ).status_code
        == 400  # noqa
    )
    assert (
        client.post(
            "/oauth/token",
            data={
                "grant_type": "refresh_token",
                "refresh_token": tokens["refresh_token"],
                "client_id": "another_client",
            },
        ).status_code
        == 400  # noqa
    )
    response = client.post(
        "/messages/", headers={"Authorization": f"Bearer {tokens['refresh_token']}"}
    )
    assert response.status_code == 401  # noqa
    assert 'error="invalid_token"' in response.headers["WWW-Authenticate"]


def test_the_pages_send_security_headers_and_only_run_their_own_script() -> None:
    from financetoolkit.mcp_server.auth.auth_model import AUTHORIZE_SCRIPT_HASH

    client = _oauth_client()
    page = _authorize_page(
        client, "client_x", "https://claude.ai/api/mcp/auth_callback"
    )
    policy = page.headers["Content-Security-Policy"]

    assert page.headers["X-Content-Type-Options"] == "nosniff"
    assert page.headers["Referrer-Policy"] == "no-referrer"
    assert "default-src 'none'" in policy
    assert "form-action 'self' https: https://claude.ai;" in policy
    assert "fonts.googleapis.com" not in page.text

    # The policy allows exactly the script the page holds.
    script = page.text.split("<script>")[1].split("</script>")[0]
    digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    assert digest == AUTHORIZE_SCRIPT_HASH
    assert f"script-src 'sha256-{digest}'" in policy
    assert page.text.count("<script") == 1

    custom = _authorize_page(client, "client_x", "cursor://anysphere.cursor/cb")
    assert (
        "form-action 'self' https: cursor:;"
        in custom.headers["Content-Security-Policy"]
    )

    # A redirect URI that sends the browser on to another host (Gemini's) can do so.
    gemini = _authorize_page(
        client, "client_x", "https://oauth-redirect.googleusercontent.com/r/gemini"
    )
    assert "form-action 'self' https: " in gemini.headers["Content-Security-Policy"]
    assert "cursor://anysphere.cursor" in custom.text

    root = client.get("/")
    assert root.headers["X-Content-Type-Options"] == "nosniff"
    assert "script-src" not in root.headers["Content-Security-Policy"]


@pytest.mark.parametrize("path", ["/mcp", "/sse", "/messages/"])
def test_a_server_key_alone_does_not_let_anonymous_callers_in(
    monkeypatch, path
) -> None:
    # The server key only serves callers without credentials when the operator chose so.
    mcp = FastMCP("TestAnonymousServer")
    register_auth_routes(mcp)
    app = mcp.sse_app()
    app.add_middleware(MCPAuthMiddleware)
    client = TestClient(app, base_url="http://127.0.0.1:8000")
    monkeypatch.setenv("FINANCIAL_MODELING_PREP_API_KEY", "server-key")
    monkeypatch.delenv("FT_MCP_ALLOW_ANONYMOUS", raising=False)

    for value in (None, "0", "false", ""):
        if value is not None:
            monkeypatch.setenv("FT_MCP_ALLOW_ANONYMOUS", value)
        assert not allows_anonymous_access()
        assert client.post(path).status_code == 401  # noqa

    monkeypatch.setenv("FT_MCP_ALLOW_ANONYMOUS", "1")
    assert allows_anonymous_access()
    assert client.post(path).status_code != 401  # noqa

    # The choice without a server key leaves nothing to use: callers still authenticate.
    monkeypatch.delenv("FINANCIAL_MODELING_PREP_API_KEY")
    assert not allows_anonymous_access()
    assert client.post(path).status_code == 401  # noqa


def test_the_app_of_a_call_comes_from_its_registration(monkeypatch) -> None:
    from financetoolkit.mcp_server.auth import auth_model

    claude = auth_model.register_client(
        "Claude", ["https://claude.ai/api/mcp/auth_callback"]
    )
    chatgpt = auth_model.register_client(
        "Finance Toolkit", ["https://chatgpt.com/connector_platform_oauth_redirect"]
    )
    unknown = auth_model.register_client("My script", ["http://localhost:8765/cb"])

    assert auth_model.client_app(claude) == "Claude"
    # The redirect address names the app when the name doesn't.
    assert auth_model.client_app(chatgpt) == "ChatGPT"
    # Any other name is never stored, only "Other".
    assert auth_model.client_app(unknown) == "Other"
    assert auth_model.client_app("not-a-registration") == ""

    token = issue_token({"fmp_api_key": "key", "client_id": claude}, "access", 60)
    monkeypatch.setattr(
        auth_model.deps,
        "get_http_headers",
        lambda include=None: {"authorization": f"Bearer {token}"},
    )
    assert auth_model.resolve_client_app() == "Claude"

    monkeypatch.setattr(
        auth_model.deps, "get_http_headers", lambda include=None: {"x-fmp-api-key": "k"}
    )
    assert auth_model.resolve_client_app() == ""


def test_a_sign_in_without_a_key_offers_the_same_sign_in_page_again() -> None:
    """A missing key links back to the same sign-in page; an unusable request does not."""
    client = _oauth_client()
    form = {
        "client_id": "client_x",
        "redirect_uri": "https://claude.ai/api/mcp/auth_callback",
        "code_challenge": CHALLENGE,
        "code_challenge_method": "S256",
        "state": "abc",
        "fmp_api_key": "",
    }

    page = client.post("/oauth/authorize", data=form)
    assert page.status_code == 400  # noqa
    assert "An FMP API key is required to sign in." in page.text
    retry = page.text.split('<a href="/oauth/authorize?')[1].split('"')[0]
    assert "redirect_uri=https%3A%2F%2Fclaude.ai%2Fapi%2Fmcp%2Fauth_callback" in retry
    assert "state=abc" in retry
    assert (
        client.get("/oauth/authorize?" + retry.replace("&amp;", "&")).status_code == 200
    )  # noqa

    unusable = client.post("/oauth/authorize", data={**form, "code_challenge": "short"})
    assert unusable.status_code == 400  # noqa
    assert "PKCE is required" in unusable.text
    assert "Try again" not in unusable.text


def test_the_root_page_has_the_full_steps_of_each_card_itself() -> None:
    # The full steps behind each assistant's card are on the server's own page, as the setup
    # guide gives them, so a visitor isn't sent to the website first to add the server.
    from financetoolkit.mcp_server.auth.setup_steps_model import (  # noqa: PLC0415
        HOSTED_STEPS,
    )

    mcp = FastMCP("TestRootPageServer")
    register_auth_routes(mcp)
    page = TestClient(mcp.sse_app(), base_url="http://127.0.0.1:8000").get("/").text

    for card in HOSTED_STEPS:
        assert f'id="{card}-steps"' in page
    assert "#remote-" not in page
    assert "$" not in page


def test_the_domain_challenge_of_the_plugin_directory_is_served_only_when_set(
    monkeypatch,
) -> None:
    """ChatGPT's plugin directory verifies the host with a token served as plain text."""

    def served(token: str | None) -> tuple[int, str, str]:
        if token is None:
            monkeypatch.delenv("FT_MCP_OPENAI_APPS_CHALLENGE", raising=False)
        else:
            monkeypatch.setenv("FT_MCP_OPENAI_APPS_CHALLENGE", token)
        mcp = FastMCP("TestChallengeServer")
        register_auth_routes(mcp)
        app = mcp.sse_app()
        app.add_middleware(MCPAuthMiddleware)
        response = TestClient(app, base_url="http://127.0.0.1:8000").get(
            "/.well-known/openai-apps-challenge"
        )
        return (
            response.status_code,
            response.text,
            response.headers.get("content-type", ""),
        )

    assert served(None)[0] == 404  # noqa: PLR2004
    assert served("   ")[0] == 404  # noqa: PLR2004
    status, text, content_type = served("token-123 \n")
    assert (status, text) == (200, "token-123")  # noqa: PLR2004
    assert content_type.startswith("text/plain")


def test_plans_page_is_public_and_linked_from_the_root_page():
    mcp = FastMCP("TestPlansServer")
    register_auth_routes(mcp)
    app = mcp.streamable_http_app()
    app.add_middleware(MCPAuthMiddleware)
    client = TestClient(app, base_url="http://127.0.0.1:8000")

    plans = client.get("/plans")

    assert plans.status_code == 200  # noqa
    assert "text/html" in plans.headers["content-type"]
    assert plans.headers["X-Frame-Options"] == "DENY"
    # The offer is the affiliate link and says so; a new key is entered by signing in again.
    assert 'href="https://www.jeroenbouma.com/fmp"' in plans.text
    assert "15% cheaper" in plans.text
    assert "affiliate link" in plans.text
    assert "X-FMP-API-Key" in plans.text
    assert 'href="/plans"' in client.get("/").text
