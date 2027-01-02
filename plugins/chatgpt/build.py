"""
Builds the ZIP that is uploaded to ChatGPT's plugin directory.

The plugin is a thin package: a manifest, the connection to the hosted MCP server and skills.
The workflow skills are written from the prompts of the server (`mcp_server/config.yaml`), so
they never drift from the calls the server documents. `validate` checks the package against
the rules of the submission (names, lengths, HTTPS URLs, icons, paths, JSON), so a problem is
found here and not after the upload.

Usage: python plugins/chatgpt/build.py [output.zip]
"""

import json
import re
import struct
import sys
import zipfile
from pathlib import Path

import yaml

PLUGIN = Path(__file__).resolve().parent
ROOT = PLUGIN.parents[1]
CONFIG = ROOT / "financetoolkit" / "mcp_server" / "config.yaml"
ICON = ROOT / "plugins" / "claude" / "mcpb" / "finance_toolkit_icon.png"
SERVER = "https://financetoolkit.jeroenbouma.com"
NAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")
SEMVER_PATTERN = re.compile(r"\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.-]+)?")
COLOR_PATTERN = re.compile(r"#[0-9A-Fa-f]{6}")
URL_FIELDS = ("websiteURL", "supportURL", "privacyPolicyURL", "termsOfServiceURL")


def skill_name(prompt_name: str) -> str:
    """The skill directory and name of a server prompt: company_analysis -> company-analysis."""
    return prompt_name.replace("_", "-")


def numbered_steps(text: str) -> str:
    """Puts each numbered step ("1. ", "2. ", ...) of a prompt on its own paragraph, in sequence only."""
    position = 0
    number = 1
    while (found := text.find(f" {number}. ", position)) != -1:
        text = f"{text[:found]}\n\n{text[found + 1:]}"
        position = found + 3
        number += 1
    # The closing instruction ("Then write ...") after the last step is a paragraph of its own.
    head, last = text[:position], text[position:]
    return head + last.replace(". Then ", ".\n\nThen ", 1)


def skill_text(prompt: dict, rules: str) -> str:
    """
    The SKILL.md of a server prompt: what it is for, the inputs to ask the user for, the calls to
    make in order and the rules every answer follows.

    Args:
        prompt (dict): The prompt of the configuration: name, title, description, arguments, text.
        rules (str): The rules added to the end of every prompt.

    Returns:
        str: The skill with its front matter.
    """
    arguments = prompt.get("arguments", [])
    defaults = {argument["name"]: argument.get("default", "") for argument in arguments}
    description = " ".join(prompt["description"].split())
    front = yaml.safe_dump(
        {
            "name": skill_name(prompt["name"]),
            "description": f"{description} Use when the user asks for this analysis.",
        },
        sort_keys=False,
        width=1000,
        allow_unicode=True,
    )
    inputs = "\n".join(
        f"- `{argument['name']}`: {' '.join(argument['description'].split())}"
        for argument in arguments
    )
    example = "; ".join(
        f"{name} = {value}" for name, value in defaults.items() if value
    )
    if example:
        inputs += f"\n\nExample inputs when none are given: {example}."
    steps = " ".join(prompt["text"].split())
    steps = re.sub(r"\{(\w+)\}", lambda match: f"<{match.group(1)}>", steps)
    steps = numbered_steps(steps)
    notes = " ".join(rules.split()).removeprefix("Rules for the answer: ")
    notes = notes[:1].upper() + notes[1:]
    title = prompt.get("title") or prompt["name"]
    return (
        f"---\n{front}---\n\n# {title}\n\n"
        "## Inputs\n\nAsk the user for these; when one is left out, use the example given "
        f"or pick as described.\n\n{inputs}\n\n"
        "## Calls\n\nA call written as `valuation get_price_to_earnings_ratio` is the tool `valuation` with "
        f"`indicator='get_price_to_earnings_ratio'`; the other values are its arguments.\n\n{steps}\n\n"
        f"## Rules for the answer\n\n{notes}\n"
    )


def generated_skills() -> dict[str, str]:
    """The workflow skills written from the server's prompts, per `skills/<name>/SKILL.md` path."""
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    rules = config.get("prompt_rules", "")
    return {
        f"skills/{skill_name(prompt['name'])}/SKILL.md": skill_text(prompt, rules)
        for prompt in config["prompts"]
    }


def text_file(path: Path) -> bytes:
    """
    A text file of the plugin with LF line endings, as in the repository. A Windows checkout
    (Git's core.autocrlf) has CRLF, which the front matter of a skill can't start with, and the
    ZIP would differ from one built elsewhere.
    """
    return path.read_bytes().replace(b"\r\n", b"\n")


def files() -> dict[str, bytes]:
    """Every file of the package, per path inside the ZIP (the plugin root is the ZIP root)."""
    package = {
        "plugin.json": text_file(PLUGIN / "plugin.json"),
        "mcp.json": text_file(PLUGIN / "mcp.json"),
        "skills/get-started/SKILL.md": text_file(
            PLUGIN / "skills/get-started/SKILL.md"
        ),
        "assets/logo.png": ICON.read_bytes(),
        "assets/icon.png": ICON.read_bytes(),
    }
    package.update({path: text.encode() for path, text in generated_skills().items()})
    return package


def codex_files(package: dict[str, bytes]) -> dict[str, bytes]:
    """
    The same package in the Codex format, which the submission accepts as well: the manifest in
    `.codex-plugin/plugin.json` without `$schema`, its interface at the root and the connection
    in `.mcp.json` without a transport type.

    Args:
        package (dict[str, bytes]): The package in the portable format, as `files` gives it.

    Returns:
        dict[str, bytes]: The package in the Codex format.
    """
    manifest = json.loads(package["plugin.json"])
    manifest.pop("$schema")
    extension = manifest.pop("extensions")["com.openai"]
    manifest["skills"] = "./skills/"
    manifest["mcpServers"] = "./.mcp.json"
    manifest["interface"] = extension.pop("interface")
    manifest["extensions"] = {"com.openai": extension}
    servers = json.loads(package["mcp.json"])["mcpServers"]
    for server in servers.values():
        server.pop("type")
    converted = {
        path: data
        for path, data in package.items()
        if path not in ("plugin.json", "mcp.json")
    }
    converted[".codex-plugin/plugin.json"] = (
        json.dumps(manifest, indent=2) + "\n"
    ).encode()
    converted[".mcp.json"] = (
        json.dumps({"mcpServers": servers}, indent=2) + "\n"
    ).encode()
    return converted


def png_size(data: bytes) -> tuple[int, int]:
    """The width and height of a PNG."""
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG file")
    return struct.unpack(">II", data[16:24])


def luminance(color: str) -> float:
    """The relative luminance of a #RRGGBB colour (WCAG)."""
    channels = [int(color[index : index + 2], 16) / 255 for index in (1, 3, 5)]
    linear = [
        c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels
    ]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def contrast(first: str, second: str) -> float:
    """The WCAG contrast ratio of two #RRGGBB colours."""
    light, dark = sorted((luminance(first), luminance(second)), reverse=True)
    return (light + 0.05) / (dark + 0.05)


def https(url: object, limit: int) -> bool:
    """Whether a value is an absolute HTTPS URL within the limit, without credentials or fragment."""
    return (
        isinstance(url, str)
        and url.startswith("https://")
        and len(url) <= limit
        and "@" not in url.split("/")[2]
        and "#" not in url
    )


def validate(package: dict[str, bytes]) -> list[str]:
    """
    Checks a package against the rules of the plugin submission.

    Args:
        package (dict[str, bytes]): The files of the package per path.

    Returns:
        list[str]: The problems found, empty when the package passes.
    """
    problems: list[str] = []

    def check(condition: bool, message: str) -> None:
        if not condition:
            problems.append(message)

    for path in package:
        check(
            not path.startswith("/")
            and ".." not in path.split("/")
            and "\\" not in path,
            f"unsafe path {path}",
        )
    check(len(package) <= 5000, "too many files")
    try:
        manifest = json.loads(package["plugin.json"])
        mcp = json.loads(package["mcp.json"])
    except (KeyError, ValueError) as error:
        return [f"plugin.json or mcp.json missing or not JSON: {error}"]

    check(
        manifest.get("$schema")
        == "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json",
        "plugin.json $schema",
    )
    name = manifest.get("name", "")
    check(
        bool(NAME_PATTERN.fullmatch(name)) and len(name) <= 64,
        "name must be letters, digits, _ or -, at most 64",
    )
    check(
        bool(SEMVER_PATTERN.fullmatch(manifest.get("version", ""))),
        "version must be semantic",
    )
    check(
        0 < len(manifest.get("description", "")) <= 1024,
        "description must be 1-1024 characters",
    )
    author = manifest.get("author", {})
    check(
        0 < len(author.get("name", "")) <= 120, "author.name is required, at most 120"
    )
    check("url" not in author or https(author["url"], 2048), "author.url must be HTTPS")
    check(
        "email" not in author,
        "author.email would be public: leave it out unless it is meant to be",
    )
    check(https(manifest.get("homepage"), 2048), "homepage must be HTTPS")
    check(len(manifest.get("keywords", [])) <= 25, "at most 25 keywords")
    check(
        "hooks" not in json.dumps(manifest) and "apps" not in manifest,
        "no hooks or app references",
    )

    extension = manifest.get("extensions", {}).get("com.openai", {})
    interface = extension.get("interface", {})
    limits = {
        "displayName": 30,
        "shortDescription": 30,
        "longDescription": 4000,
        "developerName": 80,
    }
    for field, limit in limits.items():
        value = interface.get(field, "")
        check(
            0 < len(value) <= limit,
            f"interface.{field} must be 1-{limit} characters (is {len(value)})",
        )
    check(
        interface.get("shortDescription", "x").count("\n") == 0,
        "shortDescription is one line",
    )
    check(interface.get("category") == "Finance", "category")
    capabilities = interface.get("capabilities", [])
    check(
        len(capabilities) <= 20 and all(0 < len(item) <= 120 for item in capabilities),
        "capabilities",
    )
    for field in URL_FIELDS:
        check(https(interface.get(field), 1024), f"interface.{field} must be HTTPS")
    prompts = interface.get("defaultPrompt", [])
    check(
        len(prompts) <= 3 and len(set(prompts)) == len(prompts),
        "at most 3 unique default prompts",
    )
    for prompt in prompts:
        check(
            0 < len(prompt) <= 128 and "@" not in prompt,
            f"default prompt: {prompt[:30]}",
        )
    for field, background in (("brandColor", "#FFFFFF"), ("brandColorDark", "#212121")):
        color = interface.get(field, "")
        if not isinstance(color, str) or not COLOR_PATTERN.fullmatch(color):
            problems.append(f"{field} format")
            continue
        check(contrast(color, background) >= 2, f"{field} contrast with {background}")
    for field in ("logo", "composerIcon"):
        path = interface.get(field, "")
        check(path.startswith("./"), f"{field} path starts with ./")
        data = package.get(path.removeprefix("./"))
        if data is None:
            problems.append(f"{field} file {path} is not in the package")
            continue
        width, height = png_size(data)
        check(
            width == height and 48 <= width <= 4096 and len(data) <= 5 * 1024 * 1024,
            f"{field} must be square, 48-4096 px, at most 5 MiB",
        )

    onboarding = extension.get("onboardingSkill", "")
    check(onboarding.removeprefix("./") in package, "onboardingSkill file is missing")
    review = extension.get("review", {})
    cases = review.get("test_cases", {})
    check(len(cases.get("positive", [])) == 5, "five positive test cases")
    check(len(cases.get("negative", [])) == 3, "three negative test cases")
    for case in cases.get("positive", []):
        check(
            all(
                case.get(key)
                for key in (
                    "description",
                    "prompt",
                    "tools_triggered",
                    "expected_behavior",
                )
            ),
            f"positive case incomplete: {case.get('description')}",
        )
    for case in cases.get("negative", []):
        check(
            all(case.get(key) for key in ("description", "prompt")),
            f"negative case incomplete: {case.get('description')}",
        )
    for forbidden in ("test_credentials", "reviewer_instructions"):
        check(
            forbidden not in json.dumps(manifest),
            f"{forbidden} belongs in the dashboard, not the ZIP",
        )

    servers = mcp.get("mcpServers", {})
    check(
        mcp.get("$schema") == "https://agent-plugins.org/schemas/1.0.0/mcp.schema.json",
        "mcp.json $schema",
    )
    check(len(servers) == 1, "exactly one MCP server")
    for server in servers.values():
        check(server.get("type") == "streamable-http", "server type")
        check(
            https(server.get("url"), 2048) and server["url"].startswith(SERVER),
            "server url must be the hosted server over HTTPS",
        )
        check("headers" not in server, "no fixed headers in a public submission")
        auth = server.get("extensions", {}).get("com.openai", {}).get("auth", {})
        check(auth.get("type") == "oauth", "auth type")
        for field in ("authorizationUrl", "tokenUrl", "registrationUrl"):
            check(https(auth.get(field), 2048), f"auth.{field} must be HTTPS")
        check(
            auth.get("client") == {"mode": "dcr"},
            "dynamic client registration carries only its mode",
        )
        check(
            "clientSecret" not in json.dumps(auth)
            and "api_key" not in json.dumps(auth),
            "no secrets in the ZIP",
        )

    skills = [path for path in package if path.startswith("skills/")]
    check(bool(skills), "at least one skill")
    names = []
    for path in skills:
        parts = path.split("/")
        check(
            len(parts) == 3 and parts[2] == "SKILL.md" and not parts[1].startswith("."),
            f"skill layout {path}",
        )
        text = package[path].decode()
        match = re.match(r"---\n(.*?)\n---\n(.+)", text, re.S)
        if match is None:
            problems.append(f"{path} has no front matter and body")
            continue
        front = yaml.safe_load(match.group(1))
        check(front.get("name") == parts[1], f"{path} name must match its folder")
        check(
            0 < len(str(front.get("description", ""))) <= 1024,
            f"{path} description must be 1-1024 characters",
        )
        check(len(f"{name}:{front.get('name', '')}") <= 64, f"{path} identity too long")
        check(bool(match.group(2).strip()), f"{path} body is empty")
        names.append(front.get("name"))
    check(len(names) == len(set(names)), "skill names are unique")
    return problems


def write(package: dict[str, bytes], output: Path) -> None:
    """Writes a package as a ZIP with the plugin at its root and readable files."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(package):
            entry = zipfile.ZipInfo(path, date_time=(2026, 1, 1, 0, 0, 0))
            entry.external_attr = 0o644 << 16
            archive.writestr(entry, package[path], zipfile.ZIP_DEFLATED)


def build(output: Path, codex_format: bool = False) -> list[str]:
    """
    Writes the ZIP when the package passes; returns the problems otherwise.

    Args:
        output (Path): The ZIP to write.
        codex_format (bool): Whether to write the package in the Codex format (the fallback when
            the portable format is refused). Defaults to False.

    Returns:
        list[str]: The problems found, empty when the ZIP is written.
    """
    package = files()
    problems = validate(package)
    if problems:
        return problems
    write(codex_files(package) if codex_format else package, output)
    return []


if __name__ == "__main__":
    target = (
        Path(sys.argv[1]) if len(sys.argv) > 1 else Path("finance-toolkit-plugin.zip")
    )
    twin = target.with_name(f"{target.stem}-codex-format.zip")
    found = build(target) + build(twin, codex_format=True)
    for problem in found:
        print("PROBLEM:", problem)
    print("not written" if found else f"{target} and {twin} written")
    sys.exit(1 if found else 0)
