"""Setup Steps Model"""

__docformat__ = "google"

import html

# The full steps behind each assistant's card on the server's own page, as the setup guide on the
# website gives them (https://www.jeroenbouma.com/projects/financetoolkit/mcp#installation), so a
# visitor doesn't need the website to add the server. Each step is HTML; $url stands for the
# server URL, filled in by the page.

FMP_LINK = '<a href="https://www.jeroenbouma.com/fmp">FMP API key</a>'
SERVER_URL_CODE = '<code class="url">$url</code>'

# The steps behind each card of the hosted server.
HOSTED_STEPS = {
    "chatgpt": (
        "To add the server by hand instead of through the plugin directory. Whether you can add a custom "
        "plugin depends on your plan, and in a Business or Enterprise workspace an admin may need to "
        "allow it.",
        [
            'Open <a href="https://chatgpt.com/plugins">Plugins</a>, click the <b>+</b> button and select '
            "<b>Add custom MCP server</b>.",
            f"Enter a name, e.g. <b>Finance Toolkit</b>, and under <b>Connection</b> paste {SERVER_URL_CODE}",
            "Choose <b>OAuth</b> as the authentication, review the warning and confirm.",
            "Select <b>Create as a plugin</b> and install it.",
            "In a chat, type <b>@</b> and select <b>Finance Toolkit</b>. The first time, a browser window "
            f"asks for your {FMP_LINK}; enter it once.",
        ],
        "",
    ),
    "claude": (
        "To add the server by hand instead of through the connector directory:",
        [
            'Open Claude Desktop or <a href="https://claude.ai">claude.ai</a> and go to '
            "<b>Customize &rarr; Connectors</b>.",
            "Click <b>+ Add</b> and select <b>Add custom connector</b>.",
            f"Enter a name, e.g. <b>Finance Toolkit</b>, paste {SERVER_URL_CODE} and click <b>Continue</b>.",
            "Review the detected authentication settings. Claude detects that the server uses OAuth; leave "
            "that as it is and click <b>Continue</b>.",
            "Click <b>Add</b>. The first time Claude uses the connector, a browser window asks for your "
            f"{FMP_LINK}; enter it once and the server remembers it.",
        ],
        "On a Team or Enterprise plan, an owner adds the connector once under <b>Organization settings "
        "&rarr; Connectors</b> (<b>Add &rarr; Custom &rarr; Web</b>), after which members click "
        "<b>Connect</b> next to it under <b>Customize &rarr; Connectors</b>.",
    ),
    "gemini": (
        "The Gemini app on the web connects MCP servers through its Developer Mode. Whether it shows up "
        "depends on your account and country.",
        [
            'Open <a href="https://gemini.google.com">gemini.google.com</a>, click the gear next to your name '
            "at the bottom left and choose <b>Developer Mode</b>.",
            "In <b>Choose an app</b>, click <b>Create new</b>.",
            f"Under <b>MCP server URL</b>, paste {SERVER_URL_CODE} and click <b>Next</b>.",
            "Gemini asks you to link your Google account to the server. Continue, and a browser window asks "
            f"for your {FMP_LINK}; enter it once and click <b>Authorize Access</b>.",
            "In a chat, type <b>@</b> to pick the Finance Toolkit, or just ask a financial question.",
        ],
        "",
    ),
    "grok": (
        "",
        [
            'Open <a href="https://grok.com/connectors">Connectors</a> on grok.com, click '
            "<b>New connector</b> and choose <b>Custom</b>.",
            f"Enter a name, e.g. <b>Finance Toolkit</b>, and paste {SERVER_URL_CODE}",
            "Save it. The first time Grok uses the connector, a browser window asks for your "
            f"{FMP_LINK}; enter it once.",
        ],
        "",
    ),
    "copilot": (
        "Microsoft 365 Copilot reaches MCP servers through an agent you build in Copilot Studio, which "
        "needs a Copilot Studio licence or trial on your work account.",
        [
            'In <a href="https://copilotstudio.microsoft.com">Copilot Studio</a>, open an agent or click '
            "<b>Create &rarr; New agent</b>.",
            "Go to <b>Tools</b>, click <b>Add a tool</b>, then <b>New tool</b>, and choose "
            "<b>Model Context Protocol</b>.",
            "Enter a server name, e.g. <b>Finance Toolkit</b>, a short description such as <b>Financial "
            f"ratios, valuation, risk and macro data</b>, and paste {SERVER_URL_CODE}",
            "Under <b>Authentication</b>, choose <b>OAuth 2.0</b> and then <b>Dynamic discovery</b>: Copilot "
            "Studio registers itself with the server, so there&rsquo;s no client ID or secret to fill in. "
            "Click <b>Create</b>.",
            "Click <b>Next</b>, open the <b>Connection</b> list and choose <b>Create new connection</b>. A "
            f"browser window asks for your {FMP_LINK}; enter it once, then click <b>Add and configure</b>.",
            "To use it in Microsoft 365 Copilot or Teams, <b>Publish</b> the agent and add it under "
            "<b>Channels &rarr; Teams and Microsoft 365 Copilot</b>. Each person who uses it connects once "
            "with their own FMP key.",
        ],
        "",
    ),
}


def render_steps(intro: str, steps: list[str], outro: str = "") -> str:
    """
    Render a client's steps: an optional paragraph before them, the numbered steps and an
    optional paragraph after them.

    Args:
        intro (str): The HTML before the steps, empty for none.
        steps (list[str]): The steps, each as HTML.
        outro (str): The HTML after the steps, empty for none. Defaults to "".

    Returns:
        str: The HTML of the steps.
    """
    return (
        (f"<p>{intro}</p>" if intro else "")
        + '<ol class="steps">'
        + "".join(f"<li>{step}</li>" for step in steps)
        + "</ol>"
        + (f"<p>{outro}</p>" if outro else "")
    )


def render_full_steps(card: str, label: str = "Full steps") -> str:
    """
    Render the full steps behind a card of the hosted server as a section that opens on a click.

    Args:
        card (str): The card's key in HOSTED_STEPS.
        label (str): The text that opens it. Defaults to "Full steps".

    Returns:
        str: The HTML of the section.
    """
    intro, steps, outro = HOSTED_STEPS[card]

    return (
        f'<details class="more" id="{card}-steps"><summary>{html.escape(label)}</summary>'
        + render_steps(intro, steps, outro)
        + "</details>"
    )
