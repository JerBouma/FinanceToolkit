"""Diagnostics Model"""

__docformat__ = "google"

import contextlib
import logging
import re
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar

from financetoolkit.utilities.logger_model import add_redaction, get_logger, redact

# The warnings and errors the Finance Toolkit logs while one tool call runs, so that a call
# that returns no data can say why, such as a missing API key or an unreachable source,
# instead of only "No data available". A context variable keeps concurrent calls apart.
_CALL_MESSAGES: ContextVar[list[str] | None] = ContextVar(
    "financetoolkit_call_messages", default=None
)
_CALL_INPUT_INFO: ContextVar[list[str] | None] = ContextVar(
    "financetoolkit_call_input_info", default=None
)
# The messages of the call that qualify an answer by what they are rather than by their words
# (see qualifies_answer), so an answer with rows says what it leaves out and why.
_CALL_QUALIFIERS: ContextVar[list[str] | None] = ContextVar(
    "financetoolkit_call_qualifiers", default=None
)
# The notes of the running call made from the state of the Toolkit that answered it (relabelled
# fiscal years, converted statements, tickers without prices), kept with a cached answer, as a
# Toolkit that serves it from the cache in another process has none of that state.
_CALL_STATE_NOTES: ContextVar[list[str] | None] = ContextVar(
    "financetoolkit_call_state_notes", default=None
)

# How many distinct reasons, and how many characters of each, a response includes.
MAXIMUM_REASONS = 3
MAXIMUM_REASON_LENGTH = 300

# How a key is passed to the MCP server, which differs from the Python arguments the
# library's own messages name.
FMP_KEY_HINT = (
    "A FinancialModelingPrep API key is required for this tool. Local setup: set "
    "FINANCIAL_MODELING_PREP_API_KEY in your environment or .env file. Hosted setup: sign in "
    "on the server's authorization page when your client asks, or pass your key in the "
    "`X-FMP-API-Key` header. A free key is available at https://www.jeroenbouma.com/fmp"
)
FRED_KEY_HINT = (
    "A FRED API key is required for this indicator. Local setup: set FRED_API_KEY in your "
    "environment or .env file; a key is free at https://fred.stlouisfed.org/docs/api/api_key.html. "
    "On the hosted server it means the server's own key is missing."
)

# The package's messages about FinancialModelingPrep end with where to get a key or a higher
# plan, written for its users: an offer with the sign-up link. An answer of the server says
# what the key or plan gives access to instead, so the sentences with the link or the offer
# are left out of it and, where they were the only ones to say so, replaced by a plain one.
FMP_SIGNUP_LINK = "https://www.jeroenbouma.com/fmp"
FMP_OFFER_PATTERN = re.compile(
    rf"{re.escape(FMP_SIGNUP_LINK)}|affiliate link", re.IGNORECASE
)
SENTENCE_END_PATTERN = re.compile(r"(?<=[.;!?])\s+|\n+")
# Where a plan stops an answer, the way to a higher plan: the sign-in page that asked for the key
# appears only once, when the assistant connects, so how to sign in with a new key is told here, in one
# sentence that replaces the package's "consider upgrading" advice.
FMP_PLAN_NOTE = (
    "A higher plan of FinancialModelingPrep covers this; to sign in with its new key, "
    "remove the Finance Toolkit connector and add it again."
)
UPGRADE_ADVICE_PATTERN = re.compile(r"\bupgrad\w*", re.IGNORECASE)
FMP_KEY_NOTE = "A FinancialModelingPrep API key gives access to this data."
PLAN_WORDS_PATTERN = re.compile(r"\b(?:plan|subscription|upgrad\w*)\b", re.IGNORECASE)
KEY_WORDS_PATTERN = re.compile(r"\b(?:api[ _]?key|key)\b", re.IGNORECASE)


def shorten_reason(reason: str, maximum: int = MAXIMUM_REASON_LENGTH) -> str:
    """
    A reason cut to at most `maximum` characters where a sentence (or a clause before a
    semicolon) ends, so it reads as whole sentences, or else where a word ends, with "..."
    for what is left out. A cut at a sentence keeps at least half of the characters.

    Args:
        reason (str): The reason.
        maximum (int, optional): The most characters to keep. Defaults to
            MAXIMUM_REASON_LENGTH.

    Returns:
        str: The reason, unchanged when it is short enough.
    """
    if len(reason) <= maximum:
        return reason

    ends = [
        match.start()
        for match in SENTENCE_END_PATTERN.finditer(reason)
        if maximum // 2 <= match.start() < maximum
    ]
    if ends:
        return reason[: ends[-1]].rstrip(";,") + (
            "" if reason[ends[-1] - 1] in ".!?" else "."
        )

    cut = reason[: maximum - 3]
    if " " in cut:
        cut = cut[: cut.rindex(" ")]

    return cut.rstrip(" ,;:(") + "..."


def without_fmp_offer(message: str) -> str:
    """
    A message of the package as an answer of the server gives it: without the sentences that
    offer a FinancialModelingPrep key or plan with the sign-up link. A message about a plan ends
    with a plain sentence on what a higher plan covers instead of the advice to upgrade, and one
    that only mentioned a key in the offer gets a sentence on what a key gives access to.

    Args:
        message (str): The logged message.

    Returns:
        str: The message for the answer, unchanged when it has no such offer.
    """
    if not FMP_OFFER_PATTERN.search(message):
        return message

    sentences = [
        part.strip() for part in SENTENCE_END_PATTERN.split(message) if part.strip()
    ]
    kept = [
        sentence for sentence in sentences if not FMP_OFFER_PATTERN.search(sentence)
    ]
    left_out = " ".join(
        sentence for sentence in sentences if FMP_OFFER_PATTERN.search(sentence)
    )

    text = " ".join(kept)

    if PLAN_WORDS_PATTERN.search(message):
        kept = [
            sentence for sentence in kept if not UPGRADE_ADVICE_PATTERN.search(sentence)
        ]
        kept.append(FMP_PLAN_NOTE)
    elif KEY_WORDS_PATTERN.search(left_out) and not KEY_WORDS_PATTERN.search(text):
        kept.append(FMP_KEY_NOTE)

    # A sentence cut at a semicolon keeps its own end; one that lost its full stop gets it back.
    return " ".join(
        (
            sentence
            if sentence.endswith((".", "!", "?", ":"))
            else sentence.rstrip(";,") + "."
        )
        for sentence in kept
    )


# The package's messages name its Python API: a setting of the Toolkit, a Portfolio object
# and Python's booleans. An answer of the server names the argument of the tool instead
# (currency='EUR', accept_licence=true), as there is no Toolkit to create.
PYTHON_WORDING = (
    (re.compile(r"\bToolkit\(\.\.\., (\w+=[^)]*)\)"), r"\1"),
    (re.compile(r" and the Toolkit does not come from a Portfolio"), ""),
    (re.compile(r"\b(\w+)=True\b"), r"\1=true"),
    (re.compile(r"\b(\w+)=False\b"), r"\1=false"),
)


def with_tool_arguments(message: str) -> str:
    """
    A message of the package in the words of the server's tools (`PYTHON_WORDING`).

    Args:
        message (str): The message.

    Returns:
        str: The message with the tool arguments in place of the Python API.
    """
    for pattern, replacement in PYTHON_WORDING:
        message = pattern.sub(replacement, message)

    return message


# The generic message the error handler logs for any failed metric, only worth passing on
# when nothing more specific was logged.
# It starts with the name of the method (error_model.handle_errors), where a warning that
# explains why a model has no value starts with the model.
GENERIC_FAILURE_PATTERN = re.compile(r"^_?[a-z]+_\w+ could not be calculated\b")
# The same message for a refusal, which says why itself: sector and country bounds, or all
# limits together, that the weights of an optimizer or of the check of given weights cannot
# meet or that cannot be read (optimization_model.get_weight_constraints). Named by its words,
# as the notes are: any other ValueError can be a library's for want of data.
REFUSAL_PATTERN = re.compile(
    r" could not be calculated\b.*?\. ValueError: (?:"
    r"No weights meet all the constraints together\b"
    r"|No asset has the (?:Sector|Country) "
    r"|The (?:minimum|bounds|minimum and maximum) of (?:Sector|Country) "
    r")"
)


class _CallMessageHandler(logging.Handler):
    """Collects the warnings and errors logged during the tool call that is running."""

    def emit(self, record: logging.LogRecord) -> None:
        messages = _CALL_MESSAGES.get()

        # A message for users of the package (logger_model.FOR_PACKAGE_USERS), such as where to
        # get a key, is no part of an answer.
        if messages is None or getattr(record, "for_package_users", False):
            return

        # The inputs an option model reports (show_input_info) are logged as information;
        # they are kept apart from the warnings, for the answer's notes only.
        if record.levelno < logging.WARNING:
            input_info = _CALL_INPUT_INFO.get()
            with contextlib.suppress(Exception):
                message = record.getMessage()
                if input_info is not None and message.startswith(INPUT_INFO_PREFIXES):
                    input_info.extend(line for line in message.splitlines() if line)
            return

        try:
            message = without_fmp_offer(record.getMessage())
        except Exception:  # noqa: BLE001
            # A message that cannot be formatted is not worth failing a tool call for.
            return

        messages.append(message)
        qualifiers = _CALL_QUALIFIERS.get()
        if qualifiers is not None and qualifies_answer(record):
            qualifiers.append(message)


def qualifies_answer(record: logging.LogRecord) -> bool:
    """
    Whether a logged message qualifies any answer of the call, also one with rows: an error,
    as something that was asked for could not be retrieved or calculated (a source that
    could not be reached, a metric that failed for a ticker), or a warning logged with
    logger_model.QUALIFIES_ANSWER, such as a cached copy standing in for an unreachable
    source. Other warnings qualify an answer when their words do (MISSING_DATA_PATTERN).

    Args:
        record (logging.LogRecord): The logged record.

    Returns:
        bool: True when the message belongs beside the rows of an answer.
    """
    return record.levelno >= logging.ERROR or bool(
        getattr(record, "qualifies_answer", False)
    )


_HANDLER = _CallMessageHandler(level=logging.INFO)

# How the option models' input information (show_input_info) begins.
INPUT_INFO_PREFIXES = (
    "Based on the period",
    "Dividend Yield:",
    "Up Movement:",
    "Down Movement:",
    "Risk Neutral Probability:",
    "Risk Free Rate:",
)


def _install_handler() -> None:
    """Attaches the collecting handler to the Finance Toolkit logger once."""
    toolkit_logger = get_logger()

    if _HANDLER not in toolkit_logger.handlers:
        toolkit_logger.addHandler(_HANDLER)
        # The collected messages reach the client, so they are redacted like the log.
        add_redaction(toolkit_logger)


def current_call_messages() -> list[str] | None:
    """
    The messages collected so far for the tool call that is running, or None outside one.
    The provider adds the messages of a cached result to it, as they are not logged again.

    Returns:
        list[str] | None: The collected messages, which may be extended.
    """
    return _CALL_MESSAGES.get()


@contextmanager
def capture_call_messages() -> Generator[list[str]]:
    """
    Collects the warnings and errors the Finance Toolkit logs while the block runs,
    including those of the worker threads it starts.

    Yields:
        list[str]: The collected messages, filled while the block runs.
    """
    _install_handler()
    messages: list[str] = []
    token = _CALL_MESSAGES.set(messages)
    input_token = _CALL_INPUT_INFO.set([])
    qualifiers_token = _CALL_QUALIFIERS.set([])
    state_notes_token = _CALL_STATE_NOTES.set([])

    try:
        yield messages
    finally:
        _CALL_MESSAGES.reset(token)
        _CALL_INPUT_INFO.reset(input_token)
        _CALL_QUALIFIERS.reset(qualifiers_token)
        _CALL_STATE_NOTES.reset(state_notes_token)


def current_call_qualifiers() -> list[str] | None:
    """
    The messages of the running tool call that qualify its answer (see qualifies_answer),
    or None outside one. The provider adds those of a cached result to it.

    Returns:
        list[str] | None: The qualifying messages, which may be extended.
    """
    return _CALL_QUALIFIERS.get()


def set_call_state_notes(notes: list[str]) -> None:
    """
    Sets the notes made from the state of the Toolkit that answered the running tool call,
    replacing those of an earlier attempt of the same call (asked again without a benchmark).

    Args:
        notes (list[str]): The notes.
    """
    state_notes = _CALL_STATE_NOTES.get()
    if state_notes is not None:
        state_notes[:] = notes


def call_state_notes() -> list[str]:
    """
    The notes made from the state of the Toolkit that answered the running tool call,
    worked out with the answer or kept with it in the cache.

    Returns:
        list[str]: The notes, empty outside a call or when there are none.
    """
    return list(_CALL_STATE_NOTES.get() or [])


def add_call_input_info(lines: list[str]) -> None:
    """
    Adds input information to the running tool call, such as that of a cached answer.

    Args:
        lines (list[str]): The lines to add.
    """
    input_info = _CALL_INPUT_INFO.get()
    if input_info is not None:
        input_info.extend(lines)


def call_input_info() -> list[str]:
    """
    The input information an option model logged during the running tool call, such as
    the stock prices and volatilities it used (show_input_info).

    Returns:
        list[str]: The lines, empty outside a call or when nothing was logged.
    """
    return list(_CALL_INPUT_INFO.get() or [])


# The warnings that qualify a result: tickers left out of it, such as "No quote data is
# available for EURUSD=X.", and metrics that do not apply to some of them, such as the
# Altman Z-Score of an insurer, and countries an indicator does not cover.
MISSING_DATA_PATTERN = re.compile(
    r"^No (?:[\w-]+ )*data (?:is available|found) for\b|\bdoes not apply to\b"
    r"|^The following countries are not available for\b"
    # The metrics a factor analysis cannot rank, left out of an answer for the others.
    r"|\bleft out of the factor analysis\b"
    # A ticker or pair whose data cannot carry a measure (helpers.calculate_each), and the
    # periods with too few returns for one.
    r"|^No .+, which is left out: |^The L-moment risk measure is empty where\b"
    # A matrix of a handful of returns (1 and -1 for two), weights scaled to one and prices
    # left in another currency: an answer with data that reads otherwise.
    r"|\btoo few for a covariance or correlation\b|^The weights sum to\b"
    r"|\bcurrenc(?:y|ies)\b[^.]*\b(?:left unconverted|not converted)\b"
    # A change that is empty because the period it compares with has no value.
    r"|^No change for .+ (?:has|have) no value\.$"
    # The years of a long-run price index its inflation rate does not describe as it reads.
    r"|^The Global Macro Database repeats\b|^Prices in .+ rose more than tenfold\b"
    # Option prices from a last trade or a wide quote rather than the live market.
    r"|\bmay not reflect the live market\b"
    # Economic data that end earlier than the publisher's own latest figures.
    r"|^The claims report of the Department of Labor goes up to\b"
    # A rolling transform step whose windows a skipped period empties.
    r"|\bwindow of '\w+:\d+' that includes it is missing\.$"
    # A transform whose windows are longer than the history before the date range.
    r"|^transform='.+' needs \d+ .+, or use a shorter window\.$"
    # Option inputs taken from less than a year of prices before the pricing date.
    r"|\bless than a year, so the volatility is taken over them\b"
    # A ticker for which the test finds no bubble: an answer, not missing data.
    r"|^No bubble episode is found for\b"
    # Portfolio construction: weights held partly in cash (or borrowed) or scaled to one, returns in
    # several currencies added up as listed, and a late listing that shortens the sample.
    r"|^The weights sum to \d+\.\d+(?::| and are scaled)"
    r"|^The assets' prices are in different currencies\b|^The sample starts on\b"
    # Black-Litterman's default market weights, today's market caps whatever the date range.
    r"|^The market weights are the assets' market capitalizations of today\b"
    # A Toolkit with a currency: a ticker left unconverted, and intraday data, which is not.
    r"|^No currency found for\b|^The intraday data is in the currency\b"
    r"|^No exchange rate to \w+ is available (?:up to|for|between)\b"
    r"|\bThe prices between .+ are left out\.$"
    # The countries an Economics indicator has no first releases of with point_in_time.
    r"|\bwith point_in_time=True leaves out\b"
    # A point in time range in which no figure of the indicator was published.
    r"|\bhas no release published between .+ with point_in_time=True\b"
    # A maturity shorter or longer than a government bond yield curve quotes, whose spreads are empty.
    r"|\bbeyond the maturities the .+ yield curve quotes\b"
    # The Cost of Equity of a company whose country has no equity risk premium, and market
    # values of a first period the daily prices do not reach.
    r"|^No country equity risk premium is available for the countries\b"
    r"|^The daily prices do not reach back to the end of\b"
    # Quarterly columns of a company that reports less often, whose flows span more time.
    r"|\bcover more than a quarter per column\b"
    # A cost of debt on the Toolkit's risk free rate for companies that report in another currency.
    r"|^The pre-tax cost of debt adds the default spread to the risk free rate of the Toolkit\b"
    # The Total of a basket of the tickers with a statement for the period, without the others.
    r"|^The Total of the basket leaves out\b"
)

# The notes among those that say how the values of an answer read (in another currency,
# from a shorter sample, scaled) rather than why values are missing, so they are no reason
# for an answer without values when the call logged anything else, such as the error that
# stopped it.
VALUE_NOTE_PATTERN = re.compile(
    r"\btoo few for a covariance or correlation\b|^The weights sum to\b"
    r"|\bcurrenc(?:y|ies)\b[^.]*\b(?:left unconverted|not converted)\b"
    r"|^The Global Macro Database repeats\b|^Prices in .+ rose more than tenfold\b"
    r"|\bmay not reflect the live market\b"
    r"|\bless than a year, so the volatility is taken over them\b"
    r"|^The assets' prices are in different currencies\b|^The sample starts on\b"
    r"|^The market weights are the assets' market capitalizations of today\b"
    r"|^No currency found for\b|^The intraday data is in the currency\b"
    r"|^The daily prices do not reach back to the end of\b"
    r"|\bcover more than a quarter per column\b"
    r"|^The fiscal years of these companies end in different months\b"
    r"|^The Total of the basket leaves out\b"
)

# The warning for a request FinancialModelingPrep left without data (fmp_model.report_unanswered_request):
# an answer that needs several statements, prices and yields logs one per request and symbol, which the
# notes take together per reason.
UNANSWERED_NOTE_PATTERN = re.compile(
    r"^No data is available for Financial Modeling Prep's (?P<endpoint>\S+) request"
    r"(?: of (?P<symbol>\S+))?: (?P<reason>.+), so what it holds is missing from the answer\.$"
)


# The warning an option chain of one expiry logs when it cannot be retrieved
# (yfinance_model.get_option_chain): an analysis over every expiry logs one per expiry,
# which the notes take together per ticker.
EXPIRY_NOTE_PATTERN = re.compile(
    r"^No options data is available for (?P<ticker>\S+) expiring on (?P<date>\S+), so it "
    r"is left out \((?P<error>.*)\)\.$"
)
# What Yahoo Finance answers for an expiry of a ticker without any listed options.
NO_EXPIRATIONS = "Available expirations are: []"


def _expiry_notes_per_ticker(notes: list[str]) -> list[str]:
    """
    The notes with the options a ticker misses per expiry taken together, in the place of
    its first one: a ticker without any listed options gets one note that says so, and one
    without some expiries one note that names them.

    Args:
        notes (list[str]): The notes.

    Returns:
        list[str]: The notes, with one per ticker for its missing expiries.
    """
    missing: dict[str, list[re.Match]] = {}
    for note in notes:
        if match := EXPIRY_NOTE_PATTERN.match(note):
            missing.setdefault(match["ticker"], []).append(match)

    combined: list[str] = []
    for note in notes:
        match = EXPIRY_NOTE_PATTERN.match(note)
        if match is None:
            combined.append(note)
            continue
        expiries = missing.pop(match["ticker"], None)
        if not expiries:
            continue
        if len(expiries) == 1:
            combined.append(note)
        elif all(NO_EXPIRATIONS in expiry["error"] for expiry in expiries):
            combined.append(
                f"No options data is available for {match['ticker']}, so it is left out: "
                "Yahoo Finance returned no options for it."
            )
        else:
            dates = [expiry["date"] for expiry in expiries]
            combined.append(
                f"No options data is available for {match['ticker']} expiring on "
                f"{', '.join(dates[:-1])} and {dates[-1]}, so those expiries are left out "
                f"({expiries[0]['error']})."
            )

    return combined


# The notes that make an empty table with its columns the answer itself (no bubble episode
# in the range) rather than a call without data.
EMPTY_ANSWER_PATTERN = re.compile(r"^No bubble episode is found for\b")


def _unanswered_requests_together(notes: list[str]) -> list[str]:
    """
    The notes of the requests FinancialModelingPrep left without data for the same reason taken
    together, in the place of the first: one note that names every endpoint with its symbols, so
    an answer that took many requests from a limited plan is not a list of them. A reason that
    holds one request stays as it is.

    Args:
        notes (list[str]): The notes.

    Returns:
        list[str]: The notes, with one per reason for the requests left without data.
    """
    requests: dict[str, dict[str, list[str]]] = {}
    counts: dict[str, int] = {}

    for note in notes:
        if match := UNANSWERED_NOTE_PATTERN.match(note):
            symbols = requests.setdefault(match["reason"], {}).setdefault(
                match["endpoint"], []
            )
            counts[match["reason"]] = counts.get(match["reason"], 0) + 1
            if match["symbol"]:
                symbols.append(match["symbol"])

    combined: list[str] = []
    for note in notes:
        match = UNANSWERED_NOTE_PATTERN.match(note)
        if match is None:
            combined.append(note)
            continue
        reason = match["reason"]
        if reason not in requests:
            continue
        endpoints = requests.pop(reason)
        if counts[reason] == 1:
            combined.append(note)
            continue
        parts = [
            f"{endpoint} ({', '.join(symbols)})" if symbols else endpoint
            for endpoint, symbols in endpoints.items()
        ]
        combined.append(
            f"No data is available for Financial Modeling Prep's requests: {reason}, so what it holds is "
            f"missing from the answer unless Yahoo Finance gave it. Requests without data: {'; '.join(parts)}."
        )

    return combined


def missing_data_notes(
    messages: list[str] | None, qualifiers: list[str] | None = None
) -> list[str]:
    """
    The warnings that qualify a result, so a client sees which tickers are missing rather
    than finding them silently absent, and for which a metric does not apply: the messages
    that qualify an answer by what they are (an error or a flagged warning, see
    qualifies_answer), such as a source that could not be reached, and the warnings whose
    words do (MISSING_DATA_PATTERN).

    Args:
        messages (list[str] | None): The messages collected during the call.
        qualifiers (list[str] | None): The messages among them that qualify the answer
            by what they are. Defaults to None.

    Returns:
        list[str]: The first line of each distinct warning, credentials redacted.
    """
    notes: list[str] = []
    qualifying = set(qualifiers or [])

    for message in messages or []:
        first_line = redact(message.strip().splitlines()[0]) if message.strip() else ""

        if (
            first_line
            and (message in qualifying or MISSING_DATA_PATTERN.search(first_line))
            and first_line not in notes
        ):
            notes.append(first_line)

    return _expiry_notes_per_ticker(_unanswered_requests_together(notes))


def summarize_reasons(
    messages: list[str] | None, qualifiers: list[str] | None = None
) -> str | None:
    """
    Turns the collected messages into a short reason for a response without data.

    A missing API key is answered with how to pass one to the MCP server. Otherwise the
    reason is the first line of each distinct message, with any credential redacted, and
    the generic "could not be calculated" message only when nothing specific was logged.
    Next to a refusal (`REFUSAL_PATTERN`) only an error is specific, such as a source that
    could not be reached: the refusal is the reason otherwise, and a warning stays what it
    was, a note of the answer (`missing_data_notes`) or no part of it. A note on how values
    read (`VALUE_NOTE_PATTERN`, such as prices left in their own currency) says nothing of
    why there are none, so it is the reason only when nothing else was logged: the failure
    of the calculation, which names its cause, comes first.

    Args:
        messages (list[str] | None): The collected messages.
        qualifiers (list[str] | None): The messages among them that qualify the answer
            by what they are (an error or a flagged warning, see `qualifies_answer`), which
            stay specific next to a refusal. Defaults to None.

    Returns:
        str | None: The reasons joined by " | ", or None when there are none.
    """
    messages = [message for message in messages or [] if message and message.strip()]
    text = " ".join(messages)

    if "FinancialModelingPrep API key" in text:
        return FMP_KEY_HINT
    if "FRED API key" in text:
        return FRED_KEY_HINT

    refusals = [message for message in messages if REFUSAL_PATTERN.search(message)]
    qualifying = set(qualifiers or [])
    specific = [
        message
        for message in messages
        if not GENERIC_FAILURE_PATTERN.search(message)
        and (not refusals or message in qualifying)
    ]
    causes = [message for message in specific if not VALUE_NOTE_PATTERN.search(message)]
    failures = [
        message for message in messages if GENERIC_FAILURE_PATTERN.search(message)
    ]
    reasons: list[str] = []

    for message in causes or refusals or failures or specific or messages:
        first_line = with_tool_arguments(redact(message.strip().splitlines()[0]))

        if len(first_line) > MAXIMUM_REASON_LENGTH:
            first_line = shorten_reason(first_line)

        if first_line not in reasons:
            reasons.append(first_line)

    reasons = _unanswered_requests_together(reasons)[:MAXIMUM_REASONS]

    return " | ".join(reasons) if reasons else None
