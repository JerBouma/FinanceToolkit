"""DTCC Swap Data Repository Model"""

__docformat__ = "google"

import io
import zipfile
from datetime import date

import pandas as pd
import requests

from financetoolkit.cache import policy_model
from financetoolkit.economics.helpers import collect_cached_data, require_columns
from financetoolkit.utilities.requests_model import TOOLKIT_HEADERS, get_request

# US rules require swaps to be reported to a repository that publishes each trade without
# the parties' names. DTCC's repository offers, without an API key, one file per day with
# every interest rate swap message it disseminated that day under the CFTC's rules.
TRADES_URL = (
    "https://pddata.dtcc.com/ppd/api/report/cumulative/cftc/"
    "CFTC_CUMULATIVE_RATES_{:%Y_%m_%d}.zip"
)

# The columns of the file that are kept, of its more than a hundred.
COLUMNS = [
    "Dissemination Identifier",
    "Original Dissemination Identifier",
    "Action type",
    "Event type",
    "UPI FISN",
    "UPI Underlier Name",
    "Execution Timestamp",
    "Effective Date",
    "Expiration Date",
    "Fixed rate-Leg 1",
    "Fixed rate-Leg 2",
    "Spread-Leg 1",
    "Spread-Leg 2",
    "Notional amount-Leg 1",
    "Package indicator",
    "Non-standardized term indicator",
    "Other payment type",
]

# The product name of an overnight index swap starts with this, followed by its currency.
OVERNIGHT_INDEX_SWAP = "NA/Swap OIS "


def get_swap_trades(trade_date: date) -> pd.DataFrame:
    """
    Retrieves the messages on overnight index swaps DTCC's swap data repository disseminated
    on a day under the CFTC's reporting rules: new trades and the corrections and errors
    reported on them.

    Args:
        trade_date (date): The day.

    Returns:
        pd.DataFrame: One row per message with the columns in COLUMNS as text, empty for a
        day without a file (such as the current day).

    Raises:
        ValueError: DTCC could not be reached, so whether the day has trades is unknown.
    """
    answered = False

    def fetch() -> pd.DataFrame:
        nonlocal answered
        try:
            response = get_request(
                TRADES_URL.format(trade_date),
                extra_headers=TOOLKIT_HEADERS,
                timeout=120,
            )
        except requests.exceptions.HTTPError as error:
            # A day that has not ended, or that is older than the files DTCC keeps.
            status = getattr(error.response, "status_code", None)
            if status == 404:  # noqa: PLR2004
                answered = True
                return pd.DataFrame()
            raise

        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            content = io.BytesIO(archive.read(archive.namelist()[0]))
        trades = pd.read_csv(content, dtype=str, usecols=lambda name: name in COLUMNS)

        require_columns(trades, set(COLUMNS), "DTCC swap trades")
        answered = True

        return trades[
            trades["UPI FISN"].str.startswith(OVERNIGHT_INDEX_SWAP, na=False)
        ].reset_index(drop=True)

    trades = collect_cached_data(
        source=policy_model.DTCC,
        dataset="swap_trades",
        entity=trade_date.isoformat(),
        fetch=fetch,
        description=f"swap trades of {trade_date}",
        expect_empty=True,
    )
    # An unreachable day must not be read as one without trades, which an earlier day
    # would then stand in for.
    if trades.empty and not answered:
        raise ValueError(
            f"DTCC could not be reached for the swap trades of {trade_date}"
        )

    return trades
