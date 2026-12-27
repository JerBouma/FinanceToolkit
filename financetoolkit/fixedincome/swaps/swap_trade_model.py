"""Traded Swap Rates Module"""

__docformat__ = "google"

import pandas as pd

from financetoolkit.utilities.error_model import check_option

# The overnight rate the swaps of each currency float on, as the underlier names it.
OVERNIGHT_INDICES = {
    "USD": "SOFR",
    "EUR": "EuroSTR",
    "GBP": "SONIA",
    "JPY": "TONA",
    "CHF": "SARON",
    "CAD": "CORRA",
    "AUD": "AONIA",
}

# A spot swap starts within a week of its trade date (two business days and a holiday), and
# a swap of whole years ends within about ten days of an anniversary of its start.
MAXIMUM_START_LAG_DAYS = 7
MAXIMUM_TENOR_DEVIATION_YEARS = 0.03


def get_traded_swap_rates(trades: pd.DataFrame, currency: str = "USD") -> pd.DataFrame:
    """
    Calculate the traded swap rates of each maturity: the median fixed rate of the new spot
    overnight index swaps in one day of public trade reports.

    A swap data repository publishes every reported trade, so its records show the rate at
    which swaps changed hands. A single trade can be far from the market, for instance when
    it is one part of a larger deal or carries a payment up front, which is why such trades
    are left out and the median of the others is taken.

    The formula is as follows:

    - Traded Rate = Median(Rate_i)

    Where $$Rate_i$$ is the fixed rate of swap i, over the new swaps of one maturity in whole years that float on the
    overnight rate of the currency, start within seven days of their trade date, have no
    spread on the floating rate, no upfront payment, no non-standard terms and are not part
    of a package.

    Args:
        trades (pd.DataFrame): The messages of a day, as `dtcc_model.get_swap_trades` returns
            them.
        currency (str, optional): The currency of the swaps. Options are: "USD" (SOFR),
            "EUR" (euro short-term rate), "GBP" (SONIA), "JPY" (TONA), "CHF" (SARON), "CAD"
            (CORRA), "AUD" (AONIA). Defaults to "USD".

    Returns:
        pd.DataFrame: The Traded Rate (decimal), the number of Trades and their Notional (in
        the currency of the swap) by maturity in years. A repository caps the notional it
        publishes for large trades, so the Notional is a lower bound.
    """
    check_option("currency", currency, list(OVERNIGHT_INDICES))
    columns = ["Traded Rate", "Trades", "Notional"]
    empty = pd.DataFrame(columns=columns, index=pd.Index([], name="Maturity"))
    if trades.empty:
        return empty

    # A correction or an error names the message before it, which leads back to the trade.
    # A column without a single value would otherwise be read as numbers.
    trades = trades.astype(str)
    previous = dict(
        zip(
            trades["Dissemination Identifier"],
            trades["Original Dissemination Identifier"],
        )
    )
    cancelled, corrections = set(), {}
    for index, message in trades.iterrows():
        if message["Action type"] not in ("CORR", "EROR"):
            continue
        root, seen = message["Original Dissemination Identifier"], set()
        while isinstance(previous.get(root), str) and root not in seen:
            seen.add(root)
            root = previous[root]
        if message["Action type"] == "EROR":
            cancelled.add(root)
        else:
            corrections[root] = index

    new = trades[(trades["Action type"] == "NEWT") & (trades["Event type"] == "TRAD")]
    new = new[~new["Dissemination Identifier"].isin(cancelled)]
    rows = [
        corrections.get(identifier, index)
        for index, identifier in new["Dissemination Identifier"].items()
    ]
    swaps = trades.loc[rows]

    numbers = {
        name: pd.to_numeric(
            swaps[name].str.replace(",", "").str.rstrip("+"), errors="coerce"
        )
        for name in [
            "Fixed rate-Leg 1",
            "Fixed rate-Leg 2",
            "Spread-Leg 1",
            "Spread-Leg 2",
            "Notional amount-Leg 1",
        ]
    }
    effective = pd.to_datetime(swaps["Effective Date"], errors="coerce")
    expiration = pd.to_datetime(swaps["Expiration Date"], errors="coerce")
    executed = pd.to_datetime(swaps["Execution Timestamp"].str[:10], errors="coerce")
    years = (expiration - effective).dt.days / 365.25
    rate = numbers["Fixed rate-Leg 1"].fillna(numbers["Fixed rate-Leg 2"])

    selected = (
        swaps["UPI FISN"].eq(f"NA/Swap OIS {currency}")
        & swaps["UPI Underlier Name"].str.contains(
            OVERNIGHT_INDICES[currency], case=False, regex=False, na=False
        )
        & (effective - executed).dt.days.between(0, MAXIMUM_START_LAG_DAYS)
        & (years.round() >= 1)
        & ((years - years.round()).abs() <= MAXIMUM_TENOR_DEVIATION_YEARS)
        & rate.notna()
        & numbers["Spread-Leg 1"].fillna(0).eq(0)
        & numbers["Spread-Leg 2"].fillna(0).eq(0)
        # A swap on a term rate (such as CME Term SOFR) is not one on the overnight rate.
        & ~swaps["UPI Underlier Name"].str.contains(
            "Term", case=False, regex=False, na=False
        )
        # UFRO is an upfront payment and UWIN one on an early close; other payments, such
        # as principal exchanges, are part of the terms of a swap.
        & ~swaps["Other payment type"].str.contains("UFRO|UWIN", na=False)
        & swaps["Package indicator"].ne("TRUE")
        & swaps["Non-standardized term indicator"].ne("TRUE")
    )
    if not selected.any():
        return empty

    result = (
        pd.DataFrame(
            {
                "Maturity": years[selected].round().astype(int),
                "Rate": rate[selected],
                "Notional": numbers["Notional amount-Leg 1"][selected],
            }
        )
        .groupby("Maturity")
        .agg(
            **{
                "Traded Rate": ("Rate", "median"),
                "Trades": ("Rate", "size"),
                "Notional": ("Notional", "sum"),
            }
        )
    )

    return result
