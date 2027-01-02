"""Funds Model: the prices of other assets and the weightings of funds the portfolio analyses use."""

from collections.abc import Callable
from typing import TYPE_CHECKING

import pandas as pd

from financetoolkit.helpers import match_holdings
from financetoolkit.portfolio.construction.attribution.attribution_model import (
    SECTOR_NAMES,
)
from financetoolkit.utilities import logger_model

logger = logger_model.get_logger()

if TYPE_CHECKING:
    from financetoolkit.toolkit_controller import Toolkit


def get_prices(
    tickers: list[str],
    start: str,
    end: str,
    other_toolkit: Callable[..., "Toolkit"],
    currency: str | None = None,
) -> pd.DataFrame:
    """
    Retrieve the daily adjusted close of other assets, such as the holdings of a benchmark.

    Args:
        tickers (list[str]): The tickers.
        start (str): The start date (YYYY-MM-DD).
        end (str): The end date (YYYY-MM-DD).
        other_toolkit (Callable[..., Toolkit]): Builds a Toolkit of other tickers between two
            dates, and with a currency as its fourth argument one whose prices are converted to
            it, sharing the API key, cache and source of the caller's.
        currency (str | None, optional): The currency to convert the prices to, e.g. "EUR":
            every date has the last price at the exchange rate of that date, as the value at
            the start or end of a stress scenario is. Defaults to None, the currency each
            asset is listed in.

    Returns:
        pd.DataFrame: The daily adjusted close per ticker (columns), without rows when there
            are no prices. With a currency, a ticker without an exchange rate for these dates
            has no prices, and there are no rows when none of them has one; both are logged.
    """
    if currency:
        try:
            return other_toolkit(tickers, start, end, currency)._get_currency_prices()
        except ValueError as error:
            # No ticker has an exchange rate on these dates (those of an early crisis).
            logger.warning(
                "%s The prices between %s and %s are left out.", error, start, end
            )
            return pd.DataFrame(columns=tickers)

    historical = other_toolkit(tickers, start, end).get_historical_data(period="daily")
    if historical.empty:
        return pd.DataFrame(columns=tickers)
    adjusted = historical["Adj Close"]
    if isinstance(adjusted, pd.Series):
        adjusted = adjusted.to_frame(tickers[0])
    return adjusted


def get_fund_weights(
    kind: str,
    tickers: list[str],
    api_key: str,
    own_tickers: list[str],
    own_fund_data: Callable[[str], pd.DataFrame | pd.Series | None],
    start: str,
    end: str,
    other_toolkit: Callable[[list[str], str, str], "Toolkit"],
) -> pd.DataFrame:
    """
    Retrieve the sector, country or holding weights of funds.

    The sectors a fund names as an index provider does (Information Technology, Financials)
    are named as those of a stock's profile and of `SECTOR_ETFS` (Technology, Financial
    Services), see `SECTOR_NAMES`. The data of all of the caller's own tickers is read from
    its Toolkit, so it is retrieved once; other funds (a benchmark), or some of the own
    tickers, come from a Toolkit of their own.

    Args:
        kind (str): The weights to retrieve. Options are: "sector" (sector weightings),
            "country" (country weightings), "holdings" (the weight of each holding),
            "information" (the fund information, whose columns tell which tickers are funds).
        tickers (list[str]): The funds.
        api_key (str): The Financial Modeling Prep API key; without one there are no country weights, and only
            the ten largest holdings of a fund.
        own_tickers (list[str]): The tickers of the caller's Toolkit.
        own_fund_data (Callable[[str], pd.DataFrame | pd.Series | None]): Returns a fund
            dataset ("sector_weightings", "country_weightings", "holdings" or "information") of the caller's
            own tickers.
        start (str): The start date (YYYY-MM-DD) of the Toolkit of other funds.
        end (str): The end date (YYYY-MM-DD) of the Toolkit of other funds.
        other_toolkit (Callable[[list[str], str, str], Toolkit]): Builds a Toolkit of other
            tickers between two dates, sharing the API key, cache and source of the caller's.

    Returns:
        pd.DataFrame: The weights per category (rows) and fund (columns), empty when there
            are none.
    """
    # Without an API key there are no country weightings, which the method using them reports
    # once, rather than every request.
    if not api_key and kind == "country":
        return pd.DataFrame()
    # The own data covers every ticker of the Toolkit, stocks included, each of which
    # would be reported as without fund data; other tickers, or some of the own, get a
    # Toolkit of their own, which shares the cache.
    fund_data = (
        own_fund_data
        if set(tickers) == set(own_tickers)
        else other_toolkit(tickers, start, end)._collect_fund_data  # noqa: SLF001
    )
    if kind == "sector":
        result = fund_data("sector_weightings")
        # A sector under another name (Information Technology for Technology) is added to
        # its own, so funds and stocks share one name per sector.
        if isinstance(result, pd.DataFrame | pd.Series) and not result.empty:
            result = result.groupby(
                lambda sector: SECTOR_NAMES.get(sector, sector), sort=False
            ).sum(min_count=1)
    elif kind == "country":
        result = fund_data("country_weightings")
    elif kind == "information":
        result = fund_data("information")
    else:
        holdings = fund_data("largest_holdings")
        if holdings is None or holdings.empty:
            return pd.DataFrame()
        # One fund comes back indexed by holding, several by fund and holding.
        if not isinstance(holdings.index, pd.MultiIndex):
            holdings = pd.concat({tickers[0]: holdings})
        # A holding without a symbol (a bond, cash, physical gold) is named by its ISIN or
        # name, so it stays a line of its own rather than joining every other one in an
        # empty name, and the funds' holdings are matched on an identifier both give (the
        # ISIN, else the CUSIP), so one security counts once whichever way a fund lists it.
        weights = pd.Series(
            pd.to_numeric(holdings["Weight"], errors="coerce").to_numpy(),
            index=pd.MultiIndex.from_arrays(
                [holdings.index.get_level_values(0), match_holdings(holdings)]
            ),
        )
        result = pd.DataFrame(
            {
                fund: lines.droplevel(0).groupby(level=0).sum()
                for fund, lines in weights.groupby(level=0, sort=False)
            }
        )
    if result is None:
        return pd.DataFrame()
    if isinstance(result, pd.Series):
        result = result.to_frame(tickers[0])
    return result
