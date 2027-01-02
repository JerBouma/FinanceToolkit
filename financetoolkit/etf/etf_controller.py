"""ETF Module"""

__docformat__ = "google"

import numbers
from collections.abc import Callable

import numpy as np
import pandas as pd

from financetoolkit.currencies_model import write_share_class
from financetoolkit.etf import etf_model
from financetoolkit.helpers import label_holdings, match_holdings
from financetoolkit.portfolio import portfolio_model
from financetoolkit.utilities.dataframe_model import filter_shown_columns
from financetoolkit.utilities.error_model import (
    InvalidArgumentError,
    check_option,
    check_period,
    count_request_failures,
    handle_errors,
    validate_window,
)
from financetoolkit.utilities.logger_model import get_logger
from financetoolkit.utilities.sources_model import track_sources
from financetoolkit.utilities.statistics_model import PERIODS_PER_YEAR, apply_rounding

# The examples' output tables are wider than the line length.
# ruff: noqa: E501

logger = get_logger()

BENCHMARK_TICKER = "Benchmark"
# The trading days the liquidity is measured over: the last year.
TRADING_DAYS = 252
# The most days the close compared with the NAV may lie before the NAV's date (a weekend).
NAV_PRICE_DAYS = 3
FREQUENCIES = {"weekly": "W", "monthly": "M", "quarterly": "Q", "yearly": "Y"}
# Symbols are short; a longer identifier is an ISIN or a name.
MAXIMUM_SYMBOL_LENGTH = 10
# The NAV is struck at the 16:00 New York close, so an update at any time is of the last close
# 16 hours or more before it (an update before the open is of the previous day's close).
NAV_CLOSE_HOURS = 16
# The premium to the close of the trading day before the NAV Date within which a NAV, whose
# premium to the close of its NAV Date is larger, is taken to be of that day: an issuer can
# publish a NAV a trading day later than the update suggests.
NAV_DATE_TOLERANCE = 0.0025
# A premium or discount beyond half the NAV is a data error (a NAV in another unit or
# currency, a stale price), not a market price.
MAXIMUM_PREMIUM = 0.5


def _major_currency(currency: object) -> tuple[str | None, float]:
    """
    The major currency of a currency code and the factor to it, e.g. GBp (pence, also
    written GBX) is GBP 0.01, as are ZAc (ZAR) and ILA (ILS). The minor units are those of
    the portfolio module, matched in any casing except GBP, which is pounds and not pence.
    """
    if not isinstance(currency, str) or not currency.strip():
        return None, 1.0
    major, units = portfolio_model.get_price_unit(currency)
    return major, 1 / units


@filter_shown_columns
@track_sources
class ETF:
    """
    The ETF module analyzes exchange traded funds (and other funds): what they hold, what they
    cost, how they track their index, how concentrated and how much alike they are, what their holdings are
    valued at and how liquid they are.
    """

    def __init__(
        self,
        tickers: str | list[str],
        historical_function: Callable[[], pd.DataFrame],
        fund_data_function: Callable[..., pd.DataFrame | None],
        ratios_function: Callable[[list[str]], pd.DataFrame],
        start_date: str | None = None,
        end_date: str | None = None,
        rounding: int | None = 4,
        currency_function: Callable[[], pd.Series] | None = None,
        prices_function: Callable[[list[str], str, str], pd.DataFrame] | None = None,
        sector_function: Callable[[list[str]], pd.Series] | None = None,
        holding_currency_function: Callable[[list[str]], pd.Series] | None = None,
        benchmark_ticker: str | None = None,
        currency: str | None = None,
    ):
        """
        Initializes the ETF Controller Class, which the Toolkit creates as `toolkit.etf`.

        Args:
            tickers (str | list[str]): The tickers of the funds.
            historical_function (Callable[[], pd.DataFrame]): Retrieves the daily historical
                data of the tickers and the Benchmark, when an analysis first needs it.
            fund_data_function (Callable[..., pd.DataFrame | None]): Retrieves a fund dataset
                of the tickers (holdings, information, country_weightings or
                sector_weightings), with overwrite= to retrieve it again.
            ratios_function (Callable[[list[str]], pd.DataFrame]): Retrieves the trailing twelve
                month ratios of a list of tickers, the holdings.
            start_date (str | None, optional): The start date. Defaults to None.
            end_date (str | None, optional): The end date. Defaults to None.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to 4.
            currency_function (Callable[[], pd.Series] | None, optional): Retrieves the
                currency every ticker is listed in, to compare the close with a NAV of the same
                currency. Defaults to None, which leaves the listing currency unknown.
            prices_function (Callable[[list[str], str, str], pd.DataFrame] | None, optional):
                Retrieves the daily closing prices of other tickers (the holdings, and currency
                pairs such as USDGBP=X for the exchange rates) between two dates, for the
                contribution of the holdings and the dollar volume of funds listed in another
                currency. Defaults to None.
            sector_function (Callable[[list[str]], pd.Series] | None, optional): Retrieves
                the sector of other tickers (the holdings), for the contribution per sector.
                Defaults to None.
            holding_currency_function (Callable[[list[str]], pd.Series] | None, optional):
                Retrieves the currency other tickers (the holdings) are listed in, to convert
                their prices into the fund's currency for the contribution of the holdings.
                Defaults to None, which takes their prices as they are.
            benchmark_ticker (str | None, optional): The ticker of the Benchmark, whose listing
                currency (through holding_currency_function) tells whether its prices are
                converted into a fund's currency to measure the tracking. Defaults to None,
                which compares the prices as they are.
            currency (str | None, optional): The currency the prices of historical_function
                are converted to, in which the profile also gives the NAV and the assets.
                Defaults to None, which keeps every fund in its listing currency.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(["SPY", "VOO", "IVV"], api_key="FINANCIAL_MODELING_PREP_KEY")

        toolkit.etf.get_profile()
        ```
        """
        self._tickers = [tickers] if isinstance(tickers, str) else list(tickers)
        self._historical_function = historical_function
        self._daily_historical: pd.DataFrame | None = None
        self._fund_data_function = fund_data_function
        self._ratios_function = ratios_function
        self._start_date = start_date
        self._end_date = end_date
        self._rounding = rounding
        self._currency_function = currency_function
        self._prices_function = prices_function
        self._sector_function = sector_function
        self._holding_currency_function = holding_currency_function
        self._benchmark_ticker = benchmark_ticker
        self._currency = currency
        # The funds without weightings (per "country" or "sector") after a call in which a
        # request failed, so a later call served from memory does not read them as funds
        # that have no weightings.
        self._unanswered_funds: dict[str, set[str]] = {}

    def _listing_currencies(self) -> pd.Series:
        """The currency every ticker is listed in, empty when it cannot be retrieved."""
        if self._currency_function is None:
            return pd.Series(dtype=object)
        try:
            currencies = self._currency_function()
        # The listing currency only guards the premium, so failing to retrieve it must not
        # fail the profile.
        except Exception as error:  # noqa: BLE001
            logger.warning("The listing currencies could not be retrieved: %s", error)
            return pd.Series(dtype=object)
        return (
            currencies if isinstance(currencies, pd.Series) else pd.Series(dtype=object)
        )

    def _price_currencies(self) -> pd.Series:
        """
        The currency the prices of every ticker are in: the currency of the Toolkit when it
        converts them, else the listing currency.
        """
        if self._currency:
            return pd.Series(self._currency, index=self._tickers, dtype=object)
        return self._listing_currencies()

    def _holding_currencies(self, symbols: list[str]) -> pd.Series:
        """The currency every holding is listed in, empty when it cannot be retrieved."""
        if self._holding_currency_function is None or not symbols:
            return pd.Series(dtype=object)
        try:
            currencies = self._holding_currency_function(symbols)
        # Without the currencies the prices are taken as they are, as for an unknown one.
        except Exception as error:  # noqa: BLE001
            logger.warning(
                "The currencies of the holdings could not be retrieved: %s", error
            )
            return pd.Series(dtype=object)
        return (
            currencies if isinstance(currencies, pd.Series) else pd.Series(dtype=object)
        )

    def _conversion_factors(
        self, currencies: pd.Series, target: object, dates: pd.DatetimeIndex
    ) -> pd.DataFrame:
        """
        The factor that converts the prices of every ticker (the index of currencies) into
        the target currency on each date: the minor unit's factor (a price in pence is a
        hundredth of a pound) divided by the exchange rate of that date, or the last one
        before it on a day without a rate. The rate is the one the Toolkit converts its prices
        with, the target currency per the listing currency (EURUSD=X, the dollars per euro,
        for a price in dollars converted to euros): a provider's pair the other way round
        (USDEUR=X) is a series of its own whose daily closes can differ, so a fund converted
        here and its own prices converted by the Toolkit would return differently. It is 1 for a ticker whose currency (or a target) is unknown,
        and NaN, with a logged warning, without an exchange rate.
        """
        factors = pd.DataFrame(1.0, index=dates, columns=currencies.index)
        target_major, target_factor = _major_currency(target)
        if target_major is None:
            return factors

        pairs = {}
        for ticker, currency in currencies.items():
            major, factor = _major_currency(currency)
            if major is None:
                continue
            factors[ticker] = factor / target_factor
            if major != target_major:
                pairs[ticker] = portfolio_model.get_exchange_rate_ticker(
                    target_major, major
                )
        if not pairs:
            return factors

        tickers = sorted(set(pairs.values()))
        rates = pd.DataFrame(float("nan"), index=dates, columns=tickers)
        if self._prices_function is not None and len(dates):
            try:
                # A week before the first date covers a weekend or holiday without a rate.
                fetched = self._prices_function(
                    tickers,
                    (dates.min() - pd.Timedelta(days=10)).strftime("%Y-%m-%d"),
                    dates.max().strftime("%Y-%m-%d"),
                )
            except Exception as error:  # noqa: BLE001
                logger.warning("The exchange rates could not be retrieved: %s", error)
                fetched = pd.DataFrame()
            if isinstance(fetched, pd.DataFrame) and not fetched.empty:
                if isinstance(fetched.index, pd.PeriodIndex):
                    fetched.index = fetched.index.to_timestamp()
                fetched = fetched.reindex(columns=tickers).apply(
                    pd.to_numeric, errors="coerce"
                )
                fetched = fetched.where(fetched > 0)
                rates = (
                    fetched.reindex(fetched.index.union(dates))
                    .sort_index()
                    .ffill()
                    .reindex(dates)
                )
        for ticker, pair in pairs.items():
            factors[ticker] = factors[ticker] / rates[pair]

        if missing := sorted(pair for pair in tickers if rates[pair].isna().all()):
            logger.warning(
                "No %s exchange rate is available to convert into %s, so the values of %s "
                "that need it are not given.",
                ", ".join(missing),
                target_major,
                ", ".join(
                    str(ticker) for ticker, pair in pairs.items() if pair in missing
                ),
            )
        return factors

    def _benchmark_in_currency(
        self, benchmark: pd.Series, currency: object, benchmark_currency: object
    ) -> pd.Series:
        """
        The prices of the Benchmark in a fund's listing currency, converted at the exchange
        rate of each date, so that the tracking of a fund listed in another currency than its
        index does not count the move of the exchange rate as tracking error. The prices are
        kept as they are when either currency is unknown or they are the same, and, with a
        logged warning, when there is no exchange rate.
        """
        major, _ = _major_currency(currency)
        benchmark_major, _ = _major_currency(benchmark_currency)
        if major is None or benchmark_major is None or major == benchmark_major:
            return benchmark

        dates = (
            benchmark.index.to_timestamp()
            if isinstance(benchmark.index, pd.PeriodIndex)
            else pd.DatetimeIndex(benchmark.index)
        )
        factors = self._conversion_factors(
            pd.Series({BENCHMARK_TICKER: benchmark_currency}), currency, dates
        )[BENCHMARK_TICKER].to_numpy()
        converted = benchmark * factors
        if converted.notna().any():
            return converted

        logger.warning(
            "Without a %s exchange rate the Benchmark is compared in %s, so the tracking "
            "measures of the funds listed in %s include the move of the exchange rate.",
            f"{benchmark_major}/{major}",
            benchmark_major,
            major,
        )
        return benchmark

    def _dollar_volume(self, close: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
        """
        The daily traded value of every fund in US dollars: the close times the volume, in
        the major unit of the listing currency (pounds, not pence) and converted at the
        exchange rate of the same date. A fund whose listing currency is unknown keeps its
        close as it is.
        """
        currencies = self._price_currencies().reindex(close.columns)
        dates = (
            close.index.to_timestamp()
            if isinstance(close.index, pd.PeriodIndex)
            else pd.DatetimeIndex(close.index)
        )
        factors = self._conversion_factors(currencies, "USD", dates)
        factors.index = close.index
        return close * volume * factors

    def _assets_in_dollars(
        self, assets: float, nav_currency: object, listing_currency: object
    ) -> float:
        """
        The assets under management, published in the NAV's currency, in US dollars. Without
        a NAV currency the assets are taken to be in the major unit of the listing currency
        (pounds for a fund quoted in pence), the currency a fund's NAV is nearly always
        published in, rather than in US dollars.
        """
        if pd.isna(assets):
            return float("nan")
        if _major_currency(nav_currency)[0] is None:
            nav_currency = _major_currency(listing_currency)[0]
        today = pd.DatetimeIndex([pd.Timestamp.today().normalize()])
        factor = self._conversion_factors(
            pd.Series({"Assets": nav_currency}), "USD", today
        ).iloc[-1, 0]
        return float(assets * factor)

    def _funds(self) -> list[str]:
        """The tickers other than the Benchmark and a Portfolio."""
        return [
            ticker
            for ticker in self._tickers
            if ticker not in (BENCHMARK_TICKER, "Portfolio")
        ]

    def _historical(self) -> pd.DataFrame:
        """The daily historical data of the tickers and the Benchmark."""
        if self._daily_historical is None:
            self._daily_historical = self._historical_function()
        return self._daily_historical

    @staticmethod
    def _labelled_holdings(
        holdings: pd.DataFrame, merge_share_classes: bool = False
    ) -> pd.DataFrame:
        """
        The holdings of every fund indexed by fund and label, a holding without a symbol (a
        bond, cash, a future) named by its ISIN or name, so a bond fund's holdings do not all
        share an empty label; with `merge_share_classes`, one row per issuer. The Security
        column is False for the cash, derivative and stub lines (see `etf_model.is_security`).
        """
        if holdings.empty:
            return holdings
        if not isinstance(holdings.index, pd.MultiIndex):
            holdings = holdings.set_axis(label_holdings(holdings))
            if merge_share_classes:
                holdings = etf_model.merge_share_classes(holdings)
            return holdings.assign(Security=etf_model.is_security(holdings))

        funds = {}
        without_cusip = []
        for fund in holdings.index.get_level_values(0).unique():
            fund_holdings = holdings.loc[fund]
            fund_holdings = fund_holdings.set_axis(label_holdings(fund_holdings))
            if merge_share_classes:
                # Without any CUSIP the issuers are unknown, so nothing is merged.
                if (
                    "CUSIP" not in fund_holdings
                    or fund_holdings["CUSIP"]
                    .fillna("")
                    .astype(str)
                    .str.strip()
                    .eq("")
                    .all()
                ):
                    without_cusip.append(str(fund))
                else:
                    fund_holdings = etf_model.merge_share_classes(fund_holdings)
            funds[fund] = fund_holdings
        if without_cusip:
            logger.warning(
                "No CUSIP data is available for the holdings of %s, so their share classes "
                "are not merged.",
                ", ".join(without_cusip),
            )
        holdings = pd.concat(funds, names=holdings.index.names)
        return holdings.assign(Security=etf_model.is_security(holdings))

    def _weights(
        self, merge_share_classes: bool = False, securities_only: bool = False
    ) -> dict[str, pd.Series]:
        """
        The weight of every holding per fund, from the holdings; with `securities_only`, without
        the cash, derivative and stub lines.
        """
        holdings = self._fund_data_function("holdings")
        if holdings is None or holdings.empty:
            raise ValueError(
                "No holdings are available for these tickers; only ETFs and funds have them."
            )
        holdings = self._labelled_holdings(holdings, merge_share_classes)
        if securities_only:
            holdings = holdings[holdings["Security"]]
        # The funds' holdings are matched on an identifier both give (the ISIN, else the CUSIP),
        # so a bond one fund lists by name and another by ISIN, or a share listed under two
        # tickers, counts as one holding in the overlap and the active share.
        if isinstance(holdings.index, pd.MultiIndex):
            holdings = holdings.set_axis(
                pd.MultiIndex.from_arrays(
                    [holdings.index.get_level_values(0), match_holdings(holdings)]
                )
            )
        weights = {}
        for fund in holdings.index.get_level_values(0).unique():
            if fund not in self._funds():
                continue
            fund_weights = pd.to_numeric(holdings.loc[fund, "Weight"], errors="coerce")
            fund_weights = fund_weights.groupby(level=0).sum().dropna()
            # Short positions and derivatives with a negative weight do not add to exposure.
            fund_weights = fund_weights[fund_weights > 0]
            # Without its short positions and cash borrowings a fund's weights can add up to
            # a little more than one; scaled back to one, a fund overlaps itself fully, not
            # more. Weights below one (an incomplete list) are kept as they are.
            total = fund_weights.sum()
            weights[fund] = fund_weights / total if total > 1 else fund_weights
        # A fund missing from the holdings has no weights, so its results are NaN.
        return {
            fund: weights.get(fund, pd.Series(dtype=float)) for fund in self._funds()
        }

    def _sorted_weightings(self, name: str, overwrite: bool) -> pd.DataFrame | None:
        """
        The country or sector weightings with the largest weights of the first fund first,
        naming the funds without any, as an empty answer for a fund otherwise says nothing
        about why. A fund whose request failed is not named here: the collector reported it.
        """
        with count_request_failures() as failed_requests:
            weightings = self._fund_data_function(
                f"{name}_weightings", overwrite=overwrite
            )
        if weightings is None:
            return weightings
        without = [fund for fund in self._funds() if fund not in weightings.columns]
        if failed_requests():
            self._unanswered_funds[name] = set(without)
        else:
            if overwrite:
                self._unanswered_funds.pop(name, None)
            unanswered = self._unanswered_funds.get(name, set())
            if no_weightings := [fund for fund in without if fund not in unanswered]:
                logger.warning(
                    "There are no %s weightings for %s; only ETFs and funds that hold "
                    "stocks have them.",
                    name,
                    ", ".join(no_weightings),
                )
        if weightings.empty:
            return weightings
        # A fund lists only the sectors or countries it holds, so one another fund holds has
        # no weight in it rather than an unknown one.
        return weightings.fillna(0).sort_values(
            by=weightings.columns[0], ascending=False, kind="stable"
        )

    def get_holdings(
        self,
        overwrite: bool = False,
        show_columns: str | list[str] | None = None,
        limit: int | None = None,
        merge_share_classes: bool = False,
        rounding: int | None = None,
    ) -> pd.DataFrame | None:
        """
        Get the holdings of every fund: each asset it holds with the number of shares, the market value and the weight
        in the fund (as a decimal).

        A fund's holdings are the assets it owns, each with the number of shares, the market value and its weight in
        the fund (as a decimal). They show what the fund is actually exposed to and how concentrated it is;
        the concentration and the overlap summarize the weights.

        Financial Modeling Prep publishes the latest holdings of ETFs and other funds, whatever the Toolkit's dates.
        The date it updated them is not the date of the positions: those can be weeks older, and differ between funds
        updated on the same day. Tickers that are not an ETF or fund have no holdings and return no data; they stay
        among the Toolkit's tickers.

        Every line of a fund is kept, also the lines that are not a security: cash, collateral, pending dividends,
        margin, futures with an expiry, the contra lines that offset a future or stand in for a contingent value
        right, and cash sweep funds (such as "US DOLLAR", "CASH & EQUIVALENTS", "CME E-Mini NASDAQ 100 Index Future
        12/18/2026" or "MKTLIQ 12/31/2049"). They are recognized by their name and CUSIP with narrow rules, so "Dollar
        General Corp", "Future plc" and "Cash America International" stay securities; the concentration measures the
        securities only.

        Every fund lists its holdings largest first, with the cumulative weight: the running sum of the weights from
        the fund's largest holding down to each one. The weight of the smallest holdings follows from it: the n
        smallest weigh the fund's total weight (the cumulative weight of its smallest holding, about 1) minus the
        cumulative weight of the holding just above them. That says, for example, how many of the smallest holdings
        weigh as much as the largest one.

        The formula is as follows, with the N lines of a fund ranked from the largest (1) to the smallest (N) and
        $$Smallest Weight_n$$ the weight of the n smallest:

        - Cumulative Weight_i = sum(j=1..i, Weight_j)
        - Smallest Weight_n = Total Weight - Cumulative Weight_{N-n}

        Reading down the cumulative weight shows how the weight is spread across the holdings. The smallest-weight line
        is a running sum from the bottom of the list, so compare it with the largest holding's weight rather than with
        any single small holding. Treat the weights as the positions at the date Financial Modeling Prep published them,
        which can be weeks behind the fund.

        Also known as: fund holdings, ETF constituents, fund portfolio.

        Data source:
        - FinancialModelingPrep, ETF & Fund Holdings (etf/holdings):
          https://site.financialmodelingprep.com/developer/docs/stable/holdings
        - Yahoo Finance, through yfinance, for the funds without a key or plan: the ten largest holdings, by name
          and weight.

        Args:
            overwrite (bool, optional): Whether to retrieve the holdings again. Defaults to False.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.
            limit (int | None, optional): The number of largest holdings (by weight) to keep per
                fund, e.g. 10 for the top 10, or of the smallest for a negative number, e.g.
                -10. Defaults to None, which keeps every holding. The holdings carry no sector or
                country; the sector weightings and the country weightings break the fund down by
                those.
            merge_share_classes (bool, optional): Whether to merge the share classes of one issuer
                (e.g. GOOGL and GOOG) into one holding, by the issuer code of their CUSIP (its first
                six characters): the Weight, Shares and Market Value are summed under the label,
                Name, ISIN and CUSIP of the issuer's first holding in the fund. Holdings without a
                CUSIP stay as they are, and a fund without any CUSIP is not merged (with a logged
                warning). The limit then applies to the merged holdings. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the shares, weights
                and market values to. Defaults to None, which uses the rounding of the Toolkit.
                The smallest holdings of a broad fund weigh less than 0.0001, so they need a
                higher rounding (e.g. 8) to keep a weight above zero.

        Returns:
            pd.DataFrame | None: The holdings per fund, indexed by asset (only by asset for a
            single fund), with the Name, ISIN, CUSIP, Shares, Weight, Cumulative Weight, Market
            Value and Updated At where the source has them, and Security.

        Notes:
            - "Updated At" is the date Financial Modeling Prep updated the holdings, not the date of the positions. A
              holding without a symbol (a bond, cash, a future) is labelled by its ISIN or, without one, its name.
            - Security is False for the lines that are not a security.
            - With `merge_share_classes`, a merged issuer moves to the place of its combined weight. Cumulative Weight
              runs over all of the fund's lines and before the limit, so it stays the same for a negative limit (the
              smallest holdings).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["QQQ", "VTI"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.etf.get_holdings(show_columns=["Name", "Weight", "Cumulative Weight", "Security"]).loc["QQQ"].head()
        ```

        Which returns:

        | Asset   | Name           |   Weight |   Cumulative Weight | Security   |
        |:--------|:---------------|---------:|--------------------:|:-----------|
        | AAPL    | Apple Inc      |   0.0918 |              0.0918 | True       |
        | MSFT    | Microsoft Corp |   0.0644 |              0.1562 | True       |
        | NVDA    | NVIDIA Corp    |   0.0637 |              0.2199 | True       |
        | AMZN    | Amazon.com Inc |   0.0467 |              0.2666 | True       |
        | TSLA    | Tesla Inc      |   0.0353 |              0.3019 | True       |
        """
        if limit is not None and (
            isinstance(limit, bool)
            or not isinstance(limit, numbers.Integral)
            or limit == 0
        ):
            raise InvalidArgumentError(
                f"limit is a number of holdings, not {limit!r}. Please pass a positive whole "
                "number for the largest holdings, a negative one for the smallest, or None."
            )

        holdings = self._fund_data_function("largest_holdings", overwrite=overwrite)
        if holdings is None:
            return None

        holdings = self._labelled_holdings(holdings, merge_share_classes)

        if not holdings.empty and "Weight" in holdings:
            # Every fund's holdings largest first (merged share classes move up), then the
            # running sum from the largest down, before the limit, so the smallest holdings
            # show how much of the fund lies above them.
            weight = pd.to_numeric(holdings["Weight"], errors="coerce")
            funds = (
                holdings.index.get_level_values(0)
                if isinstance(holdings.index, pd.MultiIndex)
                else pd.Index(np.zeros(len(holdings)))
            )
            fund_order = pd.Series(funds).map(
                {fund: position for position, fund in enumerate(funds.unique())}
            )
            order = np.lexsort(
                (-weight.fillna(-np.inf).to_numpy(), fund_order.to_numpy())
            )
            holdings = holdings.iloc[order]
            holdings.insert(
                holdings.columns.get_loc("Weight") + 1,
                "Cumulative Weight",
                pd.to_numeric(holdings["Weight"], errors="coerce")
                .fillna(0)
                .groupby(fund_order.to_numpy()[order])
                .cumsum()
                .to_numpy(),
            )

        if limit is not None and not holdings.empty and "Weight" in holdings:
            # The largest holdings of each fund (or, for a negative limit, the smallest), as
            # a full fund can hold thousands. The funds are put back in their own order with
            # a stable sort, as labels can repeat within a fund (two cash lines).
            fund_order = {
                fund: position
                for position, fund in enumerate(
                    holdings.index.get_level_values(0).unique()
                )
            }
            holdings = (
                holdings.assign(
                    _weight=pd.to_numeric(holdings["Weight"], errors="coerce"),
                    _fund=holdings.index.get_level_values(0).map(fund_order).to_numpy(),
                )
                .sort_values("_weight", ascending=limit < 0, kind="stable")
                .groupby(level=0, sort=False)
                .head(abs(limit))
                .sort_values("_fund", kind="stable")
                .drop(columns=["_weight", "_fund"])
            )

        holdings = apply_rounding(
            holdings, rounding if rounding is not None else self._rounding
        )

        if len(self._tickers) == 1 and not holdings.empty:
            return holdings.loc[self._tickers[0]]

        return holdings

    def get_holders(
        self,
        overwrite: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame | None:
        """
        Get the ETFs and funds that hold each ticker: the shares and market value each holds and how much of it the
        ticker makes up, the most shares first.

        The holders of a ticker are the ETFs and funds that own it, the reverse of a fund's holdings:
        each with the shares and market value it holds and how much of the fund the ticker makes up, the most shares
        first. They show how much of a company is held through index and other exchange traded funds, and so how much
        of its trading follows their flows rather than news about the company itself: stocks held more by ETFs are
        more volatile (Ben-David, Franzoni and Moussawi, 2018, "Do ETFs Increase Volatility?").

        The holders are those of the latest holdings Financial Modeling Prep publishes, whatever the Toolkit's dates.
        The tickers are the holdings here (companies, or funds held by other funds), not the funds: a ticker that no
        ETF or fund holds returns no data and stays among the Toolkit's tickers.

        The weight of the ticker in each holder is how much of that fund it makes up, so a large weight means the fund
        is concentrated in the company, while the shares and market value show how much buying and selling the holder
        can move. Exposure through an index fund reflects that fund's rules rather than a view on the company. Read the
        list as the latest publication, which can be weeks old.

        Also known as: ETF holders, ETF ownership.

        For more information, see the following paper:

        - Ben-David, I., Franzoni, F. and Moussawi, R. (2018). "Do ETFs Increase Volatility?" The Journal
          of Finance, 73(6), 2471-2535.

        Data source:
        - FinancialModelingPrep, ETF Asset Exposure (etf/asset-exposure):
          https://site.financialmodelingprep.com/developer/docs/stable/etf-asset-exposure

        Args:
            overwrite (bool, optional): Whether to retrieve the holders again. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the shares, weights and market values
                to. Defaults to None, which uses the rounding of the Toolkit.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame | None: The holders per ticker, indexed by fund with the most Shares first (only by fund for
            a single ticker), with the Shares the fund holds, the Weight of the ticker in the fund (a decimal) and
            the Market Value of the position in the fund's own currency. None without an API key.

        Notes:
        - The rows are reported as the source gives them and are not checked: some carry implausible figures,
          such as more shares than the ETF has in issue, or a weight above 1 next to zero shares.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2026-01-01",
            end_date="2026-11-30",
        )

        toolkit.etf.get_holders().head()
        ```

        Which returns:

        | Fund      |      Shares |   Weight |   Market Value |
        |:----------|------------:|---------:|---------------:|
        | 189400.KS | 5.05495e+13 |   0.0503 |    3.71057e+08 |
        | VOO       | 3.87821e+08 |   0.0769 |    1.33655e+11 |
        | VFINX     | 3.87821e+08 |   0.0769 |    1.33655e+11 |
        | VFIAX     | 3.87821e+08 |   0.0769 |    1.33655e+11 |
        | VFFSX     | 3.87821e+08 |   0.0769 |    1.33655e+11 |
        """
        holders = self._fund_data_function("holders", overwrite=overwrite)
        if holders is None:
            return None

        holders = apply_rounding(
            holders, rounding if rounding is not None else self._rounding
        )

        if len(self._tickers) == 1 and not holders.empty:
            return holders.loc[self._tickers[0]]

        return holders

    def get_information(
        self, overwrite: bool = False, show_columns: str | list[str] | None = None
    ) -> pd.DataFrame | None:
        """
        Get everything Financial Modeling Prep publishes about every fund.

        Fund information is the set of key facts Financial Modeling Prep publishes about an ETF or fund: its name,
        identifiers, issuer, asset class, domicile, inception date, expense ratio (as a decimal), assets under
        management, net asset value, number of holdings, description and website. It answers what a fund is and what it
        costs before looking at what it holds or how it performed, the first screen when choosing between funds that
        track the same market.

        The expense ratio in particular determines how much of the return is lost to costs every year: it is taken from
        the fund's assets bit by bit, so it shows in a lower net asset value rather than as a bill, and a fund with an
        expense ratio of 0.002 returns about 0.2% a year less than its holdings. The assets under management and the
        inception date show how established a fund is, the domicile its tax treatment (withholding taxes on dividends
        depend on where the fund is domiciled) and the number of holdings how diversified it is. The fund profile adds
        the latest price, the premium or discount to the net asset value and the dollar volume to the key figures.

        Compare funds that track the same index on their expense ratio first, then on how closely they track it (the
        tracking of the same module): the expense ratio is only part of the cost of holding a fund, as trading costs
        inside the fund, the bid-ask spread paid to buy and sell it, and income from securities lending are not in it,
        so the tracking difference can be larger or smaller than the expense ratio. Small and young funds carry the risk
        of being closed, which a low assets under management figure flags.

        The figures are as of the data provider's last update, not of the price date, so the assets under
        management and the net asset value can lag. The asset class and the description come from the fund's own
        documents and are not checked against its holdings; the holdings, the sector and country weightings and the
        concentration show what the fund actually owns. Tickers that are not an ETF or fund return no data and stay
        among the Toolkit's tickers. Ben-David, Franzoni and Moussawi (2017) describe how ETFs are structured and
        priced, which explains why an ETF's price can differ from its net asset value.

        For more information, see the following paper:

        - Ben-David, I., Franzoni, F. and Moussawi, R. (2017). "Exchange-Traded Funds." Annual Review of Financial
          Economics, 9, 169-189.
          https://doi.org/10.1146/annurev-financial-110716-032538

        Also known as: fund information, ETF information.

        Data source:
        - FinancialModelingPrep, ETF & Mutual Fund Information (etf/info):
          https://site.financialmodelingprep.com/developer/docs/stable/information
        - Yahoo Finance, through yfinance, for the funds without a key or plan, which gives the Category of the fund
          rather than its ISIN, CUSIP, asset class, domicile, website and number of holdings. The NAV and the assets
          are left empty for a fund that is not listed in US dollars, as their currency is not given.

        Args:
            overwrite (bool, optional): Whether to retrieve the information again. Defaults to
                False.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame | None: The information (rows) per fund (columns).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["QQQ", "VTI"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.etf.get_information().drop(["Description", "Website"])
        ```

        Which returns:

        |                         | QQQ                         | VTI                                         |
        |:------------------------|:----------------------------|:--------------------------------------------|
        | Name                    | Invesco QQQ Trust, Series 1 | Vanguard Morningstar Total Stock Market ETF |
        | ISIN                    | US46090E1038                | US9229087690                                |
        | CUSIP                   | 46090E103                   | 922908769                                   |
        | Asset Class             | Equity                      | Large Cap Equity                            |
        | Domicile                | US                          | US                                          |
        | ETF Company             | Invesco                     | Vanguard                                    |
        | Inception Date          | 1999-03-10                  | 2001-05-24                                  |
        | Expense Ratio           | 0.0018                      | 0.0003                                      |
        | Assets Under Management | 508484484641                | 2300000000000                               |
        | Average Volume          | 39278732                    | 3259438                                     |
        | NAV                     | 759.5                       | 381.13                                      |
        | NAV Currency            | USD                         | USD                                         |
        | Holdings Count          | 102                         | 3598                                        |
        | Actively Trading        | True                        | True                                        |
        | Updated At              | 2026-10-08T01:48:10.006Z    | 2026-10-08T02:22:30.046Z                    |
        """
        return self._fund_data_function("information", overwrite=overwrite)

    def get_country_weightings(
        self, overwrite: bool = False, show_columns: str | list[str] | None = None
    ) -> pd.DataFrame | None:
        """
        Get how every fund is allocated across countries, as decimals, the largest weights of the first fund first.

        A fund's country weightings show how its assets are spread across countries, as decimals, and with that the
        currency, political and economic risk the fund carries. They answer whether a fund that is sold as global or
        regional is in fact concentrated in one country, which its name often does not reveal.

        The weightings are those Financial Modeling Prep publishes for ETFs and funds, a weight per country as a decimal
        of the fund. Every country another fund holds is listed for each fund, with a weight of 0 where the fund holds
        none, and the rows are sorted by the weights of the first fund, the largest first. Tickers that are not an ETF
        or fund return no data and stay among the Toolkit's tickers.

        Read the weightings next to the fund's benchmark and the other funds of the same category: a large weight in one
        country is a bet on that country's market and currency, and two funds with the same holdings count can differ a
        lot in where their money is. The look-through exposure of the portfolio module adds the weightings of every fund
        in a portfolio to its direct holdings, and the sector weightings, the holdings and the concentration show the
        other dimensions of the same portfolio.

        A company is assigned to one country, usually where it is incorporated or listed, not where it earns its
        revenue, so a multinational listed in the Netherlands counts as Dutch even if most of its sales are in the
        United States and Asia, and the currency and economic exposure differ from the country weights. Holdings
        disclosures run behind the actual portfolio, the more so for funds that disclose less often than ETFs, so the
        weightings show the fund as of its last disclosure, and drift as prices move. Cash, derivatives and other
        positions without a country may be left out, so the weights need not add up to one. Ben-David, Franzoni and
        Moussawi (2017) describe how ETFs publish and trade their holdings through the creation and redemption of
        shares, which is why their holdings, and so their weightings, are known in more detail than those of other
        funds.

        For more information, see the following paper:

        - Ben-David, I., Franzoni, F. and Moussawi, R. (2017). "Exchange-Traded Funds." Annual Review of Financial
          Economics, 9, 169-189.
          https://doi.org/10.1146/annurev-financial-110716-032538

        Also known as: country allocation, geographic exposure, country exposure.

        Data source:
        - FinancialModelingPrep, ETF & Fund Country Allocation (etf/country-weightings):
          https://site.financialmodelingprep.com/developer/docs/stable/country-weighting

        Args:
            overwrite (bool, optional): Whether to retrieve the weightings again. Defaults to
                False.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame | None: The weight per country (rows) and fund (columns). None without
            an API key.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["QQQ", "VTI"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.etf.get_country_weightings().head()
        ```

        Which returns:

        | Country        |    QQQ |    VTI |
        |:---------------|-------:|-------:|
        | United States  | 0.9445 | 0.9733 |
        | United Kingdom | 0.0164 | 0.0048 |
        | Netherlands    | 0.0135 | 0.0003 |
        | Canada         | 0.0096 | 0.0007 |
        | Singapore      | 0.0074 | 0.0025 |
        """
        return self._sorted_weightings("country", overwrite)

    def get_sector_weightings(
        self, overwrite: bool = False, show_columns: str | list[str] | None = None
    ) -> pd.DataFrame | None:
        """
        Get how every fund is allocated across sectors, as decimals, the largest weights of the first fund first.

        A fund's sector weightings show how its assets are spread across sectors, as decimals, as Financial Modeling
        Prep publishes them. They show whether a fund that looks broad is in fact concentrated in a few sectors, and so
        how its returns will react to the business cycle, interest rates or a sector shock: a market-weighted fund
        carries the sector weights of the market, which can be heavily tilted towards whichever sector has grown
        largest.

        Every sector another fund holds is listed for each fund, with a weight of 0 where the fund holds none, and the
        rows are sorted by the weights of the first fund, the largest first. Tickers that are not an ETF or fund return
        no data and stay among the Toolkit's tickers.

        Compare the weightings with the fund's benchmark and with other funds of the same category: an overweight in a
        sector is a bet on it, and two dividend or value funds can hold very different sector mixes. A fund with half
        its assets in one sector behaves more like a sector fund than its name suggests, which shows in its volatility
        and in its correlation with that sector. The look-through exposure of the portfolio module adds the sector
        weightings of the funds in a portfolio to its direct holdings, and the country weightings, the holdings, the
        concentration and the overlap between funds complete the picture.

        The sector names follow Financial Modeling Prep's classification, which can differ from the Global Industry
        Classification Standard of MSCI and S&P Dow Jones Indices that many fund providers report, so the weights
        need not match a factsheet sector for sector; a company such as an online retailer or a payments firm can sit in
        different sectors under different schemes. Each company counts fully towards one sector, however diversified its
        businesses. Holdings disclosures run behind the actual portfolio, so the weightings show the fund as of its last
        disclosure. Cash, bonds and derivatives held by the fund have no sector and may be left out, so the weights need
        not add up to one.

        For more information, see the following sources:

        - MSCI, Global Industry Classification Standard: https://www.msci.com/our-solutions/indexes/gics
        - Ben-David, I., Franzoni, F. and Moussawi, R. (2017). "Exchange-Traded Funds." Annual Review of Financial
          Economics, 9, 169-189.
          https://doi.org/10.1146/annurev-financial-110716-032538

        Also known as: sector allocation, sector exposure, sector breakdown.

        Data source:
        - FinancialModelingPrep, ETF Sector Weighting (etf/sector-weightings):
          https://site.financialmodelingprep.com/developer/docs/stable/sector-weighting
        - Yahoo Finance, through yfinance, for the funds without a key or plan. Its weights are those within the
          stocks of the fund, so they are multiplied by the share of the fund in stocks.

        Args:
            overwrite (bool, optional): Whether to retrieve the weightings again. Defaults to
                False.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame | None: The weight per sector (rows) and fund (columns).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["QQQ", "VTI"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.etf.get_sector_weightings()
        ```

        Which returns:

        | Sector                 |      QQQ |      VTI |
        |:-----------------------|---------:|---------:|
        | Technology             | 0.603104 | 0.365041 |
        | Communication Services | 0.117791 | 0.086689 |
        | Consumer Cyclical      | 0.098732 | 0.089865 |
        | Consumer Defensive     | 0.057355 | 0.042514 |
        | Industrials            | 0.055378 | 0.088185 |
        | Healthcare             | 0.036579 | 0.099808 |
        | Utilities              | 0.010639 | 0.019731 |
        | Basic Materials        | 0.009198 | 0.022242 |
        | Cash & Others          | 0.004737 | 0.001929 |
        | Energy                 | 0.004538 | 0.037377 |
        | Financial Services     | 0.001949 | 0.123878 |
        | Real Estate            | 0        | 0.022741 |
        """
        return self._sorted_weightings("sector", overwrite)

    @handle_errors
    def get_profile(
        self,
        stale_nav: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get the profile of every fund: who issues it, what it holds, what it costs and how large it is.

        A fund's profile brings together who issues it, what it holds, what it costs and how large it is: its name,
        issuer, asset class, domicile, inception date, expense ratio, assets under management, net asset value (NAV),
        latest price and the premium or discount of that price to the NAV, the number of holdings and the average
        daily volume and dollar volume (in US dollars).

        Where the fund information describes the fund itself (its identifiers, description and website), the profile
        adds how it trades: the latest price, the premium or discount and the volume. The expense ratio is what holding
        the fund costs every year. A premium means buying the fund costs more than its holdings are worth, and a
        discount that it costs less.

        The NAV is the latest one published, struck at a New York close, so the premium compares the close on that
        date with the NAV (SEC Rule 6c-11), not the latest price. A NAV days older than the close mostly shows how the
        market moved since, not what the fund trades at.

        A premium above zero means the price is above the NAV, so buying the fund costs more than its holdings are worth
        at that close, and a discount below zero means the reverse. Read the premium beside the volume, since a wide
        premium is harder to trade in a thinly traded fund, and the expense ratio is the yearly cost of holding the fund
        whatever the premium.

        Also known as: ETF profile.

        Data source:
        - FinancialModelingPrep, ETF & Mutual Fund Information (etf/info):
          https://site.financialmodelingprep.com/developer/docs/stable/information
        - FinancialModelingPrep, Stock Price and Volume Data (historical-price-eod/full):
          https://site.financialmodelingprep.com/developer/docs/stable/historical-price-eod-full
        - FinancialModelingPrep, Dividend Adjusted Price Chart (historical-price-eod/dividend-adjusted):
          https://site.financialmodelingprep.com/developer/docs/stable/historical-price-eod-dividend-adjusted
        - FinancialModelingPrep, Dividends Company (dividends):
          https://site.financialmodelingprep.com/developer/docs/stable/dividends-company
        - Yahoo Finance, historical prices (Ticker.history):
          https://ranaroussi.github.io/yfinance/reference/api/yfinance.Ticker.history.html

        Args:
            stale_nav (bool, optional): Whether to give the premium for a NAV that is not
                current, comparing it with the nearest close available. Defaults to False,
                which leaves the premium empty without a close within three days before the
                NAV Date or when the NAV is likely of the trading day before it.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the Toolkit.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The profile fields (rows) per fund (columns).

        Notes:
            - The dollar volume of a fund listed in another currency is converted at the exchange rate of every day.
            - FinancialModelingPrep publishes the NAV without its date, so NAV Date is the latest New York close the NAV
              can be struck at: the last 16:00 close 16 hours or more before the NAV was updated. An issuer can publish
              its NAV a trading day later, so a NAV within 0.25% of the close of the trading day before while further
              from that of the NAV Date is taken to be of that day and gets no premium, with a logged warning (the
              premium is not taken from the close the NAV fits best, which would make every premium small).
            - The premium is also empty without a close within three days before the NAV Date (an end date in the
              past), when the NAV is in another currency than the listing (a close in pence, GBp or GBX, is compared in
              pounds) and, with a logged warning, when it exceeds 50% either way, which is a data error rather than a
              price.
            - With a currency of the Toolkit, the Price is converted at the rate of its day, the NAV at the rate of the
              NAV Date (that of the close it is compared with, so the premium is the fund's own) and the assets,
              published in the NAV's currency, at the latest rate.
            - Including a stale NAV, the premium is given however old the NAV is: it compares the NAV with the last
              close on or before the NAV Date, or with the latest close when the prices end before the NAV Date or the
              NAV has no date.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["VOO", "QQQ", "AGG"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-10-01",
        )

        toolkit.etf.get_profile()
        ```

        Which returns:

        |                         | VOO                  | QQQ                         | AGG                                  |
        |:------------------------|:---------------------|:----------------------------|:-------------------------------------|
        | Name                    | Vanguard S&P 500 ETF | Invesco QQQ Trust, Series 1 | iShares Core U.S. Aggregate Bond ETF |
        | ETF Company             | Vanguard             | Invesco                     | IShares                              |
        | Asset Class             | Large Cap Equity     | Equity                      | Fixed Income                         |
        | Domicile                | US                   | US                          | US                                   |
        | Inception Date          | 2010-09-07           | 1999-03-10                  | 2003-09-22                           |
        | Expense Ratio           | 0.0003               | 0.0018                      | 0.0003                               |
        | Assets Under Management | 1700000000000        | 475210352597                | 139388224538                         |
        | NAV                     | 698.45               | 704.38                      | 96.07                                |
        | NAV Date                | 2026-10-23           | 2026-10-23                  | 2026-10-23                           |
        | Price                   | 698.58               | 704.4                       | 95.96                                |
        | Premium/Discount        | 0.0002               | 0.0                         | -0.0011                              |
        | Holdings Count          | 505                  | 102                         | 13445                                |
        | Average Volume          | 8676842.9444         | 49390737.9087               | 9471894.381                          |
        | Average Dollar Volume   | 5668940453.2057      | 32197925675.0503            | 933890010.5428                       |
        """
        information = self._fund_data_function("information")
        if information is None or information.empty:
            raise ValueError("No fund information is available for these tickers.")

        funds = [fund for fund in self._funds() if fund in information.columns]
        historical = self._historical()
        close, volume = historical["Close"], historical["Volume"]
        last_year = close.index[-min(len(close), TRADING_DAYS) :]

        currencies = self._listing_currencies()
        today = pd.Timestamp.today().normalize()

        dollar_volume = self._dollar_volume(
            close.loc[last_year, funds], volume.loc[last_year, funds]
        )

        rows = {}
        for fund in funds:
            info = information[fund]
            price = close[fund].dropna()
            latest = float(price.iloc[-1]) if not price.empty else float("nan")
            nav = pd.to_numeric(info.get("NAV"), errors="coerce")
            # The NAV is struck at the 16:00 New York close and published in UTC, often after
            # midnight or the next morning, so its date is that of the last close 16 hours or
            # more before the update in New York; the premium compares it with the close of
            # that date (SEC Rule 6c-11), not with a later close.
            raw = str(info.get("Updated At") or "").strip()
            updated = pd.to_datetime(raw, utc=True, errors="coerce")
            if pd.isna(updated):
                nav_date = pd.NaT
            elif len(raw) <= 10:  # noqa: PLR2004
                # A date without a time is the NAV date itself.
                nav_date = updated.tz_localize(None).normalize()
            else:
                nav_date = (
                    updated.tz_convert("America/New_York").tz_localize(None)
                    - pd.Timedelta(hours=NAV_CLOSE_HOURS)
                ).normalize()
            dates = (
                price.index.to_timestamp() if not price.empty else pd.DatetimeIndex([])
            )
            before = price[dates <= nav_date] if pd.notna(nav_date) else price.iloc[:0]
            close_at_nav = (
                float(before.iloc[-1])
                if not before.empty
                and (nav_date - before.index[-1].to_timestamp()).days <= NAV_PRICE_DAYS
                else float("nan")
            )
            if pd.notna(close_at_nav) and before.index[-1].to_timestamp() != nav_date:
                if nav_date.dayofweek >= 5 or dates.max() > nav_date:  # noqa: PLR2004
                    # A weekend or holiday date from the 16 hours is reported as its close.
                    nav_date = before.index[-1].to_timestamp()
                else:
                    # The prices end before the NAV date, so its close is not known yet.
                    close_at_nav = float("nan")
            if (
                pd.isna(close_at_nav)
                and not stale_nav
                and pd.notna(nav_date)
                and len(dates)
            ):
                # Said in the result's notes, as an empty premium otherwise looks like missing data.
                reason = (
                    f"its prices end on {dates.max():%Y-%m-%d}, before the NAV Date "
                    f"{nav_date:%Y-%m-%d}, so use an end date on or after it"
                    if dates.max() < nav_date
                    else f"there is no close within {NAV_PRICE_DAYS} days before the NAV Date "
                    f"{nav_date:%Y-%m-%d}"
                )
                logger.warning(
                    "No premium data is available for %s: %s. stale_nav=True compares the NAV "
                    "with the nearest close instead.",
                    fund,
                    reason,
                )
            if stale_nav and pd.isna(close_at_nav):
                # Asked for regardless of age: the nearest close there is.
                close_at_nav = float(before.iloc[-1]) if not before.empty else latest
            nav_currency = info.get("NAV Currency")
            listing_currency = currencies.get(fund)
            assets = pd.to_numeric(info.get("Assets Under Management"), errors="coerce")
            if self._currency:
                # The prices are converted at the rate of each day, so the close is taken
                # back into the listing currency at the rate of its date for the premium,
                # which stays the fund's own; the NAV is converted at that same rate and the
                # assets, published in the NAV's currency, at the latest rate.
                fund_currency = (
                    nav_currency
                    if _major_currency(nav_currency)[0]
                    else listing_currency
                )
                rate_date = nav_date if pd.notna(nav_date) else today
                factors = self._conversion_factors(
                    pd.Series({"Close": listing_currency, "NAV": fund_currency}),
                    self._currency,
                    pd.DatetimeIndex([rate_date, today]).unique(),
                )
                close_at_nav = close_at_nav / factors.iloc[0]["Close"]
                if _major_currency(listing_currency)[0] is None:
                    # Without the listing currency the close stays in the Toolkit's.
                    listing_currency = self._currency
            premium = self._premium(
                fund, close_at_nav, nav, nav_currency, listing_currency
            )
            if (
                not stale_nav
                and pd.notna(premium)
                and len(before) > 1
                and before.index[-1].to_timestamp() == nav_date
            ):
                # FMP publishes no date with the NAV, and an issuer can publish it a trading
                # day later than the update suggests. A NAV that fits the previous close
                # while the close of its NAV Date lies further away is then most likely of
                # that day, and the premium would be the day's move: it is left empty, not
                # taken from the close it fits, which would make every premium small.
                previous_premium = (1 + premium) * float(before.iloc[-2]) / float(
                    before.iloc[-1]
                ) - 1
                if abs(previous_premium) <= NAV_DATE_TOLERANCE < abs(premium):
                    logger.warning(
                        "No premium data is available for %s: its NAV fits the close of "
                        "%s (%.2f%%) rather than that of the NAV Date %s (%.2f%%), so it is "
                        "likely of the trading day before, as the NAV Date is taken from "
                        "when FinancialModelingPrep updated it. stale_nav=True compares it "
                        "with the close of the NAV Date.",
                        fund,
                        before.index[-2].strftime("%Y-%m-%d"),
                        previous_premium * 100,
                        f"{nav_date:%Y-%m-%d}",
                        premium * 100,
                    )
                    premium = float("nan")
            if self._currency:
                nav = nav * factors.iloc[0]["NAV"]
                assets = assets * factors.iloc[-1]["NAV"]
            rows[fund] = {
                "Name": info.get("Name"),
                "ETF Company": info.get("ETF Company"),
                "Asset Class": info.get("Asset Class"),
                "Domicile": info.get("Domicile"),
                "Inception Date": info.get("Inception Date"),
                "Expense Ratio": pd.to_numeric(
                    info.get("Expense Ratio"), errors="coerce"
                ),
                "Assets Under Management": assets,
                "NAV": nav,
                "NAV Date": (
                    nav_date.strftime("%Y-%m-%d") if pd.notna(nav_date) else None
                ),
                "Price": latest,
                "Premium/Discount": premium,
                "Holdings Count": pd.to_numeric(
                    info.get("Holdings Count"), errors="coerce"
                ),
                "Average Volume": float(volume.loc[last_year, fund].mean()),
                "Average Dollar Volume": float(dollar_volume[fund].mean()),
            }

        rounding = rounding if rounding is not None else self._rounding
        profile = pd.DataFrame(rows)
        if rounding is not None:
            profile = profile.map(
                lambda value: (
                    round(value, rounding)
                    if isinstance(value, float) and not isinstance(value, bool)
                    else value
                )
            )
        return profile

    @staticmethod
    def _premium(
        fund: str,
        close: float,
        nav: float,
        nav_currency: object,
        listing_currency: object,
    ) -> float:
        """
        The premium (positive) or discount of a close to the NAV, NaN when they are in
        different currencies or the premium is implausible.
        """
        if not nav or pd.isna(nav) or pd.isna(close):
            return float("nan")
        nav_major, nav_factor = _major_currency(nav_currency)
        listing_major, listing_factor = _major_currency(listing_currency)
        if nav_major and listing_major and nav_major != listing_major:
            logger.info(
                "The NAV of %s is in %s and its close in %s, so no premium is given.",
                fund,
                nav_currency,
                listing_currency,
            )
            return float("nan")
        premium = (close * listing_factor) / (nav * nav_factor) - 1
        if abs(premium) > MAXIMUM_PREMIUM:
            logger.warning(
                "The premium of %s (%.2f) points to a NAV in another unit or currency than "
                "its close, so no premium is given.",
                fund,
                premium,
            )
            return float("nan")
        return premium

    @handle_errors
    def get_tracking(
        self,
        period: str = "daily",
        yearly: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Measure how closely every fund tracks the Benchmark of the Toolkit, which for an index fund should be the
        index it follows.

        Tracking is how closely a fund returns what its benchmark returns, ideally the index the fund follows, as an
        index fund aims to return what its index returns. Two measures are used:

        - Tracking Difference: the annualized return of the fund minus that of the benchmark over the period, as
          issuers report it. The expense ratio comes out of the fund's return, so an index fund that replicates its
          index exactly trails it by that much; securities lending income narrows the gap, trading costs widen it.
        - Tracking Error: the annualized volatility of the per-period return difference, how far the fund strays from
          the index from period to period.

        Next to these come the correlation, beta and R squared of the fund's returns with the benchmark's. The
        tracking difference can also be given per calendar year, the return of the fund minus that of the benchmark in
        each year.

        A fund listed in another currency than the benchmark (a London listing of an S&P 500 fund in pounds against
        SPY in dollars) is compared with the benchmark converted into the fund's currency at the exchange rate of each
        date, as the fund's own returns include the move of that currency. The daily closes of the fund and the
        benchmark can differ by the timing of their last trade or the hours of their exchanges, which adds noise to a
        daily tracking error; a tracking error from monthly returns avoids most of it.

        A Tracking Difference below zero means the fund trailed its benchmark over the period, and the gap is usually
        the costs its return carries, so compare it with the fund's expense ratio. A small Tracking Error with a large
        difference says the fund follows its index closely but at a cost, while a large Tracking Error says it strays
        from the index from one period to the next, whatever the difference over the whole period.

        Also known as: tracking difference, tracking error, index tracking.

        For more information, see the following paper:

        - Roll, R. (1992). "A Mean/Variance Analysis of Tracking Error." The Journal of
          Portfolio Management, 18(4), 13-22.

        Data source:
        - FinancialModelingPrep, Stock Price and Volume Data (historical-price-eod/full):
          https://site.financialmodelingprep.com/developer/docs/stable/historical-price-eod-full
        - FinancialModelingPrep, Dividend Adjusted Price Chart (historical-price-eod/dividend-adjusted):
          https://site.financialmodelingprep.com/developer/docs/stable/historical-price-eod-dividend-adjusted
        - FinancialModelingPrep, Dividends Company (dividends):
          https://site.financialmodelingprep.com/developer/docs/stable/dividends-company
        - Yahoo Finance, historical prices (Ticker.history):
          https://ranaroussi.github.io/yfinance/reference/api/yfinance.Ticker.history.html

        Args:
            period (str, optional): The return frequency. Options are: "daily" (daily returns), "weekly"
                (weekly returns), "monthly" (monthly returns), "quarterly" (quarterly returns), "yearly" (yearly
                returns). Defaults to "daily".
            yearly (bool, optional): Whether to return the tracking difference per year.
                Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the Toolkit.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The tracking measures (rows) per fund (columns), or the tracking
            difference per year (rows).

        Notes:
            - Set `benchmark_ticker` to a total return index or to another fund of the same index.
            - Each fund is compared with the Benchmark on the dates both have a close, so a fund whose prices stop
              within a year (after a ticker change, for example) is measured up to its last close.
            - Without an exchange rate the prices are compared as they are, with a logged warning.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["VOO", "IVV", "SPYM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            benchmark_ticker="SPY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.etf.get_tracking(period="monthly")
        ```

        Which returns:

        |                     |    VOO |    IVV |   SPYM |
        |:--------------------|-------:|-------:|-------:|
        | Tracking Difference | 0.0008 | 0.0007 | 0.0006 |
        | Tracking Error      | 0.0011 | 0.0018 | 0.0017 |
        | Correlation         | 1      | 0.9999 | 0.9999 |
        | Beta                | 0.9994 | 1.0014 | 0.9996 |
        | R Squared           | 0.9999 | 0.9999 | 0.9999 |
        """
        check_period(period, PERIODS_PER_YEAR)
        full = self._historical()["Adj Close"]
        if BENCHMARK_TICKER not in full:
            raise ValueError(
                "Tracking is measured against the Benchmark of the Toolkit."
            )
        frequency = "Y" if yearly else FREQUENCIES.get(period)

        # A fund listed in another currency than the Benchmark is compared with the
        # Benchmark converted into its currency, once per currency.
        currencies = self._price_currencies()
        benchmark_currency = (
            self._holding_currencies([self._benchmark_ticker]).get(
                self._benchmark_ticker
            )
            if self._benchmark_ticker
            else None
        )
        benchmarks: dict[object, pd.Series] = {}

        results = {}
        for fund in self._funds():
            currency = currencies.get(fund)
            if currency not in benchmarks:
                benchmarks[currency] = self._benchmark_in_currency(
                    full[BENCHMARK_TICKER], currency, benchmark_currency
                )
            # Only the dates on which both have a close count, so a fund whose prices stop
            # (a ticker change, a delisting) or start later is compared with the Benchmark
            # over the same days, not with the Benchmark's later year-end close.
            pair = pd.concat(
                [full[fund], benchmarks[currency].rename(BENCHMARK_TICKER)], axis=1
            )
            pair = pair[pair.notna().all(axis=1)]
            prices = pair.loc[self._start_date : self._end_date]
            if prices.empty:
                results[fund] = pd.Series(dtype=float)
                continue
            # The first return starts from the last common close before the range (the
            # history holds a year before the start date), so the first period is not lost.
            base = pair[pair.index < prices.index[0]].iloc[-1:]
            if frequency is not None:
                prices = prices.groupby(prices.index.asfreq(frequency)).last()
                base = base.set_axis(base.index.asfreq(frequency))
            if yearly and base.empty:
                # Without a close before the range the first year starts from its first close.
                base = pair.loc[self._start_date :].iloc[[0]]
                base = base.set_axis([prices.index[0] - 1])
            returns = (
                pd.concat([base, prices]).pct_change(fill_method=None).iloc[len(base) :]
            )
            if yearly:
                results[fund] = returns[fund] - returns[BENCHMARK_TICKER]
            else:
                results[fund] = etf_model.get_tracking(
                    returns[fund], returns[BENCHMARK_TICKER], PERIODS_PER_YEAR[period]
                )
        return apply_rounding(
            pd.DataFrame(results), rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_concentration(
        self,
        merge_share_classes: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Measure how concentrated every fund is in its largest holdings.

        A fund's concentration is how much of it sits in its largest holdings: a fund of 500 holdings whose ten
        largest make up a third of it behaves like a fund of far fewer stocks. It is measured by the number of
        holdings, the largest holding and its weight, the weight of the ten largest (shares of the fund) and the
        Herfindahl-Hirschman index, the sum of the squared weights. One over that index is the effective number of
        holdings: how many equally weighted holdings would give the same concentration.

        The measures cover the fund's securities only: cash, collateral, pending dividends, margin, futures, contra
        lines and cash sweep funds (the lines the holdings mark as not a Security) are left out, so they neither
        count as holdings nor carry weight. Their signed total is the cash and derivatives weight, so nothing is
        hidden: a future and the contra line that offsets it add up to about zero.

        The holdings are the latest Financial Modeling Prep publishes, whatever the Toolkit's dates; the date
        Financial Modeling Prep updated them can be weeks after the positions.

        The formula for the Herfindahl-Hirschman index is as follows, with $$w_i$$ the weight of each of the N holdings,
        scaled to sum to one so that cash and holdings without a weight do not dilute it:

        - Herfindahl Hirschman Index = sum(i=1..N, (w_i / sum(j=1..N, w_j))^2)
        - Effective Number of Holdings = 1 / Herfindahl Hirschman Index

        A higher Herfindahl Hirschman Index means the weight sits in fewer holdings, and the Effective Number of
        Holdings is the count of equal holdings that would give the same index. Read it beside the number of holdings: a
        fund with many holdings and a small effective number is concentrated in a few of them, and the weight of the ten
        largest shows the same from another side. Compare funds only on the same holdings publication, since the list
        changes with each one.

        Also known as: fund concentration, portfolio concentration.

        For more information, see the following papers:

        - Hirschman, A.O. (1964). "The Paternity of an Index." The American Economic Review, 54(5), 761.
        - Laakso, M. and Taagepera, R. (1979). "'Effective' Number of Parties: A Measure with
          Application to West Europe." Comparative Political Studies, 12(1), 3-27.

        Data source:
        - FinancialModelingPrep, ETF & Fund Holdings (etf/holdings):
          https://site.financialmodelingprep.com/developer/docs/stable/holdings

        Args:
            merge_share_classes (bool, optional): Whether to merge the share classes of one issuer
                (e.g. GOOGL and GOOG) into one holding before measuring, by the issuer code of their
                CUSIP (its first six characters), so the measures describe the fund's issuers rather
                than its securities. Holdings without a CUSIP stay as they are, and a fund without
                any CUSIP is not merged (with a logged warning). Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the Toolkit.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The Number of Holdings, Largest Holding, Largest Weight, Top 10 Weight,
            Herfindahl-Hirschman Index, Effective Number of Holdings and Cash and Derivatives
            Weight (rows) per fund (columns).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(["VOO", "QQQ", "RSP"], api_key="FINANCIAL_MODELING_PREP_KEY")

        toolkit.etf.get_concentration()
        ```

        Which returns:

        |                              | VOO    | QQQ     | RSP      |
        |:-----------------------------|:-------|:--------|:---------|
        | Number of Holdings           | 507.0  | 101.0   | 504.0    |
        | Largest Holding              | AAPL   | AAPL    | AGPXX    |
        | Largest Weight               | 0.0815 | 0.0749  | 0.0037   |
        | Top 10 Weight                | 0.3684 | 0.4431  | 0.0259   |
        | Herfindahl-Hirschman Index   | 0.0205 | 0.028   | 0.002    |
        | Effective Number of Holdings | 48.88  | 35.7127 | 499.7112 |
        | Cash and Derivatives Weight  | 0.0019 | 0.0007  | 0.0032   |
        """
        weights = self._weights(merge_share_classes, securities_only=True)
        # The signed sum of the cash, derivative and stub lines (a short future's contra line
        # counts negative), NaN for a fund without holdings.
        holdings = self._labelled_holdings(
            self._fund_data_function("holdings"), merge_share_classes
        )
        other_lines = pd.to_numeric(holdings["Weight"], errors="coerce").where(
            ~holdings["Security"], 0
        )
        other_weights = other_lines.groupby(level=0).sum()
        concentration = pd.DataFrame(
            {
                fund: etf_model.get_concentration(
                    fund_weights, float(other_weights.get(fund, float("nan")))
                )
                for fund, fund_weights in weights.items()
            }
        )
        numeric = concentration.drop(index="Largest Holding").apply(
            pd.to_numeric, errors="coerce"
        )
        numeric = apply_rounding(
            numeric, rounding if rounding is not None else self._rounding
        )
        return pd.concat([numeric, concentration.loc[["Largest Holding"]]]).reindex(
            concentration.index
        )

    @handle_errors
    def get_overlap(
        self, rounding: int | None = None, show_columns: str | list[str] | None = None
    ) -> pd.DataFrame:
        """
        Measure how much the funds hold of the same: for every pair of funds the sum, over the holdings they share, of
        the smaller of the two weights.

        The overlap of two funds is how much of them is the same: the sum, over the holdings they share, of the
        smaller of the two weights. An overlap of 0.8 means 80% of the two portfolios is the same, so holding both
        adds little diversification. One minus the overlap equals the active share (see the active share, which scales
        the weights) only for funds whose listed weights each add up to one.

        The weights are taken as listed, not scaled to add up to one, so the overlap of a fund whose list of holdings
        is incomplete is at most the weight that list covers, also with itself on the diagonal (1 for a complete
        list). Holdings are matched on an identifier both funds give: the ISIN when both have one, else the CUSIP,
        else the symbol (or, without one, the name), so a bond one fund lists by name and another by ISIN, or a share
        listed under two tickers, is one holding.

        The holdings are the latest Financial Modeling Prep publishes, whatever the Toolkit's dates. The date
        Financial Modeling Prep updated them can be weeks after the positions, which can be of
        different dates per fund, so two funds can be compared on positions some weeks apart.

        An overlap near 1 means two funds hold almost the same assets, so holding both adds little diversification, and
        an overlap near 0 means they share little. The overlap counts only the weights each fund lists, so a fund with
        an incomplete holdings list shows a lower overlap than it has in fact; check the list's coverage before
        comparing funds. The positions can be weeks apart, so treat small differences with caution.

        Also known as: ETF overlap, portfolio overlap, holdings overlap.

        For more information, see the following paper:

        - Cremers, K.J.M., & Petajisto, A. (2009). "How Active Is Your Fund Manager? A New
          Measure That Predicts Performance." Review of Financial Studies, 22(9), 3329-3365.

        Data source:
        - FinancialModelingPrep, ETF & Fund Holdings (etf/holdings):
          https://site.financialmodelingprep.com/developer/docs/stable/holdings

        Args:
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the Toolkit.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The overlap of every pair of funds, as decimals.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(["VOO", "QQQ", "VTI", "SCHD"], api_key="FINANCIAL_MODELING_PREP_KEY")

        toolkit.etf.get_overlap()
        ```

        Which returns:

        |      |    VOO |    QQQ |    VTI |   SCHD |
        |:-----|-------:|-------:|-------:|-------:|
        | VOO  | 1      | 0.513  | 0.8894 | 0.0845 |
        | QQQ  | 0.513  | 1      | 0.4679 | 0.0558 |
        | VTI  | 0.8894 | 0.4679 | 1      | 0.0784 |
        | SCHD | 0.0845 | 0.0558 | 0.0784 | 1      |
        """
        return apply_rounding(
            etf_model.get_overlap(self._weights()),
            rounding if rounding is not None else self._rounding,
        )

    @handle_errors
    def get_active_share(
        self, rounding: int | None = None, show_columns: str | list[str] | None = None
    ) -> pd.DataFrame:
        """
        Measure how much each fund's holdings differ from every other fund's: half the sum, over all holdings of
        either fund, of the absolute difference between their weights.

        The active share of a fund, introduced by Cremers and Petajisto (2009), is how much its holdings differ from
        those of another portfolio: half the sum, over all holdings of either, of the absolute difference between their
        weights. Against an index fund it shows how far a fund departs from the index, and with that whether an active
        fund's fee buys a portfolio that is actually different from the index; between two funds it shows how much
        owning both diversifies.

        The formula for the active share is as follows, over the N holdings of either fund:

        - Active Share = 1 / 2 * sum(i=1..N, abs(Weight Fund_i - Weight Other Fund_i))

        Where $$Weight Fund_i$$ and $$Weight Other Fund_i$$ are the weights of holding i in the two funds, 0 where a fund
        does not hold it, from today's holdings of each fund. Each fund's weights are scaled to add up to one, so an
        incomplete list of holdings is compared by its proportions. The result is a table of every fund (rows) against
        every other fund (columns), 0 on the diagonal.

        An active share of 0 means identical holdings and 1 no holding in common; 0.2 means 20% of the portfolio differs
        and 80% is the other fund. Cremers and Petajisto call funds below about 0.6 against their benchmark closet
        indexers, as they charge active fees for a largely passive portfolio, and they find that the funds with the
        highest active share outperformed their benchmarks; Petajisto (2013) extends that evidence. Read it with the
        tracking error: a fund can have a high active share and a low tracking error (many small bets across the
        holdings) or the reverse (a few large sector bets).

        Frazzini, Friedman and Pomorski (2016) show that active share depends strongly on the benchmark, as small-cap
        indices with many small holdings make a high active share easy to reach, and that it does not predict returns
        once the benchmark is accounted for, so compare funds only against the same benchmark. Holdings of different
        share classes or listings of the same company count as different holdings unless their identifiers match, which
        raises the active share. The measure uses holdings only and says nothing about whether the differences paid off.
        The overlap and the look-through exposure of the portfolio module show which holdings two funds share.

        For more information, see the following papers:

        - Cremers, K.J.M., & Petajisto, A. (2009). "How Active Is Your Fund Manager? A New Measure That Predicts
          Performance." Review of Financial Studies, 22(9), 3329-3365.
        - Petajisto, A. (2013). "Active Share and Mutual Fund Performance." Financial Analysts Journal, 69(4), 73-93.
          https://doi.org/10.2469/faj.v69.n4.7
        - Frazzini, A., Friedman, J. and Pomorski, L. (2016). "Deactivating Active Share." Financial Analysts Journal,
          72(2), 14-21.
          https://doi.org/10.2469/faj.v72.n2.2

        Also known as: active share.

        Args:
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the Toolkit.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The active share of every fund (rows) against every other fund
            (columns), as decimals.

        Notes:
        - The holdings are today's holdings from Financial Modeling Prep. Each fund's weights
          are scaled to add up to one, so a fund whose list stops at its largest holdings is
          compared by the proportions of those holdings.
        - Holdings are matched on an identifier both funds give: the ISIN when both have one,
          else the CUSIP, else the symbol (or, without one, the name). A share listed under
          two tickers is one holding when its ISIN is given; a company that two funds hold
          through different share classes counts as two holdings.
        - For two funds that each hold all of their weight, the active share equals one minus
          their overlap.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(["VOO", "QQQ", "SCHD", "MGK"], api_key="FINANCIAL_MODELING_PREP_KEY")

        toolkit.etf.get_active_share()
        ```

        Which returns:

        |      |    VOO |    QQQ |   SCHD |    MGK |
        |:-----|-------:|-------:|-------:|-------:|
        | VOO  | 0      | 0.487  | 0.9155 | 0.5057 |
        | QQQ  | 0.487  | 0      | 0.9442 | 0.4042 |
        | SCHD | 0.9155 | 0.9442 | 0      | 1      |
        | MGK  | 0.5057 | 0.4042 | 1      | 0      |
        """
        return apply_rounding(
            etf_model.get_active_share(self._weights()),
            rounding if rounding is not None else self._rounding,
        )

    @handle_errors
    def get_look_through_valuation(
        self,
        holdings: int = 25,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Value every fund through its holdings, as the weighted valuation ratios of the companies it holds.

        A look-through valuation values a fund through the companies it holds: the price-to-earnings, price-to-book,
        price-to-sales and price-to-free-cash-flow ratio, the dividend yield and the net profit margin of its largest
        holdings, weighted by their weight in the fund. The multiples are weighted harmonic means, the multiple of the
        fund as a whole, so one holding with a very high multiple does not dominate. When the holdings' earnings (or
        book value, sales or free cash flow) add up to a loss or to about zero, the fund has no meaningful multiple.

        The ratios are the trailing twelve month ratios Financial Modeling Prep calculates for every holding. The
        coverage says how much of the fund the valuation rests on: the share of the fund's weight held in holdings
        with a usable, non-zero price-to-earnings ratio (or, without price-to-earnings ratios, the first other
        multiple there is).

        A lower look-through multiple means the holdings are cheaper per unit of earnings, weighted by their size in the
        fund. Read the coverage next to it, since a valuation resting on a small share of the fund says little about the
        fund as a whole. Compare the figure with the same multiple of a benchmark index rather than with a fixed level,
        since the multiples move with the sectors the fund holds.

        Also known as: look-through valuation, fund P/E, weighted average P/E.

        For more information, see the following paper:

        - Baker, M. and Ruback, R.S. (1999). "Estimating Industry Multiples." Working paper,
          Harvard University.

        Data source:
        - FinancialModelingPrep, ETF & Fund Holdings (etf/holdings):
          https://site.financialmodelingprep.com/developer/docs/stable/holdings
        - FinancialModelingPrep, Financial Ratios TTM (ratios-ttm):
          https://site.financialmodelingprep.com/developer/docs/stable/metrics-ratios-ttm

        Args:
            holdings (int, optional): The number of largest holdings to value per fund.
                Defaults to 25.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the Toolkit.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The valuation measures and the coverage (rows) per fund (columns).

        Notes:
            - A fund without a meaningful multiple has NaN, with a logged warning.
            - More holdings raise the coverage at the cost of more requests.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(["VOO", "QQQ", "SCHD"], api_key="FINANCIAL_MODELING_PREP_KEY")

        toolkit.etf.get_look_through_valuation()
        ```

        Which returns:

        |                         |     VOO |     QQQ |    SCHD |
        |:------------------------|--------:|--------:|--------:|
        | Price-to-Earnings       | 22.4605 | 28.1189 | 19.7013 |
        | Price-to-Book           |  7.2329 |  8.8787 |  4.753  |
        | Price-to-Sales          |  6.0733 |  6.3907 |  2.2612 |
        | Price-to-Free-Cash-Flow | 48.2144 | 51.84   | 16.8959 |
        | Dividend Yield          |  0.0067 |  0.0051 |  0.0303 |
        | Net Profit Margin       |  0.3521 |  0.2895 |  0.1672 |
        | Coverage                |  0.5188 |  0.7108 |  0.814  |
        """
        validate_window("holdings", holdings)

        weights = {
            fund: fund_weights.sort_values(ascending=False).iloc[:holdings]
            for fund, fund_weights in self._weights().items()
        }
        # Only holdings with a symbol (not bonds identified by their ISIN) have ratios.
        assets = sorted(
            {
                asset
                for fund_weights in weights.values()
                for asset in fund_weights.index
                if asset and len(asset) <= MAXIMUM_SYMBOL_LENGTH and " " not in asset
            }
        )
        if not assets:
            raise ValueError("The holdings of these funds have no symbols to value.")
        ratios = self._ratios_function(assets)
        if ratios is None or ratios.empty:
            raise ValueError("No ratios are available for the holdings of these funds.")
        ratios = ratios.T if set(assets) & set(ratios.columns) else ratios

        valuation = pd.DataFrame(
            {
                fund: etf_model.get_look_through_valuation(fund_weights, ratios)
                for fund, fund_weights in weights.items()
            }
        )
        return apply_rounding(
            valuation, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_liquidity(
        self, rounding: int | None = None, show_columns: str | list[str] | None = None
    ) -> pd.DataFrame:
        """
        Measure how liquid every fund is to trade, from its daily volume and the price impact of trading it.

        A fund's liquidity is how easily it can be traded without moving its price. It answers how large a position an
        investor can build or sell in a day, and at what cost, which matters most for large orders and in stressed
        markets, when liquidity is scarce.

        The formula for the fund liquidity is as follows:

        - Dollar Volume to Assets = mean(Dollar Volume_t) / Assets Under Management
        - Price Impact = mean(abs(Return_t) / Dollar Volume_t) * 100000000

        Where the averages run over the last year of trading days of the period, $$Dollar Volume_t$$ is the close times
        the volume on day t, in US dollars at that day's exchange rate (in the major unit of the currency, pounds rather
        than pence), and $$Return_t$$ the daily total return, so a distribution on its ex-date is not counted as a price
        move. The price impact is the illiquidity measure of Amihud (2002), the average absolute daily return per dollar
        traded, scaled to trading 100 million dollars in a day. The table also shows the average daily volume in units and
        in dollars.

        A higher dollar volume and a lower price impact mean a more liquid fund. A dollar volume to assets of 0.05 means
        a twentieth of the fund changes hands on an average day. Amihud's measure reads as the price move that goes with
        a given amount of trading: a price impact of 0.001 means that a day with 100 million dollars traded went with a
        move of about 0.1%. Compare funds that track the same market: other things equal, the most traded fund in a
        category is the cheaper one to trade in size.

        An ETF can also be traded through its holdings, so a thinly traded fund of liquid holdings is easier to trade
        than its own volume suggests: authorized participants create and redeem shares against baskets of the holdings,
        as Ben-David, Franzoni and Moussawi (2017) describe, and market makers quote large orders on that basis. A fund
        whose holdings are themselves illiquid (small companies, high yield bonds) is not, and in a stressed market its
        price can move away from its net asset value. The Amihud measure is an average over days, so a few days with low
        volume and a large move dominate it, and it attributes the whole price move to trading when much of it comes
        from news. Volume on the exchange misses block trades arranged with market makers away from it.

        For more information, see the following papers:

        - Amihud, Y. (2002). "Illiquidity and Stock Returns: Cross-Section and Time-Series Effects." Journal of
          Financial Markets, 5(1), 31-56.
        - Ben-David, I., Franzoni, F. and Moussawi, R. (2017). "Exchange-Traded Funds." Annual Review of Financial
          Economics, 9, 169-189.
          https://doi.org/10.1146/annurev-financial-110716-032538

        Also known as: ETF liquidity.

        Args:
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the Toolkit for every measure but
                the price impact: that of the largest funds is a fraction of a basis point, so it
                keeps its full precision unless rounding is given.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The liquidity measures (rows) per fund (columns).

        Notes:
            - The dollar volume of a fund listed in another currency is its traded value in the major unit (pounds for
              a close in pence) converted at the exchange rate of every day, and its assets, published in the NAV's
              currency (the major unit of the listing currency when the NAV currency is not published), at the latest
              rate; without an exchange rate these measures are NaN, with a logged warning.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["VOO", "QQQ", "ARKK"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-01-01",
            end_date="2025-12-31",
        )

        toolkit.etf.get_liquidity(rounding=6)
        ```

        Which returns:

        |                               |               VOO |                QQQ |             ARKK |
        |:------------------------------|------------------:|-------------------:|-----------------:|
        | Average Volume                |    7734399.056000 |    48666218.588000 |  10799597.760000 |
        | Average Dollar Volume         | 4400329488.944520 | 26740006060.354679 | 719035298.234000 |
        | Dollar Volume to Assets       |          0.004400 |           0.056257 |         0.117432 |
        | Price Impact per $100 Million |          0.000179 |           0.000036 |         0.002990 |
        """
        data = self._historical().loc[self._start_date : self._end_date]
        data = data.iloc[-min(len(data), TRADING_DAYS) :]
        information = self._fund_data_function("information")

        dollar_volumes = self._dollar_volume(
            data["Close"][self._funds()], data["Volume"][self._funds()]
        )

        listing_currencies = self._listing_currencies()

        liquidity = {}
        for fund in self._funds():
            volume, dollar_volume = data["Volume"][fund], dollar_volumes[fund]
            assets = (
                self._assets_in_dollars(
                    pd.to_numeric(
                        information[fund].get("Assets Under Management"),
                        errors="coerce",
                    ),
                    information[fund].get("NAV Currency"),
                    listing_currencies.get(fund),
                )
                if information is not None and fund in information
                else float("nan")
            )
            liquidity[fund] = {
                "Average Volume": float(volume.mean()),
                "Average Dollar Volume": float(dollar_volume.mean()),
                "Dollar Volume to Assets": (
                    float(dollar_volume.mean()) / assets if assets else float("nan")
                ),
                # Total returns, so a distribution on its ex-date is not counted as a
                # price move.
                "Price Impact per $100 Million": etf_model.get_price_impact(
                    data["Adj Close"][fund].pct_change(fill_method=None), dollar_volume
                ),
            }
        liquidity = pd.DataFrame(liquidity)
        rounded = apply_rounding(
            liquidity, rounding if rounding is not None else self._rounding
        )
        if rounding is None:
            # A price impact of a fraction of a basis point matters, so the Toolkit's
            # rounding would turn it into zero.
            rounded.loc["Price Impact per $100 Million"] = liquidity.loc[
                "Price Impact per $100 Million"
            ]
        return rounded

    def _contributions(
        self, holdings: int | None, index: str | None
    ) -> dict[str, tuple[pd.DataFrame, float, float]]:
        """
        The contribution of the holdings of every fund over the period, with the fund's own
        return and the level that converts a contribution into points.
        """
        if self._prices_function is None:
            raise InvalidArgumentError(
                "The prices of the holdings come from the Toolkit. Please use this method from a "
                "Toolkit (toolkit.etf), or pass prices_function when creating the ETF class."
            )
        validate_window("holdings", holdings)

        weights = {
            fund: fund_weights.sort_values(ascending=False).iloc[:holdings]
            for fund, fund_weights in self._weights().items()
        }
        # Only holdings with a symbol (not bonds identified by their ISIN) have prices.
        symbols = {
            fund: [
                asset
                for asset in fund_weights.index
                if asset and len(asset) <= MAXIMUM_SYMBOL_LENGTH and " " not in asset
            ]
            for fund, fund_weights in weights.items()
        }

        start = pd.Timestamp(self._start_date)
        end = pd.Timestamp(self._end_date)
        today = pd.Timestamp.today().normalize()
        # The holdings are the positions at a close, published (in UTC) like the NAV: the
        # weights are of the last close 16 hours or more before the update in New York.
        published = self._fund_data_function("holdings")
        if published is None:
            published = pd.DataFrame()
        weight_dates = {}
        for fund in weights:
            raw = (
                str(published.loc[fund, "Updated At"].astype(str).max()).strip()
                if "Updated At" in published and fund in published.index
                else ""
            )
            updated = pd.to_datetime(raw, utc=True, errors="coerce")
            if pd.isna(updated):
                weight_dates[fund] = today
            elif len(raw) <= 10:  # noqa: PLR2004
                # A date without a time is the date of the positions itself.
                weight_dates[fund] = updated.tz_localize(None).normalize()
            else:
                weight_dates[fund] = (
                    updated.tz_convert("America/New_York").tz_localize(None)
                    - pd.Timedelta(hours=NAV_CLOSE_HOURS)
                ).normalize()

        tickers = list(
            dict.fromkeys(
                [
                    *self._funds(),
                    *([index] if index else []),
                    *(
                        symbol
                        for fund_symbols in symbols.values()
                        for symbol in fund_symbols
                    ),
                ]
            )
        )
        # The start price is the close before the start date, so the period includes the
        # move of its first day; a week back covers weekends and holidays.
        prices = self._prices_function(
            tickers,
            (start - pd.Timedelta(days=10)).strftime("%Y-%m-%d"),
            max([end, today, *weight_dates.values()]).strftime("%Y-%m-%d"),
        )
        if isinstance(prices.index, pd.PeriodIndex):
            prices.index = prices.index.to_timestamp()
        prices = prices.reindex(columns=tickers)

        if etf_model.get_last_prices(prices, start, inclusive=False).isna().all():
            raise ValueError(
                "There are no prices before the start date to measure the period from."
            )
        # The funds are priced, so an index without any price is not a ticker.
        if index and prices[index].isna().all():
            raise InvalidArgumentError(
                f"index {index!r} has no prices over the period. Please pass the ticker of an "
                "index or fund, such as '^GSPC' for SPY, or None for points of the fund's own "
                "price."
            )

        holding_currencies = self._holding_currencies(
            sorted(
                {symbol for fund_symbols in symbols.values() for symbol in fund_symbols}
                | set(weights)
            )
        )
        fund_currencies = self._price_currencies()

        contributions = {}
        for fund, fund_weights in weights.items():
            # The holdings' prices in the fund's currency, so a holding listed abroad
            # contributes its return to the fund including the exchange rate's move, as the
            # fund holds it. With a currency of the Toolkit that is the currency of the
            # Toolkit, so the fund's own price is converted to it as well, and its return (the
            # Total) is in the currency of its holdings' contributions; the index stays as it
            # is, as its level only turns a contribution into points.
            fund_prices = prices.copy()
            if not holding_currencies.empty:
                listed = [
                    symbol
                    for symbol in [*symbols[fund], fund]
                    if symbol in holding_currencies
                ]
                fund_prices[listed] = prices[listed] * self._conversion_factors(
                    holding_currencies[listed],
                    fund_currencies.get(fund),
                    pd.DatetimeIndex(prices.index),
                )
            start_prices = etf_model.get_last_prices(
                fund_prices, start, inclusive=False
            )
            end_prices = etf_model.get_last_prices(fund_prices, end)
            weight_date_prices = etf_model.get_last_prices(
                fund_prices, weight_dates[fund]
            )
            table = etf_model.get_contribution(
                fund_weights[symbols[fund]],
                start_prices,
                end_prices,
                weight_date_prices,
                float(weight_date_prices[fund] / start_prices[fund]),
            )
            fund_return = float(end_prices[fund] / start_prices[fund] - 1)
            level = float(start_prices[index] if index else start_prices[fund])
            contributions[fund] = (table, fund_return, level)
        return contributions

    @staticmethod
    def _contribution_table(
        table: pd.DataFrame, fund_return: float, level: float, holdings: int | None
    ) -> pd.DataFrame:
        """
        The contributions largest first, then (for a limited number of holdings) their
        subtotal, the remainder and the fund's total, each with its share of the fund's return.
        """
        table = table.sort_values("Contribution", ascending=False)
        start_weight = table["Start Weight"].sum()
        contribution = table["Contribution"].sum()
        # The subtotal of the largest holdings priced, so their part of the fund's return
        # reads without adding up the rows; it is part of the Total, not added to it.
        subtotal = (
            pd.DataFrame(
                {
                    "Start Weight": [start_weight],
                    "Return": [
                        contribution / start_weight if start_weight else float("nan")
                    ],
                    "Contribution": [contribution],
                },
                index=[f"Top {holdings}"],
            )
            if holdings is not None
            else None
        )
        # Cash, holdings without a price and the drift of the rolled back weights.
        rows = pd.DataFrame(
            {
                "Start Weight": [1 - start_weight, 1.0],
                "Return": [float("nan"), fund_return],
                "Contribution": [fund_return - contribution, fund_return],
            },
            index=["Remainder", "Total"],
        )
        table = pd.concat([table, subtotal, rows])
        table["Points"] = table["Contribution"] * level
        # A fund that ends where it started has no return to take a share of.
        table["Share of Total"] = (
            table["Contribution"] / fund_return if fund_return else float("nan")
        )
        return table

    @handle_errors
    def get_contribution(
        self,
        group_by: str = "holding",
        holdings: int | None = None,
        index: str | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate how much every holding or sector of a fund added to or took off its return over the period.

        The contribution of a holding to a fund's return is its weight at the start of the period times its return
        over the period, in decimals and in points of the fund's price (or of an index, e.g. the S&P 500 for SPY).
        Summed per sector, it answers questions such as "how many points did technology take off the S&P 500 this
        month?" and shows when a few large holdings carry an index while most of its stocks fall, or the other way
        around.

        The period runs from the close before the Toolkit's start date to the close on its end date, so a start date
        of January 1 gives the return so far this year. Returns are price returns of the split-adjusted close, as an
        index level such as the S&P 500 is a price index; dividends are not included.

        A fund publishes only its current holdings, so the weights are those of the close the holdings were last
        published for, rolled back to the start of the period with every holding's own price change relative to the
        fund's: $$w_start = w * (P_start / P_H) * (F_H / F_start)$$, with P the holding's price, F the fund's price and
        H the holdings date. That
        is exact for a market capitalization weighted index between rebalancings and drifts with every rebalancing,
        share issuance, buyback and index change in between, so the longer (or the further back) the period, the less
        precise the split.

        The contributions add up to the fund's own price return. A remainder holds what the priced holdings do not
        explain: cash, holdings without a symbol or price (bonds, futures) and that drift. Each contribution's share
        of the total says how much of the fund's move it delivered, e.g. 0.18 for a holding that delivered 18%; a
        share above one means the holding delivered more than the whole move, which the rest of the fund offset, and a
        share below zero means the holding moved against the fund.

        The prices of holdings listed in another currency than the fund are converted into the fund's currency at the
        exchange rate of every date, so their returns include the currency's move, as the fund earns them.

        Also known as: contribution to return, index contribution, points contribution.

        For more information, see the following book:

        - Bacon, C.R. (2008). "Practical Portfolio Performance Measurement and Attribution."
          2nd edition, John Wiley & Sons.

        Data source:
        - FinancialModelingPrep, ETF & Fund Holdings (etf/holdings):
          https://site.financialmodelingprep.com/developer/docs/stable/holdings
        - FinancialModelingPrep, Stock Price and Volume Data (historical-price-eod/full):
          https://site.financialmodelingprep.com/developer/docs/stable/historical-price-eod-full
        - FinancialModelingPrep, Dividend Adjusted Price Chart (historical-price-eod/dividend-adjusted):
          https://site.financialmodelingprep.com/developer/docs/stable/historical-price-eod-dividend-adjusted
        - FinancialModelingPrep, Dividends Company (dividends):
          https://site.financialmodelingprep.com/developer/docs/stable/dividends-company
        - Yahoo Finance, historical prices (Ticker.history):
          https://ranaroussi.github.io/yfinance/reference/api/yfinance.Ticker.history.html

        Args:
            group_by (str, optional): What the contribution is given for. Options are: "holding" (every
                holding), "sector" (every sector, from the holdings' company profiles). Defaults to "holding".
            holdings (int | None, optional): The number of largest holdings (by weight) to
                price, one request each; the rest counts towards the Remainder. Defaults to
                None, which prices every holding with a symbol.
            index (str | None, optional): The ticker of an index whose level at the start of
                the period converts the contributions into index points, e.g. "^GSPC" for SPY.
                Defaults to None, which gives points of the fund's own price.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the Toolkit.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The Start Weight, Return, Contribution, Points and Share of Total of
            every holding or sector, largest contribution first, followed by the Top N subtotal
            (with a number of holdings), the Remainder and the Total; indexed by fund and
            holding (only by holding for a single fund).

        Notes:
        - The sectors are those of the companies' profiles, which can differ a little from the
          index provider's classification (and from the fund's sector weightings).
        - A broad fund holds hundreds of stocks, each a request for its prices; holdings=
          limits that to the largest.
        - The holdings date is the last close 16 hours or more before the update, as for the NAV. The "Updated At" of
          the holdings is the date the data provider updated them, and the positions it
          publishes can be weeks older than that update, so the weights can be of an earlier close than the one taken
          here.
        - The Remainder row holds what the priced holdings do not explain and the Total row is the fund's own price
          return, so the rows add up to it. The Share of Total is every row's contribution over that return (NaN when
          the fund's return is zero).
        - With a number of holdings, a "Top N" row before the Remainder sums the weights, contributions and shares of
          the priced holdings shown (with their weighted return) when that number leaves holdings of a fund out; it is
          part of the Total rather than added to it.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["SPY"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2026-10-01",
            end_date="2026-10-31",
            benchmark_ticker=None,
        )

        toolkit.etf.get_contribution(group_by="sector", index="^GSPC")
        ```

        Which returns:

        |                        |   Start Weight |   Return |   Contribution |    Points |   Share of Total |
        |:-----------------------|---------------:|---------:|---------------:|----------:|-----------------:|
        | Healthcare             |         0.0917 |   0.0976 |         0.0089 |   68.4436 |          -0.9872 |
        | Financial Services     |         0.1124 |   0.0575 |         0.0065 |   49.4652 |          -0.7135 |
        | Consumer Defensive     |         0.0433 |   0.1157 |         0.005  |   38.3094 |          -0.5526 |
        | Energy                 |         0.0342 |   0.1384 |         0.0047 |   36.2618 |          -0.523  |
        | Consumer Cyclical      |         0.0862 |   0.0421 |         0.0036 |   27.7441 |          -0.4002 |
        | Utilities              |         0.0186 |   0.102  |         0.0019 |   14.533  |          -0.2096 |
        | Basic Materials        |         0.0167 |   0.0555 |         0.0009 |    7.0714 |          -0.102  |
        | Real Estate            |         0.0169 |   0.0497 |         0.0008 |    6.4508 |          -0.093  |
        | Industrials            |         0.0738 |  -0.0022 |        -0.0002 |   -1.2152 |           0.0175 |
        | Communication Services |         0.0977 |  -0.15   |        -0.0147 | -112.163  |           1.6178 |
        | Technology             |         0.4083 |  -0.0662 |        -0.027  | -206.704  |           2.9815 |
        | Remainder              |         0.0003 |          |         0.0003 |    2.4743 |          -0.0357 |
        | Total                  |         1      |  -0.0091 |        -0.0091 |  -69.3287 |           1      |
        """
        check_option("group_by", group_by, ("holding", "sector"))

        if group_by == "sector" and self._sector_function is None:
            raise InvalidArgumentError(
                "The sectors of the holdings come from the Toolkit. Please use this method from a "
                "Toolkit (toolkit.etf), or pass sector_function when creating the ETF class."
            )

        contributions = self._contributions(holdings, index)
        # The subtotal of the largest holdings only when the number leaves holdings out, and
        # then for every fund, so the funds' tables have the same rows.
        subtotal = (
            holdings
            if holdings is not None
            and any(len(weights) > holdings for weights in self._weights().values())
            else None
        )
        tables = {}
        for fund, (table, fund_return, level) in contributions.items():
            if group_by == "sector" and self._sector_function is not None:
                sectors = self._sector_function(list(table.index)).reindex(table.index)
                grouped = (
                    table[["Start Weight", "Contribution"]]
                    .groupby(sectors.fillna("Unknown").replace("", "Unknown"))
                    .sum()
                )
                grouped.index.name = None
                grouped.insert(
                    1, "Return", grouped["Contribution"] / grouped["Start Weight"]
                )
                tables[fund] = self._contribution_table(
                    grouped, fund_return, level, subtotal
                )
            else:
                tables[fund] = self._contribution_table(
                    table, fund_return, level, subtotal
                )

        result = apply_rounding(
            pd.concat(tables), rounding if rounding is not None else self._rounding
        )
        if len(tables) == 1:
            return result.loc[next(iter(tables))]
        return result

    @handle_errors
    def get_return_excluding(
        self,
        exclude: str | list[str] | None = None,
        holdings: int | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the return a fund would have had without some of its holdings or sectors.

        The return excluding some holdings or sectors is the return a fund would have had without them: the
        contribution of the other holdings over their weight, Σ contribution / Σ start weight over the holdings that
        remain, so the rest of the fund reweighted to a whole. It answers "what did the S&P 500 do without
        technology?" or "without Nvidia?", and shows how much of an index move comes from a few stocks.

        The contributions are calculated as in the contribution: weights rolled back from the fund's current holdings to
        the start of the period, and price returns from the close before the start date to the close on the end date.
        The same caveat applies: the longer the period, the more the rolled back weights drift from the fund's actual
        weights.

        Only the priced holdings count. What the contribution puts in the remainder (cash, holdings without a price and
        the drift of the rolled back weights) would otherwise all fall on the holdings that remain and, once most of the
        fund is excluded, dominate their return. The return of all priced holdings, the same calculation without excluding
        anything, is therefore the like-for-like comparison; for a stock index fund it is close to the fund's own return.

        The return excluding some holdings is a return per unit of weight that stays in the fund. A value above the
        return of all priced holdings means the excluded holdings were pulling the fund down, and a value below it means
        they were carrying it up. Read it beside the contributions of the same period, since a few large holdings can
        explain most of the gap.

        Also known as: ex-sector return, return excluding holdings.

        For more information, see the following book:

        - Bacon, C.R. (2008). "Practical Portfolio Performance Measurement and Attribution."
          2nd edition, John Wiley & Sons.

        Data source:
        - FinancialModelingPrep, ETF & Fund Holdings (etf/holdings):
          https://site.financialmodelingprep.com/developer/docs/stable/holdings
        - FinancialModelingPrep, Stock Price and Volume Data (historical-price-eod/full):
          https://site.financialmodelingprep.com/developer/docs/stable/historical-price-eod-full
        - FinancialModelingPrep, Dividend Adjusted Price Chart (historical-price-eod/dividend-adjusted):
          https://site.financialmodelingprep.com/developer/docs/stable/historical-price-eod-dividend-adjusted
        - FinancialModelingPrep, Dividends Company (dividends):
          https://site.financialmodelingprep.com/developer/docs/stable/dividends-company
        - Yahoo Finance, historical prices (Ticker.history):
          https://ranaroussi.github.io/yfinance/reference/api/yfinance.Ticker.history.html

        Args:
            exclude (str | list[str] | None, optional): The holdings (tickers, e.g. "NVDA") and
                sectors (e.g. "Technology", as the companies' profiles name them) to leave out.
                Defaults to None, which leaves out the largest holding of each fund (by its
                weight at the start of the period), the single stock that moves the fund most.
            holdings (int | None, optional): The number of largest holdings (by weight) to
                price, one request each; the rest counts towards the rest of the fund.
                Defaults to None, which prices every holding with a symbol.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the Toolkit.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The fund's Return, the Priced Holdings Return, the Excluded Weight
            (at the start of the period), the Excluded Contribution and the Return Excluding
            them (rows) per fund (columns).

        Notes:
            - The return of all priced holdings is in "Priced Holdings Return" and the fund's own return in "Return".

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["SPY", "QQQ"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2026-10-01",
            end_date="2026-10-31",
            benchmark_ticker=None,
        )

        toolkit.etf.get_return_excluding(["NVDA", "MSFT"])
        ```

        Which returns:

        |                        |     SPY |     QQQ |
        |:-----------------------|--------:|--------:|
        | Return                 | -0.0091 | -0.0666 |
        | Priced Holdings Return | -0.0095 | -0.0665 |
        | Excluded Weight        |  0.1415 |  0.141  |
        | Excluded Contribution  | -0.0077 | -0.0076 |
        | Return Excluding       | -0.002  | -0.0685 |
        """
        wanted: set[str] | None = None
        if exclude is not None:
            names = [exclude] if isinstance(exclude, str) else list(exclude)
            wanted = {
                write_share_class(name.strip().upper())
                for name in names
                if name and name.strip()
            }
            if not wanted:
                raise InvalidArgumentError(
                    "Name at least one holding or sector to exclude, or pass None to leave out "
                    "the largest holding of each fund."
                )

        contributions = self._contributions(holdings, index=None)
        priced = sorted(
            {asset for table, _, _ in contributions.values() for asset in table.index}
        )
        sectors = pd.Series(dtype=object)
        if wanted is not None and wanted - {asset.upper() for asset in priced}:
            # Not every name is a holding, so the others are matched against the sectors.
            if self._sector_function is None:
                raise InvalidArgumentError(
                    "The sectors of the holdings come from the Toolkit. Please use this method "
                    "from a Toolkit (toolkit.etf), or pass sector_function when creating the ETF "
                    "class."
                )
            sectors = self._sector_function(priced)
            known = {asset.upper() for asset in priced} | set(
                sectors.dropna().astype(str).str.upper()
            )
            if wanted - known:
                logger.warning(
                    "%s is not a priced holding or a sector of these funds and is not excluded.",
                    ", ".join(sorted(wanted - known)),
                )

        result = {}
        # A ticker that is not a fund (or a fund without published holdings) has nothing
        # to exclude from, so it is left out rather than failing the funds that have them.
        without_holdings = [
            fund for fund, (table, _, _) in contributions.items() if table.empty
        ]
        if without_holdings:
            logger.warning(
                "%s %s no holdings and %s left out.",
                ", ".join(without_holdings),
                "has" if len(without_holdings) == 1 else "have",
                "is" if len(without_holdings) == 1 else "are",
            )
        for fund, (table, fund_return, _) in contributions.items():
            if table.empty:
                continue
            sector = sectors.reindex(table.index).fillna("").astype(str).str.upper()
            # Without names, each fund leaves out its own largest holding (none when no
            # holding has a start weight, as the fund has no price at the start).
            start_weights = table["Start Weight"].dropna()
            names_out = (
                wanted
                if wanted is not None
                else (
                    {str(start_weights.idxmax()).upper()}
                    if not start_weights.empty
                    else set()
                )
            )
            excluded = table.index.str.upper().isin(names_out) | sector.isin(names_out)
            rest = table.loc[~excluded]
            result[fund] = {
                "Return": fund_return,
                # The like-for-like comparison for the Return Excluding.
                # NaN without a start weight (no holding priced at the start), as below.
                "Priced Holdings Return": (
                    float(table["Contribution"].sum() / table["Start Weight"].sum())
                    if table["Start Weight"].sum() > 0
                    else float("nan")
                ),
                "Excluded Weight": float(table.loc[excluded, "Start Weight"].sum()),
                "Excluded Contribution": float(
                    table.loc[excluded, "Contribution"].sum()
                ),
                # The rest of the priced holdings: the fund's remainder (cash, holdings
                # without a price and the drift of the rolled back weights) would otherwise
                # all fall on the rest, which dominates once most of the fund is excluded.
                "Return Excluding": (
                    float(rest["Contribution"].sum() / rest["Start Weight"].sum())
                    if rest["Start Weight"].sum() > 0
                    else float("nan")
                ),
            }
        return apply_rounding(
            pd.DataFrame(result), rounding if rounding is not None else self._rounding
        )
