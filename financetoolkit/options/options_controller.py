"""Options Module"""

__docformat__ = "google"

from collections.abc import Callable
from functools import cached_property

import numpy as np
import pandas as pd

from financetoolkit.options import helpers, options_model
from financetoolkit.options.greeks.greeks_controller import GreeksOptions
from financetoolkit.options.market.market_controller import MarketOptions
from financetoolkit.options.multiasset.multiasset_controller import MultiAssetOptions
from financetoolkit.options.pricing.pricing_controller import PricingOptions
from financetoolkit.options.volatility.volatility_controller import VolatilityOptions
from financetoolkit.ratios import valuation_model
from financetoolkit.risk.helpers import get_observations_per_year
from financetoolkit.utilities import logger_model
from financetoolkit.utilities.dataframe_model import filter_shown_columns
from financetoolkit.utilities.error_model import (
    InvalidArgumentError,
    count_request_failures,
    handle_errors,
)
from financetoolkit.utilities.sources_model import track_sources
from financetoolkit.utilities.statistics_model import apply_rounding

logger = logger_model.get_logger()


# The volatility is measured over the year of returns before the pricing date, once at least a
# month of returns is available.
MINIMUM_VOLATILITY_DAYS = 21


@filter_shown_columns
@track_sources
class OptionsBase:
    """
    The data every options topic shares: prices, volatility, the risk-free rate, dividend yields and the expiries.
    """

    def __init__(
        self,
        tickers: list[str],
        daily_historical: pd.DataFrame | Callable[[], pd.DataFrame] = pd.DataFrame(),
        annual_historical: pd.DataFrame | Callable[[], pd.DataFrame] = pd.DataFrame(),
        risk_free_rate: pd.DataFrame | Callable[[], pd.DataFrame] = pd.DataFrame(),
        quarterly: bool = False,
        rounding: int | None = 4,
        start_date: str | None = None,
        end_date: str | None = None,
        earnings_function: Callable[[], dict[str, str]] | None = None,
    ):
        """
        Initializes the Options Controller Class. The Options module is meant to calculate important options
        metrics such as the First, Second and Third Order Greeks, the Black Scholes Model and the Option
        Chains as well as Implied Volatilities, Breeden-Litzenberger and more.

        Each dataset is either the data itself or a function without arguments that retrieves
        it, which is called when a calculation first needs that dataset. The Toolkit passes
        functions, so no prices or Treasury yields are retrieved before a calculation asks for
        them.

        Args:
            tickers (str | list[str]): The tickers to use.
            daily_historical (pd.DataFrame | Callable[[], pd.DataFrame], optional): The daily
                historical data. Defaults to pd.DataFrame().
            annual_historical (pd.DataFrame | Callable[[], pd.DataFrame], optional): The annual
                historical data. Defaults to pd.DataFrame().
            risk_free_rate (pd.DataFrame | Callable[[], pd.DataFrame], optional): The risk free rate,
                a Treasury yield quoted on a semi-annual bond-equivalent basis, or a euro spot rate
                converted to that basis ("Adj Close" column), that is converted to continuous
                compounding. Every maturity goes through this conversion, so the 13-week bill rate,
                quoted as a discount rate, is approximated as a bond-equivalent yield.
                Defaults to pd.DataFrame().
            quarterly (bool, optional): Whether to use quarterly data. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to 4.
            start_date (str | None, optional): The date, as YYYY-MM-DD, the Toolkit retrieved
                the historical data from. Defaults to None.
            end_date (str | None, optional): The date, as YYYY-MM-DD, the Toolkit retrieved
                the historical data up to. Defaults to None.
            earnings_function (Callable | None, optional): Returns the next earnings date per
                ticker, used by get_implied_move. Defaults to None.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["TSLA", "MU"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        all_greeks = toolkit.options.collect_all_greeks(start_date='2024-01-03')

        all_greeks.loc['TSLA', '2024-01-04']
        ```

        Which returns:

        |   Strike Price |   Delta |   Dual Delta |   Vega |   Theta |    Rho |   Epsilon |   Lambda |   Gamma |   Dual Gamma |   Vanna |    Charm |   Vomma |    Vera |    Veta |     PD |   Speed |   Zomma |   Color |   Ultima |
        |---------------:|--------:|-------------:|-------:|--------:|-------:|----------:|---------:|--------:|-------------:|--------:|---------:|--------:|--------:|--------:|-------:|--------:|--------:|--------:|---------:|
        |            180 |  1      |      -0.9999 | 0      | -0.0193 | 0.4931 |   -0.6533 |   4.0782 |  0      |       0      | -0      |   0      |  0      | -0      | -0      | 0      | -0      |  0      | -0      |   0      |
        |            185 |  1      |      -0.9999 | 0      | -0.0198 | 0.5068 |   -0.6533 |   4.4595 |  0      |       0      | -0      |   0      |  0      | -0      | -0      | 0      | -0      |  0      | -0      |   0      |
        |            190 |  1      |      -0.9999 | 0      | -0.0204 | 0.5205 |   -0.6533 |   4.9195 |  0      |       0      | -0      |   0      |  0      | -0      | -0      | 0      | -0      |  0      | -0      |   0      |
        |            195 |  1      |      -0.9999 | 0      | -0.0209 | 0.5342 |   -0.6533 |   5.4853 |  0      |       0      | -0      |   0      |  0      | -0      | -0      | 0      | -0      |  0      | -0      |   0.0002 |
        |            200 |  1      |      -0.9999 | 0      | -0.0214 | 0.5479 |   -0.6533 |   6.1981 |  0      |       0      | -0      |   0.0003 |  0.0002 | -0      | -0      | 0      | -0      |  0      | -0.0002 |   0.0065 |
        |            205 |  1      |      -0.9999 | 0      | -0.022  | 0.5616 |   -0.6533 |   7.1239 |  0      |       0      | -0.0001 |   0.0097 |  0.0048 | -0.0001 | -0      | 0      | -0      |  0      | -0.0053 |   0.1335 |
        |            210 |  0.9999 |      -0.9998 | 0      | -0.0235 | 0.5752 |   -0.6532 |   8.3742 |  0      |       0      | -0.0015 |   0.1722 |  0.0714 | -0.001  | -0.0002 | 0      | -0      |  0.0007 | -0.0778 |   1.3082 |
        |            215 |  0.9991 |      -0.9989 | 0.0004 | -0.0346 | 0.5884 |   -0.6527 |  10.1489 |  0.0004 |       0.0005 | -0.0143 |   1.6563 |  0.5604 | -0.0095 | -0.002  | 0.0005 | -0.0001 |  0.0051 | -0.5876 |   5.9321 |
        |            220 |  0.9927 |      -0.9919 | 0.0025 | -0.1034 | 0.5979 |   -0.6485 |  12.8004 |  0.0025 |       0.003  | -0.0766 |   8.8524 |  2.3355 | -0.0507 | -0.0087 | 0.003  | -0.0008 |  0.0196 | -2.264  |  10.617  |
        |            225 |  0.9614 |      -0.9584 | 0.0105 | -0.355  | 0.5908 |   -0.628  |  16.8575 |  0.0106 |       0.0119 | -0.2287 |  26.4045 |  5.0433 | -0.1523 | -0.0212 | 0.0119 | -0.0024 |  0.0343 | -3.9573 |   0.4951 |
        |            230 |  0.8655 |      -0.8581 | 0.027  | -0.8792 | 0.5407 |   -0.5654 |  22.8791 |  0.0273 |       0.0294 | -0.3657 |  42.119  |  5.0451 | -0.2463 | -0.0294 | 0.0294 | -0.0039 |  0.008  | -0.8883 | -14.4266 |
        |            235 |  0.6767 |      -0.6646 | 0.0448 | -1.4399 | 0.4279 |   -0.442  |  31.1644 |  0.0453 |       0.0467 | -0.2405 |  27.4427 |  1.3756 | -0.1694 | -0.0267 | 0.0467 | -0.0028 | -0.0575 |  6.6838 |  -6.0896 |
        |            240 |  0.4305 |      -0.4174 | 0.049  | -1.5675 | 0.2745 |   -0.2812 |  41.601  |  0.0496 |       0.0489 |  0.1289 | -15.4004 |  0.2817 |  0.0708 | -0.0254 | 0.0489 |  0.0009 | -0.0752 |  8.707  |  -1.3284 |
        |            245 |  0.2132 |      -0.2036 | 0.0363 | -1.1574 | 0.1367 |   -0.1393 |  53.7837 |  0.0367 |       0.0348 |  0.3795 | -44.314  |  3.7676 |  0.238  | -0.0302 | 0.0348 |  0.0035 | -0.0197 |  2.2468 | -13.8988 |
        |            250 |  0.0803 |      -0.0754 | 0.0186 | -0.5925 | 0.0516 |   -0.0524 |  67.2285 |  0.0188 |       0.0171 |  0.3372 | -39.2457 |  5.9056 |  0.2152 | -0.0281 | 0.0171 |  0.0033 |  0.0301 | -3.518  |  -9.1559 |
        |            255 |  0.0228 |      -0.0211 | 0.0067 | -0.2149 | 0.0147 |   -0.0149 |  81.5108 |  0.0068 |       0.006  |  0.1731 | -20.1217 |  4.3191 |  0.1112 | -0.0171 | 0.006  |  0.0017 |  0.0329 | -3.8307 |   7.2307 |
        |            260 |  0.0049 |      -0.0044 | 0.0018 | -0.0563 | 0.0032 |   -0.0032 |  96.308  |  0.0018 |       0.0015 |  0.0584 |  -6.7872 |  1.8839 |  0.0377 | -0.0069 | 0.0015 |  0.0006 |  0.0162 | -1.8861 |  11.1559 |
        |            265 |  0.0008 |      -0.0007 | 0.0003 | -0.0109 | 0.0005 |   -0.0005 | 111.391  |  0.0003 |       0.0003 |  0.0137 |  -1.5964 |  0.5417 |  0.0089 | -0.0019 | 0.0003 |  0.0001 |  0.0049 | -0.5728 |   6.0301 |
        |            270 |  0.0001 |      -0.0001 | 0      | -0.0016 | 0.0001 |   -0.0001 | 126.604  |  0      |       0      |  0.0023 |  -0.2715 |  0.1086 |  0.0015 | -0.0004 | 0      |  0      |  0.001  | -0.1183 |   1.8733 |
        |            275 |  0      |      -0      | 0      | -0.0002 | 0      |   -0      | 141.839  |  0      |       0      |  0.0003 |  -0.0343 |  0.0158 |  0.0002 | -0.0001 | 0      |  0      |  0.0002 | -0.0175 |   0.3819 |
        |            280 |  0      |      -0      | 0      | -0      | 0      |   -0      | 157.025  |  0      |       0      |  0      |  -0.0033 |  0.0017 |  0      | -0      | 0      |  0      |  0      | -0.0019 |   0.0546 |
        |            285 |  0      |      -0      | 0      | -0      | 0      |   -0      | 172.114  |  0      |       0      |  0      |  -0.0002 |  0.0001 |  0      | -0      | 0      |  0      |  0      | -0.0002 |   0.0057 |
        |            290 |  0      |      -0      | 0      | -0      | 0      |   -0      | 187.072  |  0      |       0      |  0      |  -0      |  0      |  0      | -0      | 0      |  0      |  0      | -0      |   0.0004 |
        |            295 |  0      |      -0      | 0      | -0      | 0      |   -0      | 201.877  |  0      |       0      |  0      |  -0      |  0      |  0      | -0      | 0      |  0      |  0      | -0      |   0      |
        """
        self._tickers = tickers
        # The tickers without expiries after a failed request, which are not known to list no options.
        self._unreached_tickers: set[str] = set()
        self._daily_historical_source = daily_historical
        self._annual_historical_source = annual_historical
        self._risk_free_rate_source = risk_free_rate
        self._quarterly = quarterly
        self._rounding: int | None = rounding
        self._start_date: str | None = start_date
        self._end_date: str | None = end_date
        self._earnings_function = earnings_function
        # The time the live option chains are valued at; None follows the clock, a fixed
        # time (New York time when it has no time zone) makes the results reproducible.
        self._valuation_time: pd.Timestamp | None = None

    @cached_property
    def _daily_historical(self) -> pd.DataFrame:
        """The daily historical data, retrieved when a calculation first needs it."""
        if callable(self._daily_historical_source):
            return self._daily_historical_source()
        return self._daily_historical_source

    @cached_property
    def _annual_historical(self) -> pd.DataFrame:
        """The annual historical data, retrieved when a calculation first needs it."""
        if callable(self._annual_historical_source):
            return self._annual_historical_source()
        return self._annual_historical_source

    @cached_property
    def _prices(self) -> pd.DataFrame:
        """The spot prices."""
        # The spot price is the traded close. On a past pricing date the Adj Close is lowered by
        # every dividend paid after that date, which was not known yet and which the dividend
        # yield q already accounts for. Returns (and so the volatility) do use the Adj Close.
        return self._daily_historical[self._prices_column]

    @property
    def _prices_column(self) -> str:
        """The column of the spot prices: the traded close where the data has it."""
        return "Close" if "Close" in self._daily_historical else "Adj Close"

    @cached_property
    def _trailing_volatility(self) -> pd.DataFrame:
        """The annualized volatility of the year of daily returns up to each date."""
        # The volatility on a date is that of the year of daily returns up to it, so a past
        # pricing date uses only what was known on that date. The year is counted in each
        # ticker's own returns, 252 for a stock and 365 for a ticker that trades every day, so
        # that the window is a calendar year and the annualization matches the calendar days
        # of the option's time. A date a ticker did not trade on takes the volatility of its
        # latest trading day.
        returns = self._daily_historical["Return"]
        return options_model.get_trailing_volatility(
            returns,
            observations_per_year=self._observations_per_year,
            minimum_periods=MINIMUM_VOLATILITY_DAYS,
        ).ffill()

    @cached_property
    def _observations_per_year(self) -> pd.Series:
        """The daily returns in a year per ticker: 252, or 365 for one that trades every day."""
        return get_observations_per_year(self._daily_historical["Return"])

    def _report_short_history(self) -> None:
        """
        Names the tickers with too few daily returns for a volatility. Every option value of
        such a ticker is NaN, which says nothing about why on its own, so this is said on every
        call that uses the volatility, not only the first of an Options instance. A ticker
        without any price is left out: it has a message of its own saying it has no price.
        """
        volatility = self._trailing_volatility
        prices = self._prices
        if short := [
            str(ticker)
            for ticker in volatility.columns
            if volatility[ticker].isna().all()
            and ticker in prices
            and prices[ticker].notna().any()
        ]:
            logger.warning(
                "%s %s fewer than %d daily returns, too few for a volatility, so %s option "
                "values are NaN. Please pass an earlier start_date.",
                ", ".join(short),
                "has" if len(short) == 1 else "have",
                MINIMUM_VOLATILITY_DAYS,
                "its" if len(short) == 1 else "their",
            )

    @property
    def _volatility(self) -> pd.DataFrame:
        """
        The annualized volatility of the year of daily returns up to each date, naming the
        tickers without one (see _report_short_history). A method reads it once per call; a
        helper that runs per ticker reads _trailing_volatility instead.
        """
        self._report_short_history()
        return self._trailing_volatility

    @cached_property
    def _risk_free_rate(self) -> pd.Series:
        """The continuously compounded risk free rate, retrieved when first needed."""
        risk_free_rate = self._risk_free_rate_source
        if not isinstance(risk_free_rate, pd.DataFrame):
            risk_free_rate = risk_free_rate()
        # The Toolkit's risk-free rate is a US Treasury yield (the 10-year by default, set with the
        # Toolkit's risk_free_rate parameter) quoted on a semi-annual bond-equivalent basis, or a euro
        # spot rate the Toolkit converts to that basis. The option formulas discount continuously
        # through e^(-r * t), so the yield is converted to its continuously compounded equivalent
        # once, here. The '13w' rate (^IRX) is a bill discount rate rather than a bond-equivalent yield, and the rate
        # arrives here without its maturity, so it goes through the same semi-annual conversion;
        # a 13-week discount rate of 5% sits 13 basis points below its bond-equivalent yield,
        # which makes the '13w' rate an approximation.  # noqa: E501
        return options_model.get_continuously_compounded_rate(
            risk_free_rate["Adj Close"]
        )

    @cached_property
    def _dividend_yield(self) -> dict[str, pd.Series]:
        """The dividend yield of every year per ticker, as the Black Scholes formula uses it."""
        # Calculate Dividend Yield, relevant for Black Scholes formula, relative to the traded
        # close like the spot price.
        dividend_yield = valuation_model.get_dividend_yield(
            dividends=self._annual_historical.loc[:, "Dividends"].T,
            stock_price=self._annual_historical.loc[
                :, "Close" if "Close" in self._annual_historical else "Adj Close"
            ].T,
        )

        dividend_yields = {ticker: pd.Series() for ticker in self._tickers}

        for ticker in self._tickers:
            dividend_yield_cleaned = dividend_yield.loc[
                ticker, dividend_yield.loc[ticker] != 0
            ]

            if dividend_yield_cleaned.empty:
                # An empty value means the company pays no dividends, so 0 is correct.
                dividend_yield_cleaned = dividend_yield.loc[ticker]

            dividend_yields[ticker] = dividend_yield_cleaned

        return dividend_yields

    @cached_property
    def _daily_dividend_yield(self) -> pd.DataFrame:
        """The trailing dividend yield on every date."""
        # The dividend yield on a date: the dividends of the 365 days up to it over the close of
        # that date, see options_model.get_trailing_dividend_yield.
        if "Close" not in self._daily_historical:
            return pd.DataFrame()

        return options_model.get_trailing_dividend_yield(
            close=self._daily_historical["Close"],
            adjusted_close=self._daily_historical["Adj Close"],
            dividends=self._daily_historical.get("Dividends"),
        )

    def _pricing_date(self, start_date: str | None) -> pd.Period:
        """
        The date the theoretical option values start from: the last date of the historical
        data, or the last trading day on or before `start_date`, so that a weekend or holiday
        uses the close before it rather than being rejected.

        Args:
            start_date (str | None): The requested date, None for the last date.

        Returns:
            pd.Period: The date of the prices to use.

        Raises:
            ValueError: If start_date is not a date or lies before the historical data.
        """
        dates = self._prices.index

        if start_date is None:
            self._report_short_year(dates[-1])
            return dates[-1]

        try:
            requested = pd.Period(start_date, freq="D")
        except ValueError as error:
            raise InvalidArgumentError(
                f"The start date {start_date} is not a valid date. Pass it as 'YYYY-MM-DD', such as '2024-01-02'."
            ) from error

        position = dates.searchsorted(requested, side="right") - 1

        if position < 0:
            raise ValueError(
                f"The start date {start_date} lies before the historical data, which starts on "
                f"{dates[0]}."
            )

        if dates[position] != requested:
            logger.info(
                "There are no prices on %s, so the option values start from %s.",
                start_date,
                dates[position],
            )

        self._report_short_year(dates[position])
        return dates[position]

    def _report_short_year(self, date: pd.Period) -> None:
        """
        Names the tickers with less than a year of returns up to a pricing date, as their
        option inputs then differ from the documented ones without anything in the result
        saying so: the volatility is taken over the returns there are, and the dividend yield
        sums the dividends from the first price up to the pricing date, so it can understate a
        full year. Where no daily yield exists, the latest annual yield is used instead. A
        ticker with too few returns for any volatility is named by _report_short_history.

        Args:
            date (pd.Period): The pricing date.
        """
        returns = self._daily_historical["Return"]
        counts = returns.loc[:date].notna().sum()

        for ticker in [ticker for ticker in self._tickers if ticker in returns]:
            count = int(counts[ticker])
            if (
                count < MINIMUM_VOLATILITY_DAYS
                or count >= self._observations_per_year[ticker]
            ):
                continue

            has_trailing_yield = (
                not self._daily_dividend_yield.empty
                and ticker in self._daily_dividend_yield
                and date in self._daily_dividend_yield.index
                and pd.notna(self._daily_dividend_yield.loc[date, ticker])
            )
            annual_yield = self._dividend_yield.get(ticker, pd.Series(dtype=float))

            first_date = self._prices[ticker].first_valid_index()
            if has_trailing_yield:
                # Within the first year of prices the window starts at the first price.
                first_year_end = first_date.to_timestamp() + pd.Timedelta(
                    options_model.DIVIDEND_YIELD_WINDOW
                )
                dividend_source = (
                    f" and the dividend yield sums the dividends from {first_date} to {date}, "
                    "so it can understate a full year"
                    if date.to_timestamp() < first_year_end
                    else ""
                )
            elif annual_yield.empty:
                dividend_source = " and the dividend yield is 0"
            else:
                year = str(annual_yield.index[-1])
                last_date = self._prices.index[-1]
                # The year of the last price holds the dividends up to that date only.
                dividend_source = f" and the dividend yield is that of {year}" + (
                    f" up to {last_date}" if year == str(last_date.year) else ""
                )

            logger.warning(
                "There are %d daily returns of %s up to %s, less than a year, so the "
                "volatility is taken over them%s; set start_date a year or more before the "
                "pricing date for the documented inputs.",
                count,
                ticker,
                date,
                dividend_source,
            )

    def _dividend_yield_on(self, ticker: str, date) -> float:
        """
        The dividend yield of a ticker on a pricing date: the dividends of the 365 days up to
        that date over its close, or the latest annual yield when there are no daily prices,
        converted to the continuously compounded $$ln(1 + q)$$ the option formulas discount with.

        Args:
            ticker (str): The ticker.
            date: The pricing date.

        Returns:
            float: The dividend yield as a decimal.
        """
        if (
            not self._daily_dividend_yield.empty
            and ticker in self._daily_dividend_yield
            and date in self._daily_dividend_yield.index
        ):
            value = self._daily_dividend_yield.loc[date, ticker]
            if pd.notna(value):
                return float(np.log1p(value))

        # The trailing yield is a simple annual rate (a year of dividends over the price) while
        # the option formulas carry it continuously through e^(-q * t); ln(1 + q) grows the
        # stock by the same amount over a year, as the risk-free rate conversion does.  # noqa: E501
        return float(np.log1p(self._dividend_yield[ticker].iloc[-1]))

    def _projected_dividends(
        self, ticker: str, date: pd.Period, horizon_days: int
    ) -> pd.Series:
        """
        The cash dividends a ticker is expected to pay in the `horizon_days` after a pricing
        date, projected from the dividends it paid up to that date (see
        `options_model.get_projected_dividends`). A price history without dividends projects
        none.

        Args:
            ticker (str): The ticker.
            date (pd.Period): The pricing date.
            horizon_days (int): The number of calendar days to project.

        Returns:
            pd.Series: The dividend per share by the number of days after the pricing date.
        """
        if "Dividends" not in self._daily_historical.columns.get_level_values(0):
            logger.warning(
                "The historical data has no dividends, so %s is priced without them.",
                ticker,
            )
            return pd.Series(dtype=float, name="Dividend")

        return options_model.get_projected_dividends(
            dividends=self._daily_historical["Dividends"][ticker],
            pricing_date=date.to_timestamp() if isinstance(date, pd.Period) else date,
            horizon_days=horizon_days,
        )

    def _dividends_until(
        self, ticker: str, expiration_date: str
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        The times in years from now and the amounts of the dividends a ticker is projected to pay
        up to an expiry, from the dividends in its price history. None for an index.

        Args:
            ticker (str): The ticker.
            expiration_date (str): The expiration date.

        Returns:
            tuple[np.ndarray, np.ndarray]: The time to each ex-dividend date in years and the
            dividend per share.
        """
        if ticker.startswith("^"):
            return np.array([]), np.array([])
        # Projected from the last date of the price history, so that a history that ends
        # earlier is not mistaken for a stock that stopped paying.
        last_date = self._daily_historical.index[-1]
        if isinstance(last_date, pd.Period):
            last_date = last_date.to_timestamp()
        now = self._current_time()
        days_passed = (now.date() - last_date.date()).days
        if days_passed <= 7:  # noqa: PLR2004
            # A history up to the last trading day misses no dividends.
            last_date, days_passed = pd.Timestamp(now.date()), 0
        projected = self._projected_dividends(
            ticker,
            last_date,
            days_passed + helpers.get_days_to_expiration(expiration_date, now),
        )
        projected = projected[projected.index > days_passed]

        return (
            (projected.index.to_numpy(dtype=float) - days_passed) / 365,
            projected.to_numpy(dtype=float),
        )

    def _dividend_yield_until(
        self,
        ticker: str,
        expiration_date: str,
        stock_price: float,
        risk_free_rate: float,
        time_to_expiration: float,
    ) -> float:
        """
        The continuous dividend yield of a ticker up to an expiry of its option chain: the
        dividends projected before that date (see `options_model.get_expected_dividend_yield`), as a
        dividend moves the option prices of an expiry in full or not at all. A price history
        whose dividends are missing gives the trailing yield on its last date.

        Args:
            ticker (str): The ticker.
            expiration_date (str): The expiration date.
            stock_price (float): The price of the underlying.
            risk_free_rate (float): The continuously compounded risk free rate.
            time_to_expiration (float): The time to expiration in years.

        Returns:
            float: The dividend yield as a decimal.
        """
        if (
            "Dividends" not in self._daily_historical.columns.get_level_values(0)
            or self._daily_historical["Dividends"][ticker].isna().all()
        ):
            return self._dividend_yield_on(ticker, self._daily_historical.index[-1])

        times, amounts = self._dividends_until(ticker, expiration_date)

        return options_model.get_expected_dividend_yield(
            stock_price,
            # A dividend on the expiration date counts, also when the hours left are fewer than the days.
            np.minimum(times, time_to_expiration),
            amounts,
            risk_free_rate=risk_free_rate,
            time_to_expiration=time_to_expiration,
        )

    def _expiration_dates(self) -> dict[str, list[str]]:
        """The expiration dates Yahoo Finance lists for each ticker, as each has its own."""
        dates: dict[str, list[str]] = {}
        for ticker in self._tickers:
            with count_request_failures() as failed_requests:
                dates[ticker] = options_model.get_option_expiry_dates(ticker=ticker)
            # Without expiries after a failed request, a ticker is not known to list no options.
            if dates[ticker] or not failed_requests():
                self._unreached_tickers.discard(ticker)
            else:
                self._unreached_tickers.add(ticker)
        return dates

    def _all_expiration_dates(self, shared_first: bool = False) -> list[str]:
        """
        The expiration dates of the tickers together, in date order, so a date one ticker
        lists is valid for the analysis (the tickers without it are left out). With
        `shared_first`, only the dates every ticker lists, when they have any in common.
        """
        dates_per_ticker = [
            dates for dates in self._expiration_dates().values() if dates
        ]
        shared = (
            set.intersection(*map(set, dates_per_ticker)) if dates_per_ticker else set()
        )
        return sorted(
            shared
            if shared_first and shared
            else {date for dates in dates_per_ticker for date in dates}
        )

    @handle_errors
    def get_option_chains(
        self,
        expiration_date: str | None = None,
        put_option: bool = False,
        show_expiration_dates: bool = False,
        rounding: int | None = None,
        strike_price_range: float | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Get the Option Chains: the available options of each ticker as reported by
        Yahoo Finance, with their prices, volume, open interest and implied volatility.

        An option chain is the list of all option contracts listed on an underlying, the calls and the puts, by
        expiration date and strike price. For each contract it shows the last traded price, the bid and the ask,
        the change on the day, the volume and open interest, the implied volatility and whether the option is in
        the money. The chains come from Yahoo Finance.

        The chain shows where the market prices an underlying's options: the bid-ask spread and the open interest
        say how liquid a contract is, and the implied volatilities across strikes and expirations form the
        volatility smile and term structure that option models are calibrated to.

        Every ticker has its own expiration dates: one lists weekly options, another only monthly ones. When Yahoo
        Finance has no options for a ticker, the theoretical prices of the Black-Scholes model and the Greeks give
        an understanding of what its options would be worth over time.

        Also known as: options chain.

        Data source:
        - Yahoo Finance, option chains (options):
          https://finance.yahoo.com/quote/AAPL/options/

        Args:
            expiration_date (str | None, optional): The expiration date to use. Defaults to None which means each
                ticker uses its own nearest expiration date.
            put_option (bool, optional): Whether to show the put options instead of the call options.
                Defaults to False.
            show_expiration_dates (bool, optional): Whether to return the available expiration dates instead of
                the option chains: a list for a single ticker and a list per ticker (a dictionary) for several.
                Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            strike_price_range (float | None, optional): Only the strikes within this fraction of the
                current stock price, e.g. 0.05 for strikes within 5% of it. Defaults to None, which
                keeps every strike.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: the option chains with the tickers and strike prices as the index
            and the contract details (Expiration Date, Contract Symbol, Last Trade Date, Last
            Price, Bid, Ask, Change, Percent Change (a decimal), Volume, Open Interest, Implied
            Volatility, In The Money and Currency) as the columns. When every ticker shares
            the expiration date, it is also stored as the DataFrame's name. If
            show_expiration_dates is True, it returns the expiration dates instead.

        Notes:
        - The columns are the Expiration Date, Contract Symbol, Last Trade Date, Last Price, Bid, Ask, Change,
          Percent Change, Volume, Open Interest, Implied Volatility, In The Money and Currency.
        - Without an expiration date each ticker shows its nearest expiry; with one, a ticker that has no options
          expiring on that date is left out with a warning that lists its own expiration dates.
        - Related measures: `get_black_scholes_model`, `collect_all_greeks`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(["MSFT"], api_key="FINANCIAL_MODELING_PREP_KEY")

        option_chains = toolkit.options.get_option_chains(strike_price_range=0.05)

        option_chains.loc["MSFT", ["Bid", "Ask"]]
        ```

        Which returns:

        |   Strike Price |   Bid |   Ask |
        |---------------:|------:|------:|
        |          502.5 | 16.6  | 18.75 |
        |          507.5 | 13.25 | 14.4  |
        |          512.5 |  9.7  | 10.55 |
        |          517.5 |  6.8  |  7.35 |
        |          522.5 |  4.25 |  4.8  |
        |          527.5 |  2.6  |  2.88 |
        |          532.5 |  1.45 |  1.6  |
        |          537.5 |  0.71 |  0.98 |
        |          542.5 |  0.34 |  0.4  |
        """
        expiry_dates = self._expiration_dates()

        if show_expiration_dates:
            return (
                expiry_dates[self._tickers[0]]
                if len(self._tickers) == 1
                else expiry_dates
            )

        # Each ticker is checked against its own expiration dates, so a date that only
        # some tickers list leaves the others out rather than refusing them all.
        dates = {
            ticker: (expiration_date or available[0])
            for ticker, available in expiry_dates.items()
            if available and (expiration_date is None or expiration_date in available)
        }
        if not dates:
            listed = {
                ticker: available
                for ticker, available in expiry_dates.items()
                if available
            }
            if expiration_date is None or not listed:
                raise ValueError(
                    f"Yahoo Finance has no options of {', '.join(self._tickers)}."
                )
            raise InvalidArgumentError(
                f"The expiration date {expiration_date} is not a valid date. Choose from "
                + "; ".join(
                    f"{ticker}: {', '.join(available)}"
                    for ticker, available in listed.items()
                )
            )
        for ticker, available in expiry_dates.items():
            if ticker in dates:
                continue
            logger.warning(
                f"No options data is available for {ticker} expiring on {expiration_date}, so it is left out. "
                f"Its expiration dates are {', '.join(available)}."
                if available
                else f"No options data is available for {ticker}, so it is left out: "
                f"{helpers.no_options_reason(ticker in self._unreached_tickers)}."
            )

        chains = [
            options_model.get_option_chains(
                tickers=[ticker], expiration_date=date, put_option=put_option
            )
            for ticker, date in dates.items()
        ]
        chains = [chain for chain in chains if not chain.empty]
        if not chains:
            raise ValueError(
                f"Yahoo Finance has no option chains of {', '.join(dates)} for "
                f"{', '.join(sorted(set(dates.values())))}."
            )
        option_chains = pd.concat(chains)
        # The expiry each ticker's chain is for, as they differ without an expiration date.
        option_chains.insert(
            0,
            "Expiration Date",
            option_chains.index.get_level_values(0).map(dates),
        )

        option_chains["Change"] = option_chains["Change"].pipe(
            apply_rounding, rounding if rounding is not None else self._rounding
        )
        # Yahoo Finance quotes the change in percent (-3.36 for -3.36%), shown as a decimal.
        option_chains["Percent Change"] = (option_chains["Percent Change"] / 100).pipe(
            apply_rounding, rounding if rounding is not None else self._rounding
        )
        option_chains["Implied Volatility"] = option_chains["Implied Volatility"].pipe(
            apply_rounding, rounding if rounding is not None else self._rounding
        )

        if strike_price_range is not None:
            # The strikes around the current price, where the trading (and the question) is.
            option_chains = helpers.keep_strikes_near_price(
                option_chains,
                pd.Series(
                    {
                        ticker: self._spot_price(ticker, option_chains.loc[ticker])
                        for ticker in option_chains.index.get_level_values(0).unique()
                    }
                ),
                strike_price_range,
            )

        option_chains = option_chains.drop(columns="Underlying Price", errors="ignore")

        if len(set(dates.values())) == 1:
            option_chains.name = next(iter(dates.values()))

        return option_chains

    def _current_time(self) -> pd.Timestamp:
        """
        The time the live option chains are valued at, or _valuation_time when it is set.
        While the exchange is open that is the current time in New York; while it is closed,
        the 16:00 close of the latest weekday in the historical data, as the quotes are
        those of that session (see `helpers.get_valuation_time`). The time to expiration runs
        from it to 16:00 New York time on the expiration date.
        """
        if self._valuation_time is not None:
            return pd.Timestamp(self._valuation_time)

        dates = self._prices.dropna(how="all").index
        weekdays = dates[dates.dayofweek < 5]  # noqa: PLR2004
        return helpers.get_valuation_time(weekdays[-1] if len(weekdays) else None)

    def _spot_price(self, ticker: str, *chains: pd.DataFrame) -> float:
        """
        The price of the underlying to combine with live option chains: the price quoted
        with the chain (Yahoo Finance's regular market price) when
        the source provides one, otherwise the traded Close of the last historical date.
        The Adjusted Close is not used, since it is scaled down for later dividends and so
        is not a price the strikes can be compared with.
        """
        for chain in chains:
            if "Underlying Price" in chain:
                quoted = pd.to_numeric(chain["Underlying Price"], errors="coerce")
                quoted = quoted[quoted > 0]
                if not quoted.empty:
                    return float(quoted.iloc[-1])
        prices = (
            self._daily_historical["Close"]
            if "Close" in self._daily_historical.columns.get_level_values(0)
            else self._prices
        )
        return float(prices[ticker].dropna().iloc[-1])


# ruff: noqa: E501


@filter_shown_columns
@track_sources
class Options(
    PricingOptions,
    GreeksOptions,
    VolatilityOptions,
    MarketOptions,
    MultiAssetOptions,
    OptionsBase,
):
    """
    The Options module is meant to calculate important options metrics such as the
    First, Second and Third Order Greeks, the Black Scholes Model and the Option Chains as well as
    Implied Volatilities, Breeden-Litzenberger and more.
    """
