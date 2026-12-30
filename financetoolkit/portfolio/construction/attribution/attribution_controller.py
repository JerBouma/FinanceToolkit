"""Portfolio Attribution Module"""

__docformat__ = "google"

from collections.abc import Callable

import numpy as np
import pandas as pd

from financetoolkit.portfolio.construction.attribution import attribution_model
from financetoolkit.portfolio.construction.optimization import estimation_model
from financetoolkit.portfolio.helpers import BENCHMARK_TICKER, WEIGHT_SUM_TOLERANCE
from financetoolkit.utilities.dataframe_model import filter_shown_columns
from financetoolkit.utilities.error_model import (
    InvalidArgumentError,
    check_option,
    count_request_failures,
    handle_errors,
)
from financetoolkit.utilities.logger_model import get_logger
from financetoolkit.utilities.sources_model import track_sources

# ruff: noqa: E501

logger = get_logger()

# The ticker of the 13-week Treasury bill yield, the rate cash earns in a stress scenario.
CASH_YIELD_TICKER = "^IRX"

# The trading days an asset's first price may come after the first day of an attribution.
START_PRICE_TOLERANCE_DAYS = 5

# The share of the benchmark fund its sectors without a sector fund may have before a warning
# says the attribution covers only part of it (cash and other leftovers are below it).
BENCHMARK_COVERAGE_TOLERANCE = 0.01

# The sub-periods of a linked attribution and their pandas frequencies. Days are left out:
# every sub-period is an attribution of its own, which over years of days takes long.
SUB_PERIODS = {
    "weekly": "W",
    "monthly": "M",
    "quarterly": "Q",
    "yearly": "Y",
}


@filter_shown_columns
@track_sources
class AttributionConstruction:
    """
    Exposures and attribution: the stress test, the look-through exposure, the Brinson attribution and the
    factor attribution.
    """

    # A Toolkit with a currency sets this to a function returning the daily prices of its
    # assets valued in it at the exchange rate of each date, as the sector funds are.
    _valuation_function: Callable[[], pd.DataFrame] | None = None

    def _get_prices(self, tickers: list[str], start: str, end: str) -> pd.DataFrame:
        """The daily prices of other tickers over a date range."""
        if self._price_function is None:
            raise InvalidArgumentError(
                "The prices of other tickers come from the Toolkit. Please use this method from a "
                "Toolkit (toolkit.portfolio), or pass price_function when creating the "
                "PortfolioConstruction class."
            )
        return self._price_function(tickers, start, end)

    @handle_errors
    def get_stress_test(
        self,
        weights: dict[str, float] | None = None,
        scenarios: dict[str, tuple[str, str]] | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate how a portfolio would have fared in historical market crises.

        A stress test asks how a portfolio would have fared in a market crisis of the past. It replays each historical
        scenario on today's holdings: the return of every asset and of the buy-and-hold portfolio from the start to the
        end of the scenario, next to the benchmark. That shows how deep the portfolio could fall in a crash like those
        before, and which holdings would drive or cushion the loss, which a volatility figure from calm years does not.

        The default scenarios run from the peak to the trough of the S&P 500: the Dot-com Crash, the Global Financial
        Crisis, the Euro Area Debt Crisis, the 2015-2016 and 2018 Q4 sell-offs, the COVID-19 Crash and the 2022 Rate
        Shock. Custom scenarios take any start and end date.

        The formula for the stress test is as follows:

        - W = sum(i=1..N, w_i)
        - Portfolio Return = W * sum(i=1..M, w_i * r_i) / sum(i=1..M, w_i) + (1 - W) * r_cash
        - Coverage = sum(i=1..M, abs(w_i)) / sum(i=1..N, abs(w_i))

        Where $$w_i$$ are the weights of the N assets, $$r_i$$ the return of asset i from its last price on or before the
        start of the scenario to its last price on or before the end, M the number of assets with prices in the scenario
        and $$r_cash$$ the return of cash, the 13-week Treasury bill yield over the scenario, earned on the part of the
        weights below one (or paid on the part above one). Assets that were not listed yet are left out and the others
        scaled up to the same net weight, and the Coverage shows the share of the portfolio's gross exposure that had
        data, between 0 and 1. The weights are held fixed through the scenario, a buy-and-hold portfolio that is not
        rebalanced along the way, and the asset returns are in the currency of each listing.

        Read the Portfolio Return against the Benchmark Return of the same scenario: a portfolio that lost much less
        than the benchmark in most crises is defensive, one that lost more takes more market risk than the benchmark.
        The asset columns show which holdings carried the loss and which cushioned it.

        A historical stress test only replays what happened: the next crisis need not look like any of the past ones, as
        the 2022 Rate Shock showed, when stocks and bonds fell together. Today's holdings were often different companies
        in a past crisis, or not listed at all, which a Coverage below 1 flags; a portfolio scaled up from the assets
        that did exist can look very different from the actual one. The peak-to-trough window of the S&P 500 is not the
        worst window for every portfolio, and the path within it, which the maximum drawdown measures, can be deeper
        than the return from start to end. The Value at Risk and the Conditional Value at Risk of the risk module give
        model-based alternatives.

        Also known as: historical scenario analysis, crisis replay, what-if analysis.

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
            weights (dict[str, float] | None, optional): The weight per asset; weights that sum to less than one hold the rest, 1 - Σw, as cash at the risk
                free rate, and weights above one borrow the difference at it
                (the 13-week Treasury bill yield over the scenario, a Cash column).
                Defaults to None, which uses the latest weights of the Portfolio the Toolkit
                came from, or equal weights.
            scenarios (dict[str, tuple[str, str]] | None, optional): Custom scenarios as
                {"name": ("start date", "end date")}. Defaults to None, the scenarios
                above.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per scenario its Start Date and End Date, the Portfolio Return,
            the Benchmark Return, the Coverage (the share of the portfolio's gross
            exposure with prices in the scenario, from 0 to 1) and the return of every
            asset.

        Notes:
        - An asset that was not listed yet at the start of a scenario has no return there;
          the other weights are scaled up to a net weight of one and the Coverage shows
          the share of the gross exposure that had data: the sum of $$abs(w_i)$$ over the assets
          with prices divided by that over all assets.
        - When the assets with prices have a net weight of zero or less (only the short
          positions of a long-short portfolio), they cannot be scaled up to the
          portfolio, so the Portfolio Return of that scenario is empty and a warning is
          logged, as it is when none of the assets has prices.
        - The prices are retrieved for each scenario, so the scenarios do not have to fall within the Toolkit's date
          range.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "JNJ", "XOM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.portfolio.get_stress_test()
        ```

        Which returns:

        | Scenario                | Start Date   | End Date   |   Portfolio Return |   Benchmark Return |   Coverage |    AAPL |    MSFT |     JNJ |     XOM |
        |:------------------------|:-------------|:-----------|-------------------:|-------------------:|-----------:|--------:|--------:|--------:|--------:|
        | Dot-com Crash           | 2000-03-24   | 2002-10-09 |            -0.22   |            -0.4751 |          1 | -0.8044 | -0.6061 |  0.6314 | -0.1009 |
        | Global Financial Crisis | 2007-10-09   | 2009-03-09 |            -0.3836 |            -0.5519 |          1 | -0.504  | -0.4817 | -0.2658 | -0.2829 |
        | Euro Area Debt Crisis   | 2011-04-29   | 2011-10-03 |            -0.0479 |            -0.1861 |          1 |  0.0697 | -0.0415 | -0.0386 | -0.1812 |
        | 2015-2016 Sell-off      | 2015-05-21   | 2016-02-11 |            -0.0673 |            -0.1298 |          1 | -0.2769 |  0.0619 |  0.008  | -0.0624 |
        | 2018 Q4 Sell-off        | 2018-09-20   | 2018-12-24 |            -0.2118 |            -0.1935 |          1 | -0.3303 | -0.1676 | -0.1292 | -0.2199 |
        | COVID-19 Crash          | 2020-02-19   | 2020-03-23 |            -0.3271 |            -0.3372 |          1 | -0.3067 | -0.2739 | -0.2491 | -0.4789 |
        | 2022 Rate Shock         | 2022-01-03   | 2022-10-12 |             0.0017 |            -0.245  |          1 | -0.2368 | -0.3212 | -0.0329 |  0.5976 |
        """
        assets = self._get_assets()
        self._check_currencies(assets)
        resolved = self._resolve_weights(weights, assets)
        scenarios = scenarios or attribution_model.HISTORICAL_SCENARIOS
        cash = 1 - float(resolved.sum())
        holds_cash = abs(cash) > WEIGHT_SUM_TOLERANCE

        tickers = list(assets)
        if self._benchmark_name and self._benchmark_name not in tickers:
            tickers.append(self._benchmark_name)
        if holds_cash:
            # The yield of the 13-week Treasury bill, in percent, as the rate cash earns.
            tickers.append(CASH_YIELD_TICKER)

        rows = []
        for name, (start, end) in scenarios.items():
            # A few days before the start, so the last price on the start date is found.
            buffer_start = (pd.Timestamp(start) - pd.Timedelta(days=10)).strftime(
                "%Y-%m-%d"
            )
            prices = self._get_prices(tickers, buffer_start, end)
            returns = attribution_model.get_scenario_returns(
                prices.reindex(columns=tickers), {name: (start, end)}
            )
            cash_returns = None
            if holds_cash:
                cash_returns = attribution_model.get_scenario_cash_returns(
                    prices.reindex(columns=tickers)[CASH_YIELD_TICKER].dropna() / 100,
                    {name: (start, end)},
                )
                if cash_returns.isna().all():
                    logger.warning(
                        "No Treasury bill yield data is available for the %s (%s to %s), so "
                        "the cash, %.4f of the portfolio, is taken to earn nothing.",
                        name,
                        start,
                        end,
                        cash,
                    )
                    cash_returns = cash_returns.fillna(0)
            stress = attribution_model.get_stress_test(
                returns[assets], resolved, cash_returns
            )
            if stress.loc[name, "Coverage"] == 0:
                logger.warning(
                    "No price data is available for the %s (%s to %s): none of the "
                    "assets was listed yet, so its Portfolio Return is empty.",
                    name,
                    start,
                    end,
                )
            elif pd.isna(stress.loc[name, "Portfolio Return"]):
                logger.warning(
                    "Only part of the portfolio has price data for the %s (%s to %s), with "
                    "a net weight of zero or less (short positions without the long ones), "
                    "so its Portfolio Return is empty.",
                    name,
                    start,
                    end,
                )
            row = pd.Series(
                {
                    "Start Date": start,
                    "End Date": end,
                    "Portfolio Return": stress.loc[name, "Portfolio Return"],
                    "Benchmark Return": (
                        returns.loc[name, self._benchmark_name]
                        if self._benchmark_name
                        else np.nan
                    ),
                    "Coverage": stress.loc[name, "Coverage"],
                },
                name=name,
            )
            if cash_returns is not None:
                row["Cash"] = cash_returns[name]
            rows.append(pd.concat([row, returns.loc[name, assets]]))

        table = pd.DataFrame(rows)
        table.index.name = "Scenario"
        numeric = table.columns.drop(["Start Date", "End Date"])
        table[numeric] = table[numeric].astype(float)
        return self._round(table, rounding)

    @staticmethod
    def _get_fund_exposure(weightings: pd.Series, by: str) -> pd.Series:
        """
        The weightings of a fund as numbers, its countries by name, as the countries of
        the stocks are, so that a country a fund gives by its two-letter code is the same
        country: for the assets and for the benchmark they are compared with.
        """
        from financetoolkit.economics.helpers import COUNTRY_CODES  # noqa: PLC0415

        exposure = pd.to_numeric(weightings, errors="coerce").dropna()
        if by != "country" or not exposure.index.isin(list(COUNTRY_CODES)).any():
            return exposure
        return exposure.groupby(
            exposure.index.map(lambda name: COUNTRY_CODES.get(name, name)), sort=False
        ).sum()

    def _get_exposures(
        self,
        assets: list[str],
        by: str,
        alternative: str = "",
        by_profile: list[str] | None = None,
        asked_apart: str | None = None,
    ) -> dict[str, pd.Series]:
        """
        The sector, country or holding exposure of every asset; the alternative is named
        when the company profiles the sectors and countries of stocks come from are missing.
        The assets that have no fund data, and so the sector or country of their company
        profile as a stock has, are added to `by_profile` when it is given. Whether
        `asked_apart` is a fund is left to the caller when it has no sector or country
        weightings, so that a request for it that failed is known to be its own.
        """
        if self._fund_function is None:
            raise InvalidArgumentError(
                "The fund holdings come from the Toolkit. Please use this method from a Toolkit "
                "(toolkit.portfolio), or pass fund_function when creating the "
                "PortfolioConstruction class."
            )

        # The fund data is asked only of the assets the profiles do not mark as stocks, so
        # a stock is not reported as missing fund weightings it never has. Without profiles
        # every asset is asked, as the fund data tells the funds apart, and
        # the stocks among them raise the error of the profiles, which is not retried.
        profile_error = None
        try:
            self._get_profile(alternative)
            known_stocks = self._get_known_stocks(assets)
        except ValueError as error:
            profile_error, known_stocks = error, []
        candidates = [asset for asset in assets if asset not in known_stocks]
        funds = self._fund_function(by, candidates) if candidates else None
        exposures: dict[str, pd.Series] = {}
        stocks = list(known_stocks)
        without_exposure = []

        for asset in candidates:
            if funds is not None and asset in funds.columns:
                exposure = self._get_fund_exposure(funds[asset], by)
                if not exposure.empty:
                    exposures[asset] = exposure
                    continue
            without_exposure.append(asset)

        if by != "holdings" and asked_apart in without_exposure:
            without_exposure.remove(asked_apart)
        if without_exposure and by != "holdings":
            # A fund without weightings of this kind (a gold fund has no countries) is not
            # classified by its profile, which holds where the fund itself is registered or
            # the sector of its manager, so it counts as "Unclassified". Only ETFs and funds
            # have fund information, which an API key gives; the profile marks them as well.
            information = self._fund_function("information", without_exposure)
            # A caller with `by_profile` reports the funds counted by their profile itself.
            marked_funds = (
                self._get_known_funds(assets)
                if by_profile is None and profile_error is None
                else []
            )
            # Only Financial Modeling Prep has countries, and only its information an asset class.
            has_country_source = (
                information is not None and "Asset Class" in information.index
            )
            funds_without = [
                asset
                for asset in without_exposure
                if (information is not None and asset in information.columns)
                or asset in marked_funds
            ]
            if funds_without:
                logger.warning(
                    "No %s weightings data is available for the funds %s%s, so their weight "
                    "counts as Unclassified.",
                    by,
                    ", ".join(funds_without),
                    (
                        " (Financial Modeling Prep has it, with an API key and a plan "
                        "that includes it)"
                        if by == "country" and not has_country_source
                        else ""
                    ),
                )
            without_exposure = [
                asset for asset in without_exposure if asset not in funds_without
            ]
        stocks = [asset for asset in assets if asset in stocks + without_exposure]

        if stocks:
            if by == "holdings":
                for asset in stocks:
                    exposures[asset] = pd.Series({asset: 1.0})
            else:
                if profile_error is not None:
                    raise profile_error
                classification = self._get_classification(
                    stocks,
                    "Sector" if by == "sector" else "Country",
                    alternative,
                )
                for asset, value in classification.dropna().items():
                    exposures[asset] = pd.Series({value: 1.0})
                if by_profile is not None:
                    by_profile.extend(classification.dropna().index)

        return exposures

    @handle_errors
    def get_look_through_exposure(
        self,
        weights: dict[str, float] | None = None,
        by: str = "sector",
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate a portfolio's exposure after looking through its funds.

        A look-through exposure shows what a portfolio really holds once its funds are opened up. It answers how much of
        the portfolio sits in a sector, a country or a single company when the funds in it hold the same names as the
        direct positions, which the weights of the positions alone hide.

        The formula for the look-through exposure is as follows:

        - Exposure_k = sum(i=1..N, w_i * e_{i,k})
        - Active Exposure_k = Exposure_k - Benchmark Exposure_k

        Where $$w_i$$ is the weight of asset i in the portfolio, $$e_{i,k}$$ its exposure to sector, country or holding k
        and N the number of assets. A fund's exposures are its own sector, country or holding weights as Financial
        Modeling Prep publishes them; a stock counts fully towards its own sector, country or itself. Weights that sum to
        less than one leave the rest as a Cash row (negative when the weights sum to more than one, borrowed). The
        benchmark's exposure and the difference, the active exposure, are shown next to it when the benchmark is a fund.

        It shows, for example, that a portfolio of a technology ETF and Apple holds far more Apple and technology than
        either position suggests. A positive active exposure is an overweight against the benchmark, a negative one an
        underweight; their sum over all sectors is zero when both add up to one, and the largest ones are the bets the
        portfolio makes. Read it next to the sector and country weightings of the funds and the active share, which
        measures the overall overlap of the holdings with the benchmark.

        The exposures are only as current as the fund data: funds publish their holdings with a delay, so the
        look-through shows what a fund held then, not now. A fund's sector and country weights follow its provider's
        classification, which may differ from the classification of the stocks held directly, so the same company can
        land in two sectors; a fund that names its sectors as an index provider does (Information Technology,
        Financials, Health Care) is read under the sector names of the stocks' profiles (Technology, Financial
        Services, Healthcare), so each sector has one row. Country exposure follows the country the data assigns to each company, not where it earns
        its revenue, so a European company with most of its sales in the United States counts as European. A fund that
        publishes only its largest holdings leaves the rest out of the holdings view. Derivatives, cash and other
        non-equity positions inside funds may not be in the published weights, so the exposures of a fund need not sum
        to its full weight.

        Also known as: look-through analysis, underlying exposure, X-ray.

        Data source:
        - FinancialModelingPrep, ETF & Fund Holdings (etf/holdings):
          https://site.financialmodelingprep.com/developer/docs/stable/holdings
        - FinancialModelingPrep, ETF Sector Weighting (etf/sector-weightings):
          https://site.financialmodelingprep.com/developer/docs/stable/sector-weighting
        - FinancialModelingPrep, ETF & Fund Country Allocation (etf/country-weightings):
          https://site.financialmodelingprep.com/developer/docs/stable/country-weighting
        - FinancialModelingPrep, ETF & Mutual Fund Information (etf/info):
          https://site.financialmodelingprep.com/developer/docs/stable/information
        - FinancialModelingPrep, Company Profile Data (profile):
          https://site.financialmodelingprep.com/developer/docs/stable/profile-symbol
        - Yahoo Finance, through yfinance, without a key or plan: the profiles, the sector weightings and the ten
          largest holdings of a fund. It has no country weightings.

        Args:
            weights (dict[str, float] | None, optional): The weight per asset; weights that
                sum to less than one hold the rest, 1 - Σw, as a Cash row, negative when
                above one (borrowed). Defaults to None, which uses the latest weights of the
                Portfolio the Toolkit came from, or equal weights.
            by (str, optional): What to look through to. Options are: "sector" (the sectors), "country" (the
                countries), "holdings" (the holdings). Defaults to "sector".
            include_benchmark (bool, optional): Whether to include the benchmark, a fund, as an
                asset as well, looked through as any other fund, with its weight under
                "Benchmark" or its ticker. Without weights it has the weight the Portfolio
                holds it at (none when it does not hold it, which leaves the result as it
                is without the benchmark), or an equal share with the other assets when
                there is no Portfolio. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The Exposure per sector, country or holding, largest first, with
            the Benchmark Exposure and Active Exposure where the benchmark is a fund.

        Notes:
        - Fund holdings lists often show only the largest positions; the rest is reported as
          "Other", for the benchmark as for the assets, and weights of a fund that sum to more
          than one are scaled down. Assets without a known classification are "Unclassified",
          and so is a fund without sector or country weightings (such as a gold fund by
          country): its profile holds where the fund is registered, not what it holds.
        - The fund weightings and holdings are the latest Financial Modeling Prep publishes,
          whatever the Toolkit's dates. Their "Updated At" (see `toolkit.etf.get_holdings`) is
          the date Financial Modeling Prep updated them; the positions themselves can be
          weeks older, and differ in date between funds.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["QQQ", "AAPL", "XLE", "JNJ"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.portfolio.get_look_through_exposure()
        ```

        Which returns:

        | Sector                 |   Exposure |   Benchmark Exposure |   Active Exposure |
        |:-----------------------|-----------:|---------------------:|------------------:|
        | Technology             |     0.3965 |               0.3757 |            0.0208 |
        | Healthcare             |     0.261  |               0.0994 |            0.1616 |
        | Energy                 |     0.2512 |               0.0373 |            0.2139 |
        | Communication Services |     0.029  |               0.0923 |           -0.0633 |
        | Consumer Cyclical      |     0.0263 |               0.0896 |           -0.0633 |
        | Consumer Defensive     |     0.0156 |               0.0495 |           -0.0339 |
        | Industrials            |     0.0144 |               0.0803 |           -0.0659 |
        | Utilities              |     0.0027 |               0.0204 |           -0.0177 |
        | Basic Materials        |     0.0025 |               0.017  |           -0.0145 |
        | Financial Services     |     0.0005 |               0.1208 |           -0.1203 |
        | Cash & Others          |     0.0004 |               0      |            0.0004 |
        | Real Estate            |     0      |               0.0175 |           -0.0175 |
        """
        check_option("by", by, ("sector", "country", "holdings"))
        if not isinstance(include_benchmark, bool | np.bool_):
            # The rounding was the third argument, and a number of decimals given there
            # would include the benchmark instead.
            raise InvalidArgumentError(
                "include_benchmark has to be True or False. It comes before rounding and "
                "show_columns, so give those by name (rounding=2)."
            )

        assets = self._get_assets()
        name = self._benchmark_name
        if include_benchmark:
            if not name:
                raise InvalidArgumentError(
                    "Set benchmark_ticker to include the benchmark as an asset."
                )
            # An asset under its ticker, as the fund data and the weights of a Portfolio
            # have it, so a fund that is held and the benchmark is one asset, not two.
            if name not in assets:
                assets.append(name)
            if weights is not None and BENCHMARK_TICKER in weights:
                if name in weights:
                    raise InvalidArgumentError(
                        f"{name} and {BENCHMARK_TICKER} are the same asset. Give its weight once."
                    )
                weights = weights.copy()
                weights[name] = weights.pop(BENCHMARK_TICKER)
        resolved = self._resolve_weights(weights, assets)
        if include_benchmark and resolved[name] == 0:
            # Without a weight the benchmark adds nothing, so the result is the one
            # without it, whether it is a fund or not.
            include_benchmark = False
            if name not in self._get_assets():
                assets.remove(name)
                resolved = resolved.drop(name)
        exposures = self._get_exposures(
            assets,
            by,
            'look through to the holdings with by="holdings"',
            asked_apart=name if include_benchmark else None,
        )
        looked_through = exposures.get(name) if include_benchmark else None
        if include_benchmark and (
            looked_through is None or looked_through.index.tolist() == [name]
        ):
            # A fund without such weights is an asset as any other. An index or a stock
            # is no fund, and the profile of the benchmark is not loaded. It is asked on
            # its own, once, so that a request that failed is its own and not that of
            # another asset.
            with count_request_failures() as failed_requests:
                information = self._fund_function("information", [name])
            if information is None or name not in information.columns:
                if failed_requests():
                    # A request that failed (a rate limit) says nothing about the fund.
                    raise ValueError(
                        f"The fund data of the benchmark {name} could not be retrieved, "
                        "as a request failed (such as on a rate limit), so it cannot be "
                        "looked through as an asset now; try again later."
                    )
                raise InvalidArgumentError(
                    f"No fund data is available for the benchmark {name}, so it cannot "
                    "be looked through as an asset; set benchmark_ticker to a fund to "
                    "include it."
                )
            if by != "holdings":
                logger.warning(
                    "No %s weightings data is available for %s, so its weight counts "
                    "as Unclassified.",
                    by,
                    name,
                )
        exposure = attribution_model.get_look_through_exposure(
            resolved, exposures
        ).to_frame()
        cash = 1 - float(resolved.sum())
        if abs(cash) > WEIGHT_SUM_TOLERANCE:
            exposure.loc["Cash"] = cash

        if self._benchmark_name and by != "holdings" and self._fund_function:
            weights_benchmark = pd.Series(dtype=float)
            if include_benchmark:
                # Its weights as an asset, which are not asked a second time.
                weights_benchmark = exposures.get(name, weights_benchmark)
            else:
                benchmark = self._fund_function(by, [self._benchmark_name])
                if benchmark is not None and self._benchmark_name in benchmark.columns:
                    weights_benchmark = self._get_fund_exposure(
                        benchmark[self._benchmark_name], by
                    )
            if not weights_benchmark.empty:
                # Spread as the weight of a fund that is held, so a fund against
                # itself has no active exposure.
                weights_benchmark = attribution_model.get_exposure_shares(
                    weights_benchmark
                )
                exposure["Benchmark Exposure"] = weights_benchmark.reindex(
                    exposure.index
                ).fillna(0)
                for missing in weights_benchmark.index.difference(exposure.index):
                    exposure.loc[missing] = [0.0, weights_benchmark[missing]]
                exposure["Active Exposure"] = (
                    exposure["Exposure"] - exposure["Benchmark Exposure"]
                )
                exposure = exposure.sort_values("Exposure", ascending=False)

        return self._round(exposure, rounding)

    @handle_errors
    def get_brinson_attribution(
        self,
        weights: dict[str, float] | None = None,
        period: str | None = None,
        linking: str = "carino",
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the Brinson-Fachler attribution of the portfolio's return over the benchmark,
        by sector, over the Toolkit's date range.

        Performance attribution explains why a portfolio beat or lagged its benchmark. The Brinson-Fachler method
        splits the excess return into three effects per sector:

        - Allocation: the reward for overweighting sectors that beat the benchmark (and
          underweighting those that lagged).
        - Selection: the reward for holding better stocks than the benchmark within a
          sector.
        - Interaction: the combined effect of both decisions.

        Over a longer range the effects of sub-periods (weeks, months, quarters or years) do not simply add up to the
        compounded excess return. Every sub-period therefore gets its own attribution with the weights at its start,
        and the effects are linked into effects over the whole range that add up to the compounded excess return, with
        the linking of Cariño (1999) or Menchero (2000).

        The formula for the Brinson-Fachler attribution is as follows:

        - Allocation_t = (w_{p,t} - w_{b,t}) * (r_{b,t} - B_t)
        - Selection_t = w_{b,t} * (r_{p,t} - r_{b,t})
        - Interaction_t = (w_{p,t} - w_{b,t}) * (r_{p,t} - r_{b,t})

        Where $$w_{p,t}$$ and $$w_{b,t}$$ are the portfolio and benchmark weights of a segment at the start of sub-period
        t, $$r_{p,t}$$ and $$r_{b,t}$$ its portfolio and benchmark returns and $$B_t$$ the benchmark return of the
        sub-period. Without a period the three effects apply once to the whole range.

        The formula for the linking of Cariño (1999) is as follows:

        - Linked Effect = sum(t=1..T, k_t / K * Effect_t)
        - k_t = (ln(1 + R_t) - ln(1 + B_t)) / (R_t - B_t) if R_t != B_t
        - k_t = 1 / (1 + R_t) if R_t = B_t

        Where $$R_t$$ and $$B_t$$ are the portfolio and benchmark returns of sub-period t, R and B those compounded over
        all T sub-periods and K is $$k_t$$ with R and B in place of $$R_t$$ and $$B_t$$.

        The formula for the linking of Menchero (2000) is as follows:

        - Linked Effect = sum(t=1..T, (M + alpha_t) * Effect_t)
        - M = ((R - B) / T) / ((1 + R)^(1 / T) - (1 + B)^(1 / T)) if R != B
        - M = (1 + R)^((T - 1) / T) if R = B
        - alpha_t = (R - B - M * sum(s=1..T, R_s - B_s)) / sum(s=1..T, (R_s - B_s)^2) * (R_t - B_t)

        Read each sector's Allocation and Selection as the two decisions the portfolio made: a positive Allocation means
        the overweights went to sectors that beat the benchmark or the underweights to those that lagged, and a positive
        Selection means its stocks beat the benchmark's within the sector. Interaction is the product of the weight
        difference and the return difference, so it is large only where the portfolio both weighted a sector differently
        and picked stocks differently from the benchmark there.

        For more information, see the following papers:

        - Brinson, G.P. and Fachler, N. (1985). "Measuring Non-US Equity Portfolio
          Performance." The Journal of Portfolio Management, 11(3), 73-76.
        - Brinson, G.P., Hood, L.R. and Beebower, G.L. (1986). "Determinants of Portfolio
          Performance." Financial Analysts Journal, 42(4), 39-44.
        - Cariño, D.R. (1999). "Combining Attribution Effects Over Time." The Journal of
          Performance Measurement, 3(4), 5-14.
        - Menchero, J. (2000). "An Optimized Approach to Linking Attribution Effects Over
          Time." The Journal of Performance Measurement, 5(1), 36-42.
        - Bacon, C. (2004). Practical Portfolio Performance Measurement and Attribution.
          Wiley, pp. 191-196.

        Also known as: BHB attribution, Brinson-Hood-Beebower attribution.

        Args:
            weights (dict[str, float] | None, optional): The weight per asset at the start of
                the date range, scaled to sum to one, as the attribution compares fully
                invested portfolios. Defaults to None, which uses the latest weights of the
                Portfolio the Toolkit came from, or equal weights.
            period (str | None, optional): The sub-periods whose attributions are linked, each ending on the last
                trading day of the calendar period. Options are: "weekly", "monthly", "quarterly", "yearly". Defaults
                to None, which attributes the whole range as one period.
            linking (str, optional): How the effects of the sub-periods are linked when a period is given. Options
                are: "carino" (Cariño, 1999), "menchero" (Menchero, 2000). Defaults to "carino".
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per sector and in total, the Portfolio Weight, Benchmark Weight
            (at the start of the range), Portfolio Return, Benchmark Return (over the whole
            range) and the Allocation, Selection, Interaction and Total Effect, linked over
            the sub-periods when a period is given. The Total row's effects add up to the
            excess return.

        Notes:
        - The benchmark fund's sector weights are its current weights, applied to the whole
          date range, and the sector funds stand in for the benchmark's sectors; for a
          benchmark other than the S&P 500 this is an approximation.
        - A fund's weight is spread over its current sector weightings and every part earns
          the fund's own return, as the return of a fund's sectors separately is not known.
          Assets without a sector are "Unclassified" and compared with the benchmark as a
          whole.
        - A sector whose sector fund has no price within a few trading days of the start of
          the range (XLC starts on 2018-06-19, XLRE on 2015-10-08) has no benchmark return,
          since the fund's return from its first price covers only part of the range. The
          sector keeps its benchmark weight rather than handing it to the other sectors, a
          warning names the fund and its first date, and the benchmark's total return, every
          allocation effect, the sector's selection and interaction effects and the Total
          row's effects are empty. With a period this holds for the sub-periods that start
          before the fund's first price, and as the linking of the effects depends on the
          benchmark return compounded over the whole range, all linked effects are empty. A
          range that starts at the fund's first price can be attributed in full.
        - Cariño's linking scales each sub-period by its logarithmic excess return relative
          to the whole range; Menchero's keeps the scaling as close as possible to one
          factor for every sub-period. Both make the linked effects add up exactly to the
          compounded portfolio return minus the compounded benchmark return.
        - The holdings are bought at the start and held without rebalancing, so the portfolio's weights drift with
          the returns of its assets; the benchmark's sector weights drift with the returns of the sector funds in the
          same way. The compounded returns of the sub-periods therefore equal the returns of the attribution without
          a period, and only the effects differ: they reflect the weights held in each sub-period rather than those
          at the start.
        - The portfolio's sector returns come from its holdings (buy and hold from the start date). A stock counts
          towards its own sector and a fund is looked through to its sector weightings, as in
          `get_look_through_exposure`, so that QQQ counts as mostly Technology rather than as the sector of its issuer.
          The benchmark's sector weights come from the benchmark fund and its sector returns from the Select Sector
          SPDR funds (XLK, XLF, XLV, ...), which track the sectors of the S&P 500. A fund that names its sectors as
          an index provider does (Information Technology, Financials, Health Care) is read under the sector names of
          the stocks' profiles (Technology, Financial Services, Healthcare). Benchmark sectors without a sector fund,
          such as cash, are left out and the other sectors scaled up to one; a warning says so when they hold more
          than 1% of the benchmark fund.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "JNJ", "XOM", "JPM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-01-01",
            end_date="2025-12-31",
        )

        toolkit.portfolio.get_brinson_attribution()
        ```

        Which returns:

        | Sector                 |   Portfolio Weight |   Benchmark Weight |   Portfolio Return |   Benchmark Return |   Allocation Effect |   Selection Effect |   Interaction Effect |   Total Effect |
        |:-----------------------|-------------------:|-------------------:|-------------------:|-------------------:|--------------------:|-------------------:|---------------------:|---------------:|
        | Basic Materials        |                0   |             0.017  |                    |             0.1115 |              0.0012 |             0      |              -0      |         0.0012 |
        | Communication Services |                0   |             0.0923 |                    |             0.2249 |             -0.0042 |             0      |              -0      |        -0.0042 |
        | Consumer Cyclical      |                0   |             0.0896 |                    |             0.0881 |              0.0082 |             0      |              -0      |         0.0082 |
        | Consumer Defensive     |                0   |             0.0495 |                    |             0.0183 |              0.008  |             0      |              -0      |         0.008  |
        | Energy                 |                0.2 |             0.0373 |             0.1625 |             0.0661 |             -0.0185 |             0.0036 |               0.0157 |         0.0008 |
        | Financial Services     |                0.2 |             0.1208 |             0.371  |             0.152  |             -0.0022 |             0.0265 |               0.0173 |         0.0416 |
        | Healthcare             |                0.2 |             0.0994 |             0.4809 |             0.1447 |             -0.0035 |             0.0334 |               0.0338 |         0.0637 |
        | Industrials            |                0   |             0.0803 |                    |             0.1976 |             -0.0014 |             0      |              -0      |        -0.0014 |
        | Real Estate            |                0   |             0.0175 |                    |             0.036  |              0.0025 |             0      |              -0      |         0.0025 |
        | Technology             |                0.4 |             0.3758 |             0.1419 |             0.2489 |              0.0017 |            -0.0402 |              -0.0026 |        -0.0411 |
        | Utilities              |                0   |             0.0204 |                    |             0.1511 |              0.0006 |             0      |              -0      |         0.0006 |
        | Total                  |                1   |             1      |             0.2596 |             0.1798 |             -0.0077 |             0.0233 |               0.0642 |         0.0798 |
        """
        if period is not None and period not in SUB_PERIODS:
            raise InvalidArgumentError(
                f"period must be {', '.join(SUB_PERIODS)}, not {period!r}. Please pass one of "
                "these as period, or leave it out to attribute the whole range as one period."
            )
        check_option("linking", linking, attribution_model.LINKING_METHODS)
        if not self._benchmark_name or self._fund_function is None:
            raise InvalidArgumentError(
                "The attribution needs a benchmark fund, e.g. SPY."
            )

        resolved = self._resolve_weights(weights, self._get_assets(), cash=False)
        # Only the assets held take part: one without weight adds no sector slice, and its
        # missing start price is no reason to leave out others.
        resolved = resolved[resolved != 0]
        assets = resolved.index.tolist()
        self._check_currencies(assets)

        # Historical data supplied to the Toolkit can reach beyond its date range. In the
        # currency of a Toolkit the assets are valued as their sector funds are, at the
        # exchange rate of each date: at the rate of an asset's last trading day, a range
        # that ends on its holiday would count a day of the rate as selection.
        prices = (
            (
                self._valuation_function()
                if self._valuation_function
                else self._historical_data["daily"]["Adj Close"]
            )[assets]
            .loc[self._start_date : self._end_date]
            .dropna(how="all")
        )

        # Each asset starts at its first price within a few trading days, so a holding
        # whose exchange is closed on the first day (a local holiday) still counts. An
        # asset without a price by then would be measured over a shorter span than the
        # benchmark sectors, or not at all (a NaN return that the sector sums would count
        # as 0%), so it is left out and the other weights are scaled back up to one.
        start_prices = prices.bfill(limit=START_PRICE_TOLERANCE_DAYS).iloc[0]
        unpriced = [asset for asset in assets if pd.isna(start_prices[asset])]
        if unpriced:
            if len(unpriced) == len(assets):
                raise ValueError(
                    "None of the assets has a price at the start of the range."
                )
            logger.warning(
                "No price data is available for %s at the start of the range, so the "
                "attribution leaves them out and scales the other weights up.",
                ", ".join(unpriced),
            )
            assets = [asset for asset in assets if asset not in unpriced]
            if resolved[assets].sum() <= 0:
                raise ValueError("The assets with a price at the start have no weight.")
            resolved = resolved[assets] / resolved[assets].sum()
            prices = prices[assets]
            start_prices = start_prices[assets]

        asset_returns = prices.ffill().iloc[-1] / start_prices - 1

        # Every asset as one or more sector slices: a stock in its own sector, a fund spread
        # over its sector weightings, each slice earning the asset's return.
        exposures = self._get_exposures(assets, "sector")
        slices = []
        for asset in assets:
            exposure = exposures.get(asset, pd.Series(dtype=float))
            exposure = exposure[exposure > 0]
            if exposure.empty:
                exposure = pd.Series({"Unclassified": 1.0})
            for sector, share in (exposure / exposure.sum()).items():
                slices.append(
                    (sector, asset, resolved[asset] * share, asset_returns[asset])
                )
        slices = pd.DataFrame(slices, columns=["Sector", "Asset", "Weight", "Return"])

        portfolio_weights = slices.groupby("Sector")["Weight"].sum()
        portfolio_returns = (slices["Weight"] * slices["Return"]).groupby(
            slices["Sector"]
        ).sum() / portfolio_weights.replace(0, np.nan)

        benchmark = self._fund_function("sector", [self._benchmark_name])
        if benchmark is None or self._benchmark_name not in benchmark.columns:
            raise ValueError(
                f"No sector weights are available for the benchmark {self._benchmark_name}."
            )
        benchmark_weights = pd.to_numeric(
            benchmark[self._benchmark_name], errors="coerce"
        ).dropna()

        dates = pd.to_datetime(prices.index.astype(str))
        sector_tickers = {
            sector: ticker
            for sector, ticker in attribution_model.SECTOR_ETFS.items()
            if sector in benchmark_weights.index or sector in portfolio_weights.index
        }
        sector_prices = self._get_prices(
            list(sector_tickers.values()),
            dates.min().strftime("%Y-%m-%d"),
            dates.max().strftime("%Y-%m-%d"),
        )
        funds = sector_prices.reindex(columns=list(sector_tickers.values())).set_axis(
            pd.to_datetime(sector_prices.index.astype(str))
        )
        funds.columns = list(sector_tickers)
        funds = funds.loc[dates.min() : dates.max()]
        # A sector fund stands in for its sector only from its first price, which may come
        # a few trading days after the first day, as for the assets. Before that the
        # sector's benchmark return is unknown rather than the return from the fund's
        # first price, and the sector keeps its benchmark weight instead of handing it to
        # the other sectors.
        first_dates = funds.notna().idxmax().where(funds.notna().any())
        covered = first_dates.notna() & (
            first_dates <= dates[min(START_PRICE_TOLERANCE_DAYS, len(dates) - 1)]
        )
        fund_start_prices = funds.bfill().iloc[0].where(covered)
        benchmark_returns = funds.ffill().iloc[-1] / fund_start_prices - 1
        late_funds = [
            f"{sector} ({sector_tickers[sector]}, "
            + (
                f"first price on {first_dates[sector]:%Y-%m-%d})"
                if pd.notna(first_dates[sector])
                else "no prices in the range)"
            )
            for sector in funds.columns
            if not covered[sector] and sector in benchmark_weights.index
        ]
        if late_funds:
            logger.warning(
                "No price at the start of the range (%s) for the sector fund of %s. The "
                "benchmark return of the sector is unknown %s, so it keeps its benchmark "
                "weight and the benchmark's total return and the effects that depend on it "
                "are empty. A range from the fund's first price onwards can be attributed.",
                dates.min().strftime("%Y-%m-%d"),
                ", ".join(late_funds),
                (
                    "in the sub-periods before the fund's first price"
                    if period
                    else "over the range"
                ),
            )
        # Portfolio sectors outside the sector funds (e.g. "Unclassified") are compared
        # with the benchmark as a whole, and so are the benchmark's own sectors without a
        # sector fund, such as cash.
        without_fund = benchmark_weights[
            ~benchmark_weights.index.isin(benchmark_returns.index)
            & (benchmark_weights > 0)
        ]
        # A sector name outside SECTOR_NAMES would otherwise quietly leave a large part of
        # the benchmark out; cash and other small leftovers are not worth a warning.
        if without_fund.sum() > BENCHMARK_COVERAGE_TOLERANCE * benchmark_weights.sum():
            logger.warning(
                "No sector fund data is available for the benchmark's sectors %s (%.1f%% of "
                "%s), so the attribution leaves them out and scales its other sectors up "
                "to one.",
                ", ".join(without_fund.index.astype(str)),
                100 * without_fund.sum() / benchmark_weights.sum(),
                self._benchmark_name,
            )
        benchmark_weights = benchmark_weights[
            benchmark_weights.index.isin(benchmark_returns.index)
        ]

        if period is None:
            table = attribution_model.get_brinson_fachler_attribution(
                portfolio_weights,
                portfolio_returns,
                benchmark_weights,
                benchmark_returns,
            )
        else:
            # The sub-periods run from the first day (or the last trading day of the
            # previous calendar period) to the last trading day of each calendar period.
            positions = pd.Series(np.arange(len(dates)), index=dates)
            ends = positions.groupby(dates.to_period(SUB_PERIODS[period])).max()
            boundaries = dates[[0, *ends[ends > 0]]]

            # Buy and hold: each sector slice grows with its asset from the start, before
            # its first price at the start price, so the weights at every boundary are the
            # drifted ones and the sub-period returns compound to the whole-range returns.
            asset_growth = (
                prices.ffill().fillna(start_prices).set_axis(dates).loc[boundaries]
                / start_prices
            )
            slice_values = (
                asset_growth[slices["Asset"]].to_numpy() * slices["Weight"].to_numpy()
            )
            sector_values = (
                pd.DataFrame(slice_values, index=boundaries, columns=slices["Sector"])
                .T.groupby(level=0)
                .sum()
                .T
            )

            # A sector fund has a return in the sub-periods it has prices for from start
            # to end, the first one starting at its first price within a few trading days
            # as without a period. Its weight drifts with the fund and is held at its start
            # value before the fund's first price, as the sector's return there is unknown.
            fund_prices = (
                funds.reindex(funds.index.union(boundaries)).ffill().loc[boundaries]
            )
            fund_prices.iloc[0] = fund_start_prices
            weight_prices = fund_prices.bfill().fillna(1.0)
            benchmark_values = (
                weight_prices / weight_prices.iloc[0] * benchmark_weights
            ).dropna(axis=1, how="all")

            # Every sub-period is named after its last day and starts with the values at
            # the previous boundary; a sector without value has no return.
            starts, sub_periods = boundaries[:-1], boundaries[1:]
            portfolio_values = sector_values.loc[starts].set_axis(sub_periods)
            benchmark_values = benchmark_values.loc[starts].set_axis(sub_periods)
            table = attribution_model.get_linked_brinson_fachler_attribution(
                portfolio_values,
                sector_values.loc[sub_periods].div(portfolio_values.replace(0, np.nan))
                - 1,
                benchmark_values,
                fund_prices.loc[sub_periods]
                / fund_prices.loc[starts].set_axis(sub_periods)
                - 1,
                linking,
            )
        table.index.name = "Sector"
        return self._round(table, rounding)

    @handle_errors
    def get_factor_attribution(
        self,
        weights: dict[str, float] | None = None,
        selection: str = "ols",
        factors: pd.DataFrame | None = None,
        region: str = "United States",
        period: str = "daily",
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Attribute the return of a portfolio in every period to factors, by default the five
        factors of Fama and French (market, size, value, profitability and investment).

        Factor attribution explains a portfolio's return by the factors it is exposed to, such as the market, size and
        value. It shows the part of the return each factor explains and the specific return that is left, which is the
        part the factors cannot account for: the result of picking assets rather than of tilting towards factors. The
        portfolio's exposure to a factor is the weighted sum of its assets' loadings on it.

        The formula for the factor attribution is as follows:

        - Exposure_{f,t} = sum(i=1..N, w_{i,t} * beta_{i,f})
        - Contribution_{f,t} = Exposure_{f,t} * Factor Return_{f,t}
        - Common Return_t = sum(f=1..K, Contribution_{f,t})
        - Specific Return_t = Total Return_t - Common Return_t
        - Tilt Return_t = sum(f=1..K, Average Exposure_f * Factor Return_{f,t})
        - Timing Return_t = Common Return_t - Tilt Return_t

        Where $$w_{i,t}$$ is the weight of each of the N assets in period t, $$beta_{i,f}$$ its loading on each of the K
        factors f and $$Average Exposure_f$$ the average exposure over the periods. The Specific Return holds the alphas
        of the assets (and the risk free rate, as the Fama and French factors are excess returns) and their residual
        returns. The Tilt Return is what the average exposure earned and the Timing Return what moving the exposures
        around it added, which is zero for weights that stay the same.

        Read the Common Return against the Specific Return to see how much of the result the factors explain, a large
        Specific Return meaning the assets' own returns drove it. Read the Tilt Return against the Timing Return to see
        whether the average exposures or their changes earned the common part.

        For more information, see the following sources:

        - Grinold, R. C. and Kahn, R. N. (2000). "Active Portfolio Management." 2nd
          edition, McGraw-Hill, chapter 17.
        - Fama, E. F. and French, K. R. (2015). "A Five-Factor Asset Pricing Model."
          Journal of Financial Economics, 116(1), 1-22.

        Also known as: factor return attribution, returns-based attribution.

        Referenced against:
        - empyrical, perf_attrib: https://github.com/stefan-jansen/empyrical-reloaded/blob/0.7.3/src/empyrical/perf_attrib.py#L5

        Shares similar logic:
        - empyrical, compute_exposures: https://github.com/stefan-jansen/empyrical-reloaded/blob/0.7.3/src/empyrical/perf_attrib.py#L139
        - pyfolio, perf_attrib: https://github.com/stefan-jansen/pyfolio-reloaded/blob/0.9.9/src/pyfolio/perf_attrib.py#L29

        Args:
            weights (dict[str, float] | None, optional): The weight per asset; weights that sum to less than one hold the rest, 1 - Σw, as cash at the risk
                free rate, and weights above one borrow the difference at it
                (no factor loading, so its return is part of the Specific Return). Defaults
                to None, which uses the weights of the Portfolio the Toolkit came from over
                time, or equal weights.
            selection (str, optional): How the loadings are estimated (see get_factor_loadings). Options are: "ols"
                (every factor), "forward" (forward selection), "backward" (backward selection), "pcr" (principal
                components regression). Defaults to "ols".
            factors (pd.DataFrame | None, optional): The factor returns, one column per
                factor, at the frequency of the period. Defaults to None, the Fama and
                French five factors of the region.
            region (str, optional): The region of the Fama and French factors. Options are: "United States",
                "Developed", "Developed ex US", "Europe", "Japan", "Asia Pacific ex Japan", "North America".
                Defaults to "United States".
            period (str, optional): The frequency of the returns. Options are: "daily" (daily returns), "weekly"
                (weekly returns), "monthly" (monthly returns), "quarterly" (quarterly returns), "yearly" (yearly
                returns). Defaults to "daily".
            include_benchmark (bool, optional): Whether to include the benchmark as an
                asset. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per period the contribution of every factor and the Common,
            Specific, Total, Tilt and Timing Return, on the periods in which the assets and
            the factors all have a return.

        Notes:
        - The loadings are estimated on the whole period, so the attribution of an early
          period uses information from later ones; it explains the past, it does not
          forecast.
        - The loadings of the assets on the factors come from a regression over the whole period (see
          `get_factor_loadings`).
        - The weights are those of the Portfolio the Toolkit came from at the end of the period before, or, when
          weights are given (or there is no Portfolio), those weights restored every period.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "JNJ", "XOM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.portfolio.get_factor_attribution(
            weights={"AAPL": 0.4, "MSFT": 0.3, "JNJ": 0.2, "XOM": 0.1}, period="monthly"
        ).tail(4).T
        ```

        Which returns:

        |                 |   2025-09 |   2025-10 |   2025-11 |   2025-12 |
        |:----------------|----------:|----------:|----------:|----------:|
        | Mkt-RF          |    0.0297 |    0.017  |   -0.0012 |   -0.003  |
        | SMB             |    0.0043 |    0.0028 |   -0.0033 |    0.0004 |
        | HML             |    0.0019 |    0.0058 |   -0.0068 |   -0.0042 |
        | RMW             |   -0.005  |   -0.013  |    0.0032 |    0.0006 |
        | CMA             |   -0.003  |   -0.0055 |    0.0008 |    0.0005 |
        | Common Return   |    0.0278 |    0.0071 |   -0.0072 |   -0.0058 |
        | Specific Return |    0.0256 |    0.0227 |    0.0284 |   -0.0055 |
        | Total Return    |    0.0534 |    0.0298 |    0.0213 |   -0.0113 |
        | Tilt Return     |    0.0278 |    0.0071 |   -0.0072 |   -0.0058 |
        | Timing Return   |    0      |    0      |    0      |    0      |
        """
        if weights is None and self._portfolio_weights:
            assets = self._get_loaded_assets(period, include_benchmark)
        else:
            assets = self._get_held_weights(
                weights, period, include_benchmark
            ).index.tolist()
        returns, factor_returns = self._align_factors(
            self._get_returns(period, include_benchmark, assets),
            self._get_factor_returns(period, factors, region),
        )
        loadings = estimation_model.get_factor_loadings(
            returns, factor_returns, selection
        ).drop(columns="Intercept")
        held = self._get_weights_over_time(weights, period, assets, returns.index)
        cash = 1 - held.sum(axis=1)
        if weights is not None and (cash.abs() > WEIGHT_SUM_TOLERANCE).any():
            # Cash earns the risk free rate, which no factor loading explains, so it is part
            # of the Specific Return (or, borrowed, costs it).
            returns = returns.assign(
                Cash=self._get_risk_free_rate(period, returns.index)
                / self._get_periods_per_year(period, returns.index)
            )
            held = held.assign(Cash=cash)
        table = attribution_model.get_factor_attribution(
            returns, held, loadings, factor_returns
        )
        table.index.name = "Date"
        return self._round(table, rounding)
