"""Valuation Models Module"""

__docformat__ = "google"

from datetime import datetime
from functools import cache, partial
from typing import Literal

import numpy as np
import pandas as pd
import requests

from financetoolkit.economics.sources import bis_model
from financetoolkit.helpers import (
    calculate_each,
    calendar_periods,
    check_trailing,
    consensus_estimates,
    get_reporting_spans,
    leading_sum,
    require_input,
    slice_periods,
    trailing_mean,
    trailing_sum,
)
from financetoolkit.models import helpers
from financetoolkit.models.distress import credit_model
from financetoolkit.models.profitability import growth_model
from financetoolkit.models.valuation import (
    cfroi_model,
    damodaran_model,
    earnings_model,
    easton_model,
    enterprise_model,
    eva_model,
    intrinsic_model,
    peers_model,
    wacc_model,
)
from financetoolkit.performance import performance_model
from financetoolkit.performance.performance_model import get_beta
from financetoolkit.ratios import valuation_model
from financetoolkit.utilities.dataframe_model import concat_frames, filter_shown_columns
from financetoolkit.utilities.error_model import (
    InvalidArgumentError,
    check_option,
    handle_errors,
    validate_window,
)
from financetoolkit.utilities.logger_model import QUALIFIES_ANSWER, get_logger
from financetoolkit.utilities.sources_model import track_sources
from financetoolkit.utilities.statistics_model import (
    apply_rounding,
    calculate_growth,
    calculate_standardization,
    finalize_dataset,
    shift_periods,
    warn_about_short_histories,
)
from financetoolkit.utilities.transform_model import (
    transform_result,
    transform_time_series,
)

# ruff: noqa: E501

logger = get_logger()

# Why a dividend discount model without a high growth rate has no value: the default rate is
# the company's own dividend growth, which takes dividends in more than one year.
DIVIDEND_GROWTH_MISSING = (
    "No dividend growth for %s, the default high growth rate: it takes Dividends per Share "
    "in more than one year of the date range, so pass an earlier start_date or set "
    "high_growth_rate."
)

# The growth rate a company keeps forever when none is given: about the long-run expected
# inflation in the United States, and below the risk-free rate, which Damodaran (Investment
# Valuation, chapter 12) sets as the upper limit of a stable growth rate. The reverse DCF and
# the Monte Carlo valuation use it as their default perpetual growth rate as well.
LONG_RUN_GROWTH_RATE = 0.025

# The highest growth rate in Graham's table of the multiples his growth formula gives (The
# Intelligent Investor, chapter 11), the limit of the growth rate the formula takes by default.
GRAHAM_MAXIMUM_GROWTH_RATE = 0.20

# The number of days the consumer price index of a month may lie before a fiscal period end, so
# a period that ends after the latest published month uses that month.
PRICE_LEVEL_TOLERANCE_DAYS = 400


@check_trailing
@filter_shown_columns
@track_sources
class ValuationModels:
    """
    Valuation models: intrinsic value, discounted cash flows, dividend discount models, the cost of capital, economic value added and peer comparison.
    """

    @handle_errors
    def get_enterprise_value_breakdown(
        self,
        diluted: bool = True,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the Enterprise Value (EV) breakdown, providing a detailed view of its components.

        The Enterprise Value (EV) is the value of a company's operations to all of its capital providers: the
        market value of its shares plus its debt, preferred equity and minority interest, less the cash and
        marketable securities it holds. The breakdown shows each of these components for every quarter or year:

            - Share Price: The market price per share of the company's stock.
            - Market Capitalization (Market Cap): The total value of a company's outstanding common shares,
            i.e. the share price multiplied by the shares outstanding. Preferred shares are excluded here and
            enter as their own component below, so that they are counted once rather than twice.
            - Debt: The sum of long-term and short-term debt on the company's balance sheet.
            - Preferred Equity: The value of preferred shares, if applicable.
            - Minority Interest: The share of outside shareholders in the equity of subsidiaries the company
            controls (usually owns more than 50% of) and consolidates in full.
            - Cash and Cash Equivalents: The cash and the investments that are readily convertible to cash
            within three months, such as money market funds and Treasury bills.
            - Short Term Investments: The marketable securities that are not cash equivalents.

        Cash and marketable securities are deducted together, as Damodaran does.

        The formula for the Enterprise Value breakdown is as follows:

            - Market Capitalization = Share Price * Weighted Average Shares Diluted
            - Enterprise Value = Market Capitalization + Total Debt + Preferred Equity + Minority Interest -
              Cash and Cash Equivalents - Short Term Investments

        A higher enterprise value than market capitalization means the company carries more debt, preferred equity and
        minority interest than the cash and marketable securities it holds, so the value of its operations is above the
        value of its shares. A lower one means net cash. Compare enterprise value with market capitalization to see how
        much debt, preferred equity and minority interest add to the price of the company, since an enterprise value
        multiple counts those claims as well. The value can turn negative when the cash and investments exceed the
        market value of the shares plus the debt, preferred equity and minority interest.

        Also known as: EV breakdown, enterprise value components, EV bridge.

        For more information, see the following sources:

        - Damodaran, A. (2012). "Investment Valuation." Wiley, 3rd edition, chapter 18 (earnings multiples).
        - Damodaran, A. "Variables used in Datasets", the definitions of his data sets:
          https://pages.stern.nyu.edu/~adamodar/New_Home_Page/datafile/variable.htm

        Args:
            diluted (bool, optional): Whether to use diluted shares in the calculation. Defaults to True.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the values. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: DataFrame containing the Enterprise Value breakdown, including the calculated components.

        Notes:
        - The Enterprise Value is the same as `toolkit.ratios.get_enterprise_value` returns.
        - The share price is the traded close at the end of each quarter or year, and the shares
          are the Weighted Average Shares without dilution when diluted is False.
        - The breakdown is a DataFrame for each company and can show growth values as well.
        - All the inputs must be in the same currency and unit for accurate calculations.
        - The Enterprise Value is an important metric used for valuation and investment analysis.
        It represents the cost of acquiring the entire business: the equity is bought at its market
        value, the debt (and any preferred equity and minority interest) is assumed, and the acquired
        cash reduces the effective price, which is why cash is subtracted rather than added.
        - Enterprise Value only turns negative
        when a company's cash exceeds its market capitalization plus its debt, which is a sign of a
        cash-rich balance sheet priced below its net cash — not of financial distress. A distressed,
        heavily indebted company shows the opposite: an Enterprise Value far above its market
        capitalization.
        - Understanding the Enterprise Value breakdown can provide insights into the sources of a
        company's value and potential risks.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["F"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_enterprise_value_breakdown().loc[
            ["Market Capitalization", "Total Debt", "Cash and Cash Equivalents", "Enterprise Value"]
        ]
        ```

        Which returns:

        |                           |        2021 |        2022 |        2023 |        2024 |        2025 |
        |:--------------------------|------------:|------------:|------------:|------------:|------------:|
        | Market Capitalization     | 8.37862e+10 | 4.66828e+10 | 4.92598e+10 | 3.98079e+10 | 5.22045e+10 |
        | Total Debt                | 1.39485e+11 | 1.40474e+11 | 1.51107e+11 | 1.60862e+11 | 1.67573e+11 |
        | Cash and Cash Equivalents | 2.054e+10   | 2.5134e+10  | 2.4862e+10  | 2.2935e+10  | 2.3356e+10  |
        | Enterprise Value          | 1.73781e+11 | 1.43012e+11 | 1.60221e+11 | 1.62345e+11 | 1.81318e+11 |
        """
        average_shares = self._income_statement.loc[
            :,
            "Weighted Average Shares Diluted" if diluted else "Weighted Average Shares",
            :,
        ]

        share_prices = self._period_prices()

        enterprise_value_breakdown = enterprise_model.get_enterprise_value_breakdown(
            share_price=share_prices,
            shares_outstanding=average_shares,
            total_debt=self._balance_sheet_statement.loc[:, "Total Debt", :],
            minority_interest=self._balance_sheet_statement.loc[
                :, "Minority Interest", :
            ],
            preferred_equity=self._balance_sheet_statement.loc[:, "Preferred Stock", :],
            cash_and_cash_equivalents=self._balance_sheet_statement.loc[
                :, "Cash and Cash Equivalents", :
            ],
            short_term_investments=(
                self._balance_sheet_statement.loc[:, "Short Term Investments", :]
                if "Short Term Investments"
                in self._balance_sheet_statement.index.get_level_values(1)
                else None
            ),
        )

        # The steps run before the growth, as in every other method.
        if transform:
            enterprise_value_breakdown = apply_rounding(
                transform_time_series(enterprise_value_breakdown, transform),
                rounding if rounding is not None else self._rounding,
            )

        if growth:
            enterprise_value_breakdown = calculate_growth(
                dataset=enterprise_value_breakdown,
                lag=lag,
                rounding=rounding if rounding is not None else self._rounding,
            )
        else:
            enterprise_value_breakdown = apply_rounding(
                enterprise_value_breakdown,
                rounding if rounding is not None else self._rounding,
            )

        if standardize:
            enterprise_value_breakdown = calculate_standardization(
                dataset=slice_periods(
                    enterprise_value_breakdown, self._start_date, self._end_date
                ),
                rounding=rounding if rounding is not None else self._rounding,
                axis="columns",
            )

        if len(self._tickers) == 1:
            enterprise_value_breakdown = enterprise_value_breakdown.droplevel(level=0)

        return slice_periods(
            enterprise_value_breakdown, self._start_date, self._end_date
        )

    @handle_errors
    def get_tobins_q_ratio(
        self,
        diluted: bool = True,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate Tobin's Q Ratio, a valuation metric developed by economist James Tobin that
        compares the market value of a company to the cost of replacing its assets.

        Tobin's Q, developed by the economist James Tobin, compares the market value of a company with the
        cost of replacing its assets. The market value is that of the equity plus the liabilities, and the
        total assets stand in for the replacement cost.

        The formula for Tobin's Q Ratio is as follows:

            - Market Value of Equity = Share Price * Total Shares Outstanding
            - Tobin Q Ratio = (Market Value of Equity + Total Liabilities) / Total Assets

        Tobin's Q Ratio can be interpreted as follows:

            - A Q ratio greater than 1 indicates that the market values the company above the
            cost of replacing its assets, which can reflect growth expectations, unrecognized
            intangible value, or overvaluation.
            - A Q ratio less than 1 indicates that the market values the company below the
            cost of replacing its assets, which can reflect undervaluation or declining growth
            prospects.

        Because the book value of assets leaves out most intangibles (brands, software, research),
        companies built on them show a Q far above 1 without being overvalued in Tobin's sense, so the
        ratio is most informative within an industry and over time. In macroeconomics the aggregate Q of
        the corporate sector is read as a signal for investment: a Q above 1 makes new capital worth more
        than it costs.

        Also known as: Tobin's Q, Q ratio.

        Args:
            diluted (bool, optional): Whether to use diluted shares in the calculation. Defaults to True.
            rounding (int, optional): The number of decimals to round the results to. Defaults to None.
            growth (bool, optional): Whether to calculate the growth of the values. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: DataFrame containing the Market Value of Equity, Total Liabilities,
            Total Assets and Tobin's Q Ratio.

        Notes:
        - This implementation approximates the market value of debt with the book value of
        Total Liabilities, and the replacement cost of assets with the book value of Total
        Assets, consistent with the simplifications used in the Weighted Average Cost of
        Capital calculation elsewhere in this module.
        - The market value of equity (the share price at the end of the fiscal period times the
        period's weighted average shares) and the balances are taken at the end of the period,
        the same date, on yearly and quarterly data alike.

        References:
        - Tobin, James. "A General Equilibrium Approach to Monetary Theory." Journal of Money,
        Credit and Banking, Vol. 1, No. 1, 1969, pp. 15-29.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["INTC", "QCOM", "TXN"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_tobins_q_ratio().xs("Tobin's Q Ratio", level=1)
        ```

        Which returns:

        |      |   2021 |   2022 |   2023 |   2024 |   2025 |
        |:-----|-------:|-------:|-------:|-------:|-------:|
        | INTC | 1.6797 | 1.0312 | 1.5308 | 0.9076 | 1.178  |
        | QCOM | 4.3523 | 3.2533 | 3.0273 | 4.0076 | 4.3057 |
        | TXN  | 7.6086 | 6.0875 | 5.3046 | 5.3769 | 5.1094 |
        """
        tobins_q_ratio = {}

        average_shares = self._income_statement.loc[
            :,
            "Weighted Average Shares Diluted" if diluted else "Weighted Average Shares",
            :,
        ]

        share_prices = self._period_prices()

        # The market value and the balances are taken at the end of the period, the same date.
        total_liabilities = self._balance_sheet_statement.loc[:, "Total Liabilities", :]
        total_assets = self._balance_sheet_statement.loc[:, "Total Assets", :]

        market_cap = valuation_model.get_market_cap(
            share_price=share_prices,
            total_shares_outstanding=average_shares,
        )

        tobins_q_ratio["Market Value of Equity"] = market_cap
        tobins_q_ratio["Total Liabilities"] = total_liabilities
        tobins_q_ratio["Total Assets"] = total_assets
        tobins_q_ratio["Tobin's Q Ratio"] = enterprise_model.get_tobins_q_ratio(
            market_value_of_equity=market_cap,
            total_liabilities=total_liabilities,
            total_assets=total_assets,
        )

        return self._finalize_components(
            tobins_q_ratio,
            rounding,
            growth,
            lag,
            standardize,
            transform=transform,
        )

    @handle_errors
    def _capital_asset_pricing_inputs(
        self,
        risk_free_rate: pd.Series,
        benchmark_returns: pd.Series,
        market_risk_premium: float | None,
        trailing: int | None = None,
    ) -> tuple[pd.Series, pd.Series | pd.DataFrame]:
        """
        The risk-free rate and the expected market return for the Cost of Equity, over the
        span of the flows it is compared with. The market return is the risk-free rate plus
        the market risk premium:

        - `market_risk_premium` when it is given, for every company.
        - Otherwise the equity risk premium of each company's country (Damodaran's Total
          Equity Risk Premium), a forward-looking premium of a
          few percent. The source keeps no history, so every period uses today's premium,
          also periods long past: a backtest sees the country risk known today.
        - For a company whose country premium is not available (a fund, or a country the
          table does not cover), the benchmark's average return above the risk-free
          rate over the periods of its own statements, so it does not change with the
          periods other tickers report. A short or strong sample makes this premium
          large: over 2022-2026 the S&P 500's was about 15% a year.

        With quarterly data the annual yield and premium are divided by four, matching the
        quarterly returns and costs of debt. With `trailing` set, the flows (Net Income,
        Interest Expense, NOPAT) are sums over that many periods, so the rates are the
        per-period rates times `trailing`: with quarterly data and a trailing 4 quarters,
        the annual rates that belong to trailing twelve month flows.

        Args:
            risk_free_rate (pd.Series): The annual risk-free yield per period.
            benchmark_returns (pd.Series): The benchmark's return per period.
            market_risk_premium (float | None): An annual premium to use instead.
            trailing (int | None, optional): The number of periods the flows are summed
                over. The window counts calendar periods, so a period without a report makes
                it NaN. Defaults to None, which is a single period.

        Returns:
            tuple[pd.Series, pd.Series | pd.DataFrame]: The risk-free rate and the expected
            market return, both over the span of the flows. The market return has a column
            per ticker when the premium differs per company.
        """
        periods_per_year = 4 if self._quarterly else 1
        span = trailing or 1

        if self._quarterly and span == 1:
            # The flows of a column cover the time since the previous report, which for a company that
            # reports less often than every quarter (half-yearly, or irregularly) is longer than the quarter
            # of the rates. The statements hold no flows of a single quarter, so this is said, not adjusted.
            reporting_spans = get_reporting_spans(self._cash_flow_statement).median(
                axis=1
            )
            if not (longer := reporting_spans[reporting_spans > 1]).empty:
                logger.warning(
                    "The quarterly statements of %s cover more than a quarter per column, so their Interest "
                    "Expense and Cost of Debt span that time while the Cost of Equity is a quarter's: the "
                    "quarterly WACC sets the one against the other. Use yearly data for these companies.",
                    ", ".join(
                        f"{ticker} ({3 * typical:g} months)"
                        for ticker, typical in longer.items()
                    ),
                )

        risk_free_rate = risk_free_rate / periods_per_year
        # Scaled after the premium is averaged, which compares per-period benchmark returns with the per-period rate.  # noqa: E501
        risk_free_span = risk_free_rate * span

        if market_risk_premium is not None:
            return (
                risk_free_span,
                risk_free_span + market_risk_premium / periods_per_year * span,
            )

        excess_returns = benchmark_returns - risk_free_rate
        # Averaged over each company's own statement periods: a fiscal year another ticker has already reported adds a period that would change this company's premium.  # noqa: E501
        reported = self._cash_flow_statement.notna().groupby(level=0).any()
        labels = excess_returns.index.astype(str)
        historical_premiums = pd.Series(
            {
                ticker: (
                    excess_returns[
                        labels.isin(reported.columns[reported.loc[ticker]].astype(str))
                    ].mean()
                    if ticker in reported.index
                    else excess_returns.mean()
                )
                for ticker in self._tickers
            },
            dtype=float,
        )
        country_premiums = self._country_risk_premiums
        premiums = (country_premiums / periods_per_year).fillna(historical_premiums)

        # The Total of a basket has no share price, so no Cost of Equity to explain.
        without_premium = [
            ticker
            for ticker in country_premiums[country_premiums.isna()].index
            if ticker != "Total"
        ]
        if without_premium:
            logger.warning(
                "No country equity risk premium is available for %s, so their Cost of Equity "
                "uses the benchmark's average return above the risk-free rate over their own "
                "periods (%s a period). Pass market_risk_premium to use another one.",
                ", ".join(without_premium),
                ", ".join(
                    f"{ticker} {historical_premiums[ticker]:.4f}"
                    for ticker in without_premium
                ),
                extra=QUALIFIES_ANSWER,
            )

        # One premium for every company (an empty one included) keeps a single market return.
        single_premium = premiums.nunique(dropna=False) == 1  # noqa: PD101
        if country_premiums.isna().all() and single_premium:
            return risk_free_span, risk_free_span + premiums.iloc[0] * span

        return risk_free_span, pd.DataFrame(
            {
                ticker: risk_free_span + premium * span
                for ticker, premium in premiums.items()
            }
        )

    def _weighted_average_cost_of_capital(
        self,
        diluted: bool = True,
        trailing: int | None = None,
        market_risk_premium: float | None = None,
        debt_value: str = "book",
        debt_maturity: float = 5.0,
    ) -> pd.DataFrame:
        """
        The full results of the weighted average cost of capital per ticker and line item,
        unrounded and for every period of the statements. The valuation models discount with
        it directly, so that a missing input (such as the benchmark) raises to their own error
        handling rather than handing them an empty result.

        Args:
            diluted (bool, optional): Whether to use diluted shares. Defaults to True.
            trailing (int | None, optional): The trailing period. The window counts calendar
                periods, so a period without a report makes it NaN. Defaults to None.
            market_risk_premium (float | None, optional): The annual equity risk premium.
                Defaults to None, see the weighted average cost of capital.
            debt_value (str, optional): "book" or "market", see
                the weighted average cost of capital. Defaults to "book".
            debt_maturity (float, optional): The average maturity of the debt in years, for
                the market value of the debt. Defaults to 5.0.

        Returns:
            pd.DataFrame: The WACC and its components per ticker (rows) and period (columns).
        """
        average_shares = self._income_statement.loc[
            :,
            "Weighted Average Shares Diluted" if diluted else "Weighted Average Shares",
            :,
        ]

        years = self._cash_flow_statement.columns
        begin, end = str(years[0]), str(years[-1])

        share_prices = self._period_prices()

        risk_free_rate = self._risk_free_rate_data[
            "quarterly" if self._quarterly else "yearly"
        ].loc[begin:end, "Adj Close"]

        beta = self._beta_per_period(begin, end, trailing)

        benchmark_returns = self._historical_data[
            "quarterly" if self._quarterly else "yearly"
        ].loc[begin:end, "Return"][self._benchmark_name]
        # The Cost of Equity covers the span of the flows: a trailing sum of Interest Expense is the cost of debt over that span.  # noqa: E501
        risk_free_rate, benchmark_returns = self._capital_asset_pricing_inputs(
            risk_free_rate, benchmark_returns, market_risk_premium, trailing
        )

        interest_expense = trailing_sum(
            self._income_statement.loc[:, "Interest Expense", :], trailing
        )
        total_debt = self._balance_sheet_statement.loc[:, "Total Debt", :]
        # Some companies stopped reporting the interest on their debt, such as Apple from 2024.
        interest = self._income_statement.loc[:, "Interest Expense", :]
        undisclosed = slice_periods(
            interest.fillna(0).eq(0)
            & (total_debt.reindex_like(interest).astype(float) > 0),
            self._start_date,
            self._end_date,
        )
        undisclosed = undisclosed.loc[
            undisclosed.any(axis=1) & (undisclosed.index != "Total")
        ]
        if debt_value == "book" and not undisclosed.empty:
            logger.warning(
                "No interest expense is reported next to the debt of %s, so the Cost of Debt "
                "and the Weighted Average Cost of Capital have no value there.",
                "; ".join(
                    f"{ticker} in {', '.join(str(period) for period in periods.index[periods])}"
                    for ticker, periods in undisclosed.iterrows()
                ),
                extra=QUALIFIES_ANSWER,
            )

        market_value_debt = cost_of_debt = None
        if debt_value == "market":
            market_value_debt, cost_of_debt = self._market_value_of_debt(
                interest_expense, total_debt, trailing, debt_maturity
            )

        return wacc_model.get_weighted_average_cost_of_capital(
            share_price=share_prices,
            total_shares_outstanding=average_shares,
            interest_expense=interest_expense,
            total_debt=total_debt,
            risk_free_rate=risk_free_rate,
            beta=beta,
            benchmark_returns=benchmark_returns,
            income_tax_expense=trailing_sum(
                self._income_statement.loc[:, "Income Tax Expense", :], trailing
            ),
            income_before_tax=trailing_sum(
                self._income_statement.loc[:, "Income Before Tax", :], trailing
            ),
            market_value_debt=market_value_debt,
            cost_of_debt=cost_of_debt,
        )

    def _market_value_of_debt(
        self,
        interest_expense: pd.DataFrame,
        total_debt: pd.DataFrame,
        trailing: int | None,
        maturity: float,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        The market value of the debt and the pre-tax cost of debt over the span of the flows,
        from the cost of debt of each period's synthetic credit rating (the risk free rate plus
        the default spread of the interest coverage ratio's rating, the synthetic credit rating).
        The debt is valued as one bond with a yearly coupon of the interest expense of a year.
        """
        periods_per_year = 4 if self._quarterly else 1
        span = trailing or 1

        rating = self.get_synthetic_credit_rating(rounding=15)
        if rating.empty:
            raise ValueError(
                "The synthetic credit rating, which sets the cost of debt the market value of "
                "the debt is discounted at, is not available."
            )
        pre_tax_cost_of_debt = (
            rating.xs("Pre-tax Cost of Debt", level=1)
            .astype(float)
            .reindex(index=total_debt.index, columns=total_debt.columns)
        )
        market_value_debt = wacc_model.get_market_value_of_debt(
            interest_expense.abs() * periods_per_year / span,
            total_debt,
            pre_tax_cost_of_debt,
            maturity,
        )

        return market_value_debt, pre_tax_cost_of_debt / periods_per_year * span

    @handle_errors
    def get_weighted_average_cost_of_capital(
        self,
        show_full_results: bool = True,
        diluted: bool = True,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        trailing: int | None = None,
        market_risk_premium: float | None = None,
        debt_value: Literal["book", "market"] = "book",
        debt_maturity: float = 5.0,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        The Weighted Average Cost of Capital (WACC) is a financial metric used to estimate the
        cost of capital for a company.

        The Weighted Average Cost of Capital (WACC) is the average rate of return a company must pay to its
        investors for using their capital. It takes into account the cost of both equity and debt, weighted by
        their respective proportions in the company's capital structure.

        The formula for the Weighted Average Cost of Capital is as follows:

            - Market Value of Equity = Share Price * Total Shares Outstanding
            - Total Market Value = Market Value of Equity + Total Debt
            - Cost of Equity = Risk Free Rate + Beta * Market Risk Premium
            - Cost of Debt = Interest Expense / Total Debt
            - WACC = (Market Value of Equity / Total Market Value) * Cost of Equity +
              (Total Debt / Total Market Value) * Cost of Debt * (1 - Corporate Tax Rate)

        The Cost of Equity is the return shareholders require, here from the Capital Asset Pricing Model (CAPM), and
        the Cost of Debt the interest rate the company pays on its debt. Interest is deductible, so the debt counts
        after the Corporate Tax Rate. The weights are the market values of equity and debt in their sum.

        Most debt is not traded, so by default the book value of the debt stands in for its market value and the
        Cost of Debt is the Interest Expense over the Total Debt. With the value of the debt set to its market
        value, the debt is instead valued as Damodaran (2012, chapter 8) does: as one coupon bond, with the interest
        expense as its coupon, the book debt as its face value and the average maturity of the debt as its life
        (five years unless set otherwise), discounted at the pre-tax cost of debt of the company's synthetic rating.
        Debt taken on when rates were lower is then worth less than its book value, and the Cost of Debt is the rate
        the company would pay today:

            - Market Value of Debt = Interest Expense * (1 - (1 + k_d)^-T) / k_d + Total Debt / (1 + k_d)^T
            - Cost of Debt = k_d = Risk Free Rate + Default Spread of the synthetic rating

        A higher WACC means future cash flows are worth less today. It is the hurdle rate for new investments: a
        Return on Invested Capital above it creates value and one below it destroys value (Damodaran, 2012). Small
        changes matter: in a DCF with 2.5% perpetual growth, moving it from 8% to 9% lowers the terminal value by
        about 15%, so test a range.

        For more information, see the following book:

        - Damodaran, A. (2012). "Investment Valuation." Wiley, 3rd edition, chapter 8.

        Also known as: WACC, blended cost of capital, discount rate.

        Args:
            show_full_results (bool, optional): Whether to show the full results or just the WACC values.
            Defaults to True.
            diluted (bool, optional): Whether to use diluted shares in the calculation. Defaults to True.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the values. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            trailing (int | None, optional): The trailing period to use for the calculation. The window counts
                calendar periods, so a period without a report makes it NaN. Defaults to None.
            market_risk_premium (float | None, optional): The annual equity risk premium the Cost of Equity
                uses. Defaults to None, which takes the equity risk premium of each company's country
                (Damodaran's Total Equity Risk Premium, see the market risk premium) and, where that is
                not available, the benchmark's average return above the risk-free rate over the company's periods.
            debt_value (str, optional): The value of the debt in the weights. Options are: "book" (the Total Debt,
                with the Interest Expense over it as the Cost of Debt), "market" (the debt valued as a coupon bond
                at the pre-tax cost of debt of the synthetic credit rating, which is then the Cost of Debt).
                Defaults to "book".
            debt_maturity (float, optional): The average maturity of the debt in years, for the market value
                of the debt. Defaults to 5.0.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: DataFrame containing the WACC values.

        Notes:
        - The Cost of Equity follows from the Capital Asset Pricing Model (CAPM): the risk-free rate of
        the period plus Beta times the market risk premium. That premium defaults to the equity risk
        premium of the company's country (Damodaran's Total Equity Risk Premium, about 4.5% for the
        United States), today's premium for every period, as the source keeps no history. Without it (a fund, or a country the
        table does not cover) it is the benchmark's average return above the risk-free rate over the
        periods of the company's own statements, which a short or strong sample makes large: about 15% a
        year for the S&P 500 over 2022-2026. Set `market_risk_premium` to use one premium for every
        company. Beta is estimated from the period's daily returns. The market value of a period is taken at
        the close of its fiscal period end; for a first period that ends before the start date, that close
        and the period's daily returns come from the year before the start date where available, and its
        market value is left empty where they do not reach. With quarterly data the rates are per quarter, the
        risk-free yield divided by four.
        - A company that reports less often than every quarter, such as half-yearly, has quarterly columns whose
          Interest Expense covers the time since its previous report (six months), so its quarterly Cost of Debt
          is that of six months while its Cost of Equity is a quarter's. The statements hold no interest of a
          single quarter, so this is logged as a warning for every such company (detected from how many quarters
          lie between its reported columns) rather than adjusted; use yearly data for these companies.
        - With `trailing` set, the Interest Expense is summed over the trailing periods, so the
          Cost of Debt covers that span, the risk-free rate and premium of the Cost of Equity
          are the per-period rates times `trailing` and the Beta is estimated from the daily
          returns of the trailing periods. With quarterly data and four trailing quarters, every
          rate is an annual rate on a year of daily returns.
        - The Market Value of Debt is approximated as the Total Debt, unless the debt is valued at market
        value. Its synthetic rating (see the synthetic credit rating) uses Damodaran's table of this year
        for every period and the risk free rate of each period, and a period without a rating keeps the
        book value of its debt with a Cost of Debt and WACC of NaN.
        - The capital weights are taken at the end of the fiscal period, also with `trailing` set: the
        Market Value of Equity is the closing share price on that day times the period's weighted
        average shares, and the debt is the Total Debt on the balance sheet of that day.
        - The Cost of Debt is the Interest Expense divided by the Total Debt at the end of the period,
        so debt raised or repaid during the period moves it away from the rate on the average debt
        outstanding. A period with debt but an Interest Expense of 0 (financial statements that
        include the interest in another line item or leave it out) has an unknown Cost of Debt, so
        its Cost of Debt and Weighted Average Cost of Capital are NaN rather than a WACC that treats
        the debt as free. Without any debt the WACC is the Cost of Equity.
        - The Corporate Tax Rate is the effective tax rate (Income Tax Expense / Income Before Tax),
        kept within 0 and 1 so that a tax benefit does not turn the tax shield negative, and 0 for a
        period without a pre-tax profit, which leaves no taxable income for the interest to shield.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["VZ", "T", "TMUS"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2022-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_weighted_average_cost_of_capital().xs(
            "Weighted Average Cost of Capital", level=1
        )
        ```

        Which returns:

        |      |   2022 |   2023 |   2024 |   2025 |
        |:-----|-------:|-------:|-------:|-------:|
        | T    | 0.0453 | 0.0457 | 0.0358 | 0.0411 |
        | TMUS | 0.0469 | 0.0437 | 0.0447 | 0.0425 |
        | VZ   | 0.0304 | 0.0407 | 0.036  | 0.0377 |
        """
        check_option("debt_value", debt_value, ("book", "market"))

        weighted_average_cost_of_capital = self._weighted_average_cost_of_capital(
            diluted=diluted,
            trailing=trailing,
            market_risk_premium=market_risk_premium,
            debt_value=debt_value,
            debt_maturity=debt_maturity,
        )
        # The steps run before the growth, as in every other method.
        if transform:
            weighted_average_cost_of_capital = apply_rounding(
                transform_time_series(weighted_average_cost_of_capital, transform),
                rounding if rounding is not None else self._rounding,
            )

        if growth:
            weighted_average_cost_of_capital = calculate_growth(
                dataset=weighted_average_cost_of_capital,
                lag=lag,
                rounding=rounding if rounding is not None else self._rounding,
                axis="columns",
            )
        else:
            weighted_average_cost_of_capital = apply_rounding(
                weighted_average_cost_of_capital,
                rounding if rounding is not None else self._rounding,
            )

        if standardize:
            weighted_average_cost_of_capital = calculate_standardization(
                dataset=slice_periods(
                    weighted_average_cost_of_capital, self._start_date, self._end_date
                ),
                rounding=rounding if rounding is not None else self._rounding,
                axis="columns",
            )

        if not show_full_results:
            weighted_average_cost_of_capital = weighted_average_cost_of_capital.loc[
                :, "Weighted Average Cost of Capital", :
            ]
        elif len(self._tickers) == 1:
            weighted_average_cost_of_capital = (
                weighted_average_cost_of_capital.droplevel(level=0)
            )

        return slice_periods(
            weighted_average_cost_of_capital, self._start_date, self._end_date
        )

    @handle_errors
    def get_optimal_capital_structure(
        self,
        firm_type: str = "auto",
        tax_rate: float | None = None,
        market_risk_premium: float | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the optimal capital structure: the cost of capital each company would have at debt ratios
        from 0% to 90%, and the debt ratio at which it is lowest.

        The optimal capital structure is the mix of debt and equity at which a company's cost of capital is
        lowest. Damodaran's cost of capital approach finds it by replacing equity with debt at today's firm
        value. Debt is cheaper than equity and its interest is tax-deductible, but more of it raises the beta of
        the equity and, as the interest coverage falls, lowers the rating and raises the cost of the debt. Up to
        the optimum the first effect wins and the WACC falls; beyond it the second does.

        At each debt ratio the Debt and Equity split today's firm Value, and the Beta is relevered from the Unlevered Beta
        of today's debt and equity (Hamada). The Pre-tax Cost of Debt is the risk free rate plus the Default Spread of the
        synthetic rating of the Interest Coverage Ratio, the EBIT over the Interest Expense (the Debt times the Pre-tax
        Cost of Debt), iterated from the best rating until the rating no longer changes. The Effective Tax Rate (the
        column Tax Rate) only shields the interest the EBIT covers.

        The formula for the optimal capital structure is as follows:

        - Unlevered Beta = Levered Beta / (1 + (1 - Tax Rate) * Current Debt / Current Equity)
        - Beta = Unlevered Beta * (1 + (1 - Tax Rate) * Debt / Equity)
        - Cost of Equity = Risk Free Rate + Beta * Equity Risk Premium
        - Effective Tax Rate = Tax Rate * min(1, max(EBIT, 0) / Interest Expense)
        - WACC = Equity / Value * Cost of Equity + Debt / Value * Pre Tax Cost of Debt * (1 - Effective Tax Rate)

        The optimal debt ratio is the one with the lowest WACC in the table, and it is a target only if the business and
        its rating would really carry that debt. The table stops at 90% debt, so a lowest WACC at either end is the edge
        of the table and not an optimum. The WACC falls as debt replaces equity while the interest is covered, and rises
        once the rating falls and the cost of debt and the beta climb, so read the rows on either side of the minimum
        together. The beta and the cost of equity at each ratio show what the leverage costs, which is what stops the
        WACC from falling without limit.

        For more information, see the following books and data:

        - Damodaran, A. (2014). "Applied Corporate Finance." Wiley, 4th edition, chapter 8.
        - Damodaran, A. "Ratings, Interest Coverage Ratios and Default Spread."
          https://pages.stern.nyu.edu/~adamodar/New_Home_Page/datafile/ratings.html

        Also known as: optimal debt ratio, target capital structure, WACC-minimizing leverage.

        Args:
            firm_type (str, optional): The synthetic rating table to use. Options are: "large" (market
                capitalization above five billion), "small" (smaller and riskier firms), "financial" (banks
                and other financial firms), "auto" (large or small from the latest market capitalization).
                Defaults to "auto".
            tax_rate (float | None, optional): The tax rate the interest saves. Defaults to None, which is
                the latest effective tax rate of each company (the Corporate Tax Rate of
                the weighted average cost of capital).
            market_risk_premium (float | None, optional): The annual equity risk premium. Defaults to None,
                which is the premium of the weighted average cost of capital: the equity risk premium of each
                company's country and, where that is not available, the benchmark's average return above the
                risk-free rate.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None,
                which uses the rounding of the Toolkit (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per ticker and Debt Ratio (rows) the Beta, Cost of Equity, Interest Expense, Interest
            Coverage Ratio, Rating, Pre-tax Cost of Debt, Tax Rate, After-tax Cost of Debt, Weighted Average
            Cost of Capital and whether that debt ratio is the Optimal one.

        Notes:
        - The inputs are the latest of each company: the operating income (of the last four quarters with
        quarterly data), the market value of the equity, the Total Debt, the Beta of the last period's daily
        returns, the risk free rate and the tax rate. The operating income is held fixed at every debt ratio,
        while a lower rating can cost sales and margins as well; Damodaran's indirect bankruptcy costs are
        not modelled.
        - The default spreads are those of Damodaran's table of this year, so the optimum is today's.
        - A company with an operating loss has no coverage at any debt ratio and gets the worst rating for
        any debt, so its optimum is no debt.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["KO", "PEP"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_optimal_capital_structure(
            show_columns=["Rating", "Weighted Average Cost of Capital", "Optimal"]
        ).loc["KO"]
        ```

        Which returns:

        |   Debt Ratio | Rating   |   Weighted Average Cost of Capital | Optimal   |
        |-------------:|:---------|-----------------------------------:|:----------|
        |          0   |          |                             0.0447 | False     |
        |          0.1 | Aa2/AA   |                             0.0444 | True      |
        |          0.2 | A3/A-    |                             0.0446 | False     |
        |          0.3 | Ba1/BB+  |                             0.0457 | False     |
        |          0.4 | C2/C     |                             0.1015 | False     |
        |          0.5 | C2/C     |                             0.1175 | False     |
        |          0.6 | C2/C     |                             0.1335 | False     |
        |          0.7 | C2/C     |                             0.1494 | False     |
        |          0.8 | C2/C     |                             0.1654 | False     |
        |          0.9 | C2/C     |                             0.1814 | False     |
        """
        firm_type = firm_type.lower()
        check_option("firm_type", firm_type, ("auto", "large", "small", "financial"))

        table = damodaran_model.get_synthetic_rating_table()
        if table.empty:
            raise ValueError(
                "Damodaran's synthetic rating table could not be retrieved."
            )

        # A year of flows and daily returns, so every rate is an annual rate.
        trailing = 4 if self._quarterly else None
        frequency = "quarterly" if self._quarterly else "yearly"
        years = self._cash_flow_statement.columns
        begin, end = str(years[0]), str(years[-1])

        wacc = self._weighted_average_cost_of_capital(
            trailing=trailing, market_risk_premium=market_risk_premium
        )
        risk_free, market_return = self._capital_asset_pricing_inputs(
            self._risk_free_rate_data[frequency].loc[begin:end, "Adj Close"],
            self._historical_data[frequency].loc[begin:end, "Return"][
                self._benchmark_name
            ],
            market_risk_premium,
            trailing,
        )
        premium = market_return.sub(risk_free, axis=0)

        if risk_free.dropna().empty:
            return pd.DataFrame(
                index=pd.MultiIndex.from_arrays([[], []], names=[None, "Debt Ratio"]),
                columns=[
                    "Beta",
                    "Cost of Equity",
                    "Interest Expense",
                    "Interest Coverage Ratio",
                    "Rating",
                    "Pre-tax Cost of Debt",
                    "Tax Rate",
                    "After-tax Cost of Debt",
                    "Weighted Average Cost of Capital",
                    "Optimal",
                ],
            )

        premium = (
            premium.ffill().iloc[-1]
            if isinstance(premium, pd.DataFrame)
            else pd.Series(premium.dropna().iloc[-1], index=self._tickers)
        )
        risk_free_rate = float(risk_free.dropna().iloc[-1])

        beta = self._latest(self._beta_per_period(begin, end, trailing).T)
        ebit = self._latest(self._earnings_before_interest_and_taxes(trailing))
        equity = self._latest(wacc.xs("Market Value Equity", level=1))
        debt = self._latest(wacc.xs("Market Value Debt", level=1))
        tax = self._latest(wacc.xs("Corporate Tax Rate", level=1))

        frames = {}
        for ticker in self._tickers:
            inputs = [
                ebit.get(ticker),
                equity.get(ticker),
                debt.get(ticker),
                beta.get(ticker),
            ]
            if (
                any(value is None or pd.isna(value) for value in inputs)
                or equity[ticker] <= 0
            ):
                logger.warning(
                    "The optimal capital structure of %s needs its operating income, market value, "
                    "debt and beta.",
                    ticker,
                )
                continue
            kind = firm_type
            if kind == "auto":
                kind = (
                    "large"
                    if equity[ticker] > credit_model.LARGE_FIRM_MARKET_CAP
                    else "small"
                )
            frames[ticker] = wacc_model.get_optimal_capital_structure(
                ebit=float(ebit[ticker]),
                market_value_equity=float(equity[ticker]),
                market_value_debt=float(debt[ticker]),
                levered_beta=float(beta[ticker]),
                tax_rate=float(tax.get(ticker, 0.0)) if tax_rate is None else tax_rate,
                risk_free_rate=risk_free_rate,
                equity_risk_premium=float(premium[ticker]),
                rating_table=table[table["Firm Type"] == kind.capitalize()],
            )

        if not frames:
            raise ValueError("No optimal capital structure could be calculated.")

        result = pd.concat(frames)
        numeric = result.select_dtypes("number").columns.difference(["Optimal"])
        result[numeric] = apply_rounding(
            result[numeric], rounding if rounding is not None else self._rounding
        )

        return result

    def _forward_earnings_per_share(
        self, min_analysts: int | None, years: int
    ) -> list[pd.DataFrame]:
        """
        The analyst consensus EPS of the next `years` fiscal years after every statement period,
        per ticker (rows) and period (columns): EPS₁ first. On quarterly data each is a year of
        estimates, the sum of four quarters, as in the forward P/E: EPS₁ the four quarters after
        the period and EPS₂ the four after those. A missing estimate leaves the years that need
        it NaN.
        """
        estimated_eps = consensus_estimates(self._analyst_estimates, min_analysts)

        # Every period from the first statement period to the last estimate, so that a shift by one column is a shift by one period and a missing estimate leaves a gap.  # noqa: E501
        columns = self._balance_sheet_statement.columns
        estimated_eps.columns = pd.PeriodIndex(estimated_eps.columns).asfreq(
            columns.freq
        )
        periods = pd.period_range(
            min(columns.min(), estimated_eps.columns.min()),
            max(columns.max(), estimated_eps.columns.max()),
            freq=columns.freq,
        )
        estimated_eps = estimated_eps.reindex(
            index=self._tickers, columns=periods
        ).astype(float)

        periods_per_year = 4 if self._quarterly else 1
        if self._quarterly:
            estimated_eps = leading_sum(estimated_eps, 4).reindex(columns=periods)

        return [
            estimated_eps.shift(-1 - year * periods_per_year, axis=1).reindex(
                columns=columns
            )
            for year in range(years)
        ]

    def _trailing_dividends_per_share(self) -> pd.DataFrame:
        """
        The dividends per share paid over the year up to each fiscal period end, per ticker
        (rows) and period (columns), from the daily data of a year before the start date where
        available so the first periods have a full year.
        """
        daily = self._historical_data.get("lookback")
        if daily is None or daily.empty:
            daily = self._historical_data["daily"]
            logger.warning(
                "No daily data from a year before the start date, so the dividends per share of "
                "the first periods cover less than a year in the implied cost of capital."
            )
        dividends = daily["Dividends"].reindex(columns=self._tickers).fillna(0)
        dividends.index = dividends.index.to_timestamp()

        return self._values_at_market_dates(dividends.rolling("365D").sum())

    def _book_value_per_share(self) -> pd.DataFrame:
        """
        The book value of common equity per share at every period end, per ticker (rows) and
        period (columns): the Total Shareholder Equity minus the Preferred Stock (0 when not
        reported) over the Weighted Average Shares Diluted, the shares of the market values.
        """
        balance = self._balance_sheet_statement
        common_equity = self._rows(balance, "Total Shareholder Equity") - self._rows(
            balance, "Preferred Stock"
        ).fillna(0)
        shares = self._rows(self._income_statement, "Weighted Average Shares Diluted")

        return common_equity / shares.where(shares > 0)

    def _forecast_payout_ratio(self) -> pd.DataFrame:
        """
        The payout ratio of the residual income forecasts per ticker (rows) and period
        (columns), from the dividends and net income of the year up to the period (the trailing
        four quarters on quarterly data), see `easton_model.get_forecast_payout_ratio`.
        """
        trailing, _ = self._annual_trailing(None)

        return easton_model.get_forecast_payout_ratio(
            dividends=trailing_sum(
                self._rows(self._cash_flow_statement, "Dividends Paid"), trailing
            ).fillna(0),
            net_income=trailing_sum(
                self._rows(self._income_statement, "Net Income"), trailing
            ),
            total_assets=self._rows(self._balance_sheet_statement, "Total Assets"),
        )

    def _median_return_on_equity(self) -> pd.DataFrame:
        """
        The median Return on Equity (on the equity at the start of the year) of each company
        over the up to 10 years up to every period (columns), from at least 3 years, the target
        return on equity of the Gebhardt, Lee and Swaminathan implied cost of capital when none
        is given. Each period only uses the years up to it.
        """
        trailing, periods_per_year = self._annual_trailing(None)
        return_on_equity, _ = self._return_on_equity_and_payout(trailing)

        return (
            calendar_periods(return_on_equity.reindex(self._tickers).astype(float))
            .T.rolling(10 * periods_per_year, min_periods=3 * periods_per_year)
            .median()
            .T.reindex(columns=return_on_equity.columns)
        )

    @handle_errors
    def get_implied_cost_of_capital(
        self,
        method: Literal[
            "easton",
            "gebhardt_lee_swaminathan",
            "claus_thomas",
            "ohlson_juettner_nauroth",
            "gordon",
            "average",
        ] = "easton",
        modified: bool = True,
        target_return_on_equity: float | dict[str, float] | None = None,
        min_analysts: int | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the implied cost of equity capital: the return on equity the share price
        implies, from the earnings analysts expect.

        The implied cost of capital is the expected rate of return on equity at which the share price equals the
        value of the earnings, book value and dividends that analysts expect. Where the cost of equity of the
        Capital Asset Pricing Model (CAPM) is the return required for a beta and a market risk premium, the implied
        cost of capital is the return the market price itself implies, an ex-ante estimate that does not rest on
        past returns. A higher rate means the market pays less for the same expected earnings. The models differ in
        what they assume after the years analysts forecast, so the research literature reports several of them and
        their average (Hou, van Dijk and Zhang, 2012). Every rate is a yearly rate, annually compounded.

        The Easton Model of Easton (2004) derives the cost of equity from the growth in the expected earnings from
        the first to the second forecast year relative to the share price, the idea behind the PEG ratio, and
        assumes that the abnormal growth in earnings stays constant after the second year. The MPEG rate, which
        Easton prefers, includes the expected dividends; the PEG rate leaves them out.

        The formula for the Easton Model starts from Easton's valuation equation, with $$EPS_1$$ and $$EPS_2$$ the
        consensus EPS estimates of the first and second fiscal year after the period, $$P_0$$ the share price at the end
        of the period, $$DPS_1$$ the dividends per share of the next year and r the cost of equity:

        - P_0 = EPS_1 / r + (EPS_2 + r * DPS_1 - (1 + r) * EPS_1) / r^2

        Its positive root is the MPEG rate:

        - r_MPEG = A + sqrt(A^2 + (EPS_2 - EPS_1) / P_0)
        - A = DPS_1 / (2 * P_0)

        Without the dividends ($$DPS_1 = 0$$) the root is the PEG rate:

        - r_PEG = sqrt((EPS_2 - EPS_1) / P_0)

        The rate rises with the expected growth in earnings per unit of price. There is no rate when the earnings
        are not expected to grow, and as it rests on two years of estimates alone, a revision of either moves it
        strongly.

        The Gebhardt-Lee-Swaminathan Model of Gebhardt, Lee and Swaminathan (2001) is a residual income model: the
        share price equals the book value plus the discounted earnings above the cost of equity on that book
        value. The return on equity follows the analysts for three years and then fades to a target return on
        equity by year twelve, as competition pulls profitability towards that of the industry, after which the
        residual income stays flat.

        The formula for the Gebhardt-Lee-Swaminathan Model forecasts the return on equity $$FROE_t$$ of every year t up
        to twelve: the consensus EPS estimate $$EPS_t$$ over the book value per share B of the year before for the first
        three years, then a linear fade to the Target ROE:

        - FROE_t = EPS_t / B(t-1) if t <= 3
        - FROE_t = FROE_3 + (t - 3) / 9 * (Target ROE - FROE_3) if t >= 4

        The book value grows by the earnings retained, with the Payout Ratio the share of the earnings paid out in
        every forecast year:

        - B_t = B(t-1) + FROE_t * B(t-1) * (1 - Payout Ratio)

        The cost of equity r is the rate at which the book value per share $$B_0$$ plus the discounted residual income
        equals the share price $$P_0$$ at the end of the period, with the residual income of year twelve as a
        perpetuity:

        - P_0 = B_0 + sum(t=1..11, (FROE_t - r) * B(t-1) / (1 + r)^t) + (FROE_12 - r) * B_11 / (r * (1 + r)^11)

        Most of the value lies beyond the years analysts forecast, so the target return on equity drives the rate:
        a higher target gives a higher rate for the same price.

        The Claus-Thomas Model of Claus and Thomas (2001) is a residual income model over five years of forecasts,
        after which the abnormal earnings grow at the expected rate of inflation. Claus and Thomas used it to show
        that the equity premium implied by analysts' forecasts was as low as three percent, well below the
        historical excess return of equities.

        The formula for the Claus-Thomas Model starts from the abnormal earnings $$AE_t$$ of every forecast year t, the
        consensus EPS estimate $$EPS_t$$ less the cost of equity r on the book value per share B of the year before,
        with the book value growing by the earnings retained (the Payout Ratio is the share paid out):

        - AE_t = EPS_t - r * B(t-1)
        - B_t = B(t-1) + EPS_t * (1 - Payout Ratio)

        After year five the abnormal earnings grow at g, the expected inflation, which Claus and Thomas set at the
        risk free rate less three percentage points:

        - g = Risk Free Rate - 0.03

        The cost of equity r is the rate at which the book value per share $$B_0$$ plus the discounted abnormal earnings
        equals the share price $$P_0$$ at the end of the period:

        - P_0 = B_0 + sum(t=1..5, AE_t / (1 + r)^t) + AE_5 * (1 + g) / ((r - g) * (1 + r)^5)

        It needs five years of estimates, so it is the model most often without a rate.

        A higher Claus-Thomas rate means the price is lower relative to the book value and the abnormal earnings
        forecast, so the market requires a higher return on the same forecast. The growth in perpetuity is set at the
        10-year risk-free rate less three percentage points, which stands in for inflation, so a change in the risk-free
        rate moves the growth of the perpetuity as well as the discount rate. Read it with the Average Implied Cost of
        Capital rather than alone.

        The Ohlson-Juettner-Nauroth Model of Ohlson and Juettner-Nauroth (2005) values a share by its expected
        earnings and their abnormal growth, without book values: the growth from the first to the second forecast
        year decays towards a perpetual growth rate. Gode and Mohanram (2003) derived the closed form for the cost
        of equity used here.

        The formula for the Ohlson-Juettner-Nauroth Model starts from the short-term growth $$g_2$$ of the consensus EPS
        estimates from the first year $$EPS_1$$ to the second $$EPS_2$$, and the perpetual growth g, the expected
        inflation, which Gode and Mohanram set at the risk free rate less three percentage points:

        - g_2 = (EPS_2 - EPS_1) / EPS_1
        - g = Risk Free Rate - 0.03

        The cost of equity r follows from the next year's $$EPS_1$$ and dividends per share $$DPS_1$$ over the share price
        $$P_0$$ at the end of the period:

        - r = A + sqrt(A^2 + EPS_1 / P_0 * (g_2 - g))
        - A = 0.5 * (g + DPS_1 / P_0)

        The rate rises with the short-term growth above the perpetual growth; like the Easton Model it rests on the
        estimates of two years, so a revision of either moves it.

        The Gordon Growth Model cost of equity, as Hou, van Dijk and Zhang (2012) apply it, is the expected earnings
        yield of the next year: with all earnings paid out and no growth, the dividend discount model of Gordon
        (1962) reduces to the next year's earnings over the price.

        The formula for the Gordon Growth Model divides the consensus EPS estimate of the next fiscal year $$EPS_1$$ by
        the share price $$P_0$$ at the end of the period:

        - r = EPS_1 / P_0

        It needs only one year of estimates, so it has a rate where the other models do not, but it leaves out
        growth, so for a company that invests at returns above its cost of equity it understates that cost.

        The Average Implied Cost of Capital is the mean of the rates of the five models, as Hou, van Dijk and Zhang
        (2012) report it, so that the errors in the assumptions of each model partly cancel out.

        The formula for the Average Implied Cost of Capital takes the mean of the rates r of the Easton Model (the
        MPEG or the PEG rate), the Gebhardt-Lee-Swaminathan Model, the Claus-Thomas Model, the
        Ohlson-Juettner-Nauroth Model and the Gordon Growth Model:

        - r_Average = mean(r_Easton, r_GLS, r_CT, r_OJN, r_Gordon)

        A model without a rate for a period, because an estimate is missing or no rate solves its equation, is
        left out of the mean, so the averages of different periods can rest on different models.

        A higher average means the five models together require a higher return for the share's price and forecasts.
        Averages are comparable across companies or periods only when the same models are in them, which the models
        left out for lack of a rate does not guarantee. Where one model sits far from the others, its assumptions
        about the years after the forecast are usually the cause, not the market.

        For more information, see the following papers:

        - Easton Model: Easton, P. D. (2004). PE Ratios, PEG Ratios, and Estimating the Implied Expected Rate of
          Return on Equity Capital. The Accounting Review, 79(1), 73-95.
        - Gebhardt-Lee-Swaminathan Model: Gebhardt, W. R., Lee, C. M. C. and Swaminathan, B. (2001). Toward an
          Implied Cost of Capital. Journal of Accounting Research, 39(1), 135-176.
        - Claus-Thomas Model: Claus, J. and Thomas, J. (2001). Equity Premia as Low as Three Percent? Evidence from
          Analysts' Earnings Forecasts for Domestic and International Stock Markets. The Journal of Finance, 56(5),
          1629-1666.
        - Ohlson-Juettner-Nauroth Model: Ohlson, J. A. and Juettner-Nauroth, B. E. (2005). Expected EPS and EPS
          Growth as Determinants of Value. Review of Accounting Studies, 10(2-3), 349-365.
        - Ohlson-Juettner-Nauroth Model: Gode, D. and Mohanram, P. (2003). Inferring the Cost of Capital Using the
          Ohlson-Juettner Model. Review of Accounting Studies, 8(4), 399-431.
        - Gordon Growth Model: Gordon, M. J. (1962). The Investment, Financing, and Valuation of the Corporation.
          Irwin.
        - Gordon Growth Model, Average Implied Cost of Capital: Hou, K., van Dijk, M. A. and Zhang, Y. (2012). The
          Implied Cost of Capital: A New Approach. Journal of Accounting and Economics, 53(3), 504-526.

        Also known as:
        - Easton Model: PEG cost of equity, MPEG cost of equity, Easton PEG model
        - Gebhardt-Lee-Swaminathan Model: GLS, GLS implied cost of capital
        - Claus-Thomas Model: CT model, Claus-Thomas implied cost of capital
        - Ohlson-Juettner-Nauroth Model: OJ model, Ohlson-Juettner, Gode-Mohanram, abnormal earnings growth model
        - Gordon Growth Model: forward earnings yield, Gordon implied cost of capital
        - Average Implied Cost of Capital: implied cost of capital, ICC, expected return from analyst forecasts

        Args:
            method (str, optional): The model whose implied rate to return. Options are: "easton" (Easton
                Model, the PEG or MPEG rate), "gebhardt_lee_swaminathan" (Gebhardt-Lee-Swaminathan Model, a
                residual income model), "claus_thomas" (Claus-Thomas Model, an abnormal earnings model),
                "ohlson_juettner_nauroth" (Ohlson-Juettner-Nauroth Model, an abnormal earnings growth model),
                "gordon" (Gordon Growth Model, the earnings yield of the next year), "average" (Average Implied
                Cost of Capital, the mean of the five). Defaults to "easton".
            modified (bool, optional): Whether Easton's rate is the MPEG rate, which includes the
                dividends and is the version Easton prefers, instead of the PEG rate; it applies
                to Easton's model and to the average. Defaults to True.
            target_return_on_equity (float | dict[str, float] | None, optional): The return on
                equity the Gebhardt, Lee and Swaminathan forecast fades to by year twelve, one
                number or a number per ticker. Defaults to None, which uses each company's median
                Return on Equity over the up to 10 years up to the period (from at least 3).
            min_analysts (int | None, optional): The minimum number of analysts behind the EPS
                consensus of an estimate period; a period that relies on one covered by fewer is
                NaN. The number per period is the "Number of Analysts EPS" of
                `Toolkit.get_analyst_estimates`. Defaults to None, which keeps every period.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the values. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The implied cost of equity capital per ticker (rows) and fiscal period
                (columns) as a decimal.

        Notes:
        - EPS₁ to EPS₅ of a fiscal year are the consensus estimates of the next five fiscal
        years. On quarterly data each is a year of estimates, as in the forward P/E: EPS₁ the sum
        of the estimates of the four quarters after the period, EPS₂ that of the four quarters
        after those, and so on. Easton, Ohlson-Juettner-Nauroth and Gordon need two years (one
        for Gordon), Gebhardt-Lee-Swaminathan three and Claus-Thomas five; where an estimate is
        missing the rate is NaN. The papers extend the forecasts with the analysts' long-term
        growth rate, which FinancialModelingPrep does not give, so its estimates of the later
        years take its place.
        - P₀ is the traded close (adjusted for splits, not for dividends) on the last trading day up
        to the end of the fiscal period, as the other market values of the Models module.
        - DPS₁ is the dividends per share paid over the year up to the end of the fiscal period.
        FinancialModelingPrep has no dividend forecasts, and Easton allows the current dividend in
        their place.
        - B₀ is the Total Shareholder Equity minus the Preferred Stock over the Weighted Average
        Shares Diluted. The Payout Ratio is the Dividends Paid over the Net Income of the year up
        to the period, or over 6% of the Total Assets when the Net Income is not positive (as
        Gebhardt, Lee and Swaminathan set it), kept within 0 and 1.
        - Gebhardt, Lee and Swaminathan fade the return on equity to the median of the company's
        industry. The Toolkit has no industry universe, so the target is the company's own median
        return on equity unless `target_return_on_equity` is given.
        - The risk-free rate is the Toolkit's risk-free rate (the 10-year Treasury yield unless set
        otherwise) on the fiscal period end.
        - A rate is NaN where the model has no positive rate up to 100%: the estimated earnings do
        not grow (Easton), the earnings or price are not positive, or no rate solves the valuation
        equation. It is never shown as 0.
        - FinancialModelingPrep keeps the latest consensus for every fiscal year, not the consensus as
        it stood at the end of each period, so historical periods use today's estimates and look
        ahead: they may include later revisions, the same as the forward P/E. Only the latest periods
        are ex-ante estimates; earlier ones show the rate the price implied for the earnings now
        expected for those years. With `point_in_time` on the Toolkit, which has no earlier estimates to take, only the
        last statement period has a value and only with an end date within the last week; every earlier
        period is NaN, and with an earlier end date the result is empty.
        - On quarterly data FinancialModelingPrep gives estimates for the coming quarters only, so
        only the latest periods have a rate, and the models needing three or five years rarely do.
        - Without daily data from a year before the start date, the dividends of the first periods
        cover less than a year, which is logged.
        - The estimates are the analysts' consensus from FinancialModelingPrep, the same estimates
        as the forward price earnings ratio of the Ratios module uses, which requires an
        `api_key` and a Premium FMP subscription. They are fetched once per Toolkit instance.
        These are the current analyst estimates, also for past periods, so the result of every
        period, the example below included, changes as analysts revise their estimates.
        - The Cost of Equity of the weighted average cost of capital is the CAPM counterpart of
        these rates.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["KO", "PEP", "MDLZ"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_implied_cost_of_capital(method="average")
        ```

        Which returns:

        |      |   2021 |   2022 |   2023 |   2024 |   2025 |
        |:-----|-------:|-------:|-------:|-------:|-------:|
        | KO   | 0.0569 | 0.059  | 0.0681 | 0.078  | 0.0705 |
        | MDLZ | 0.0584 | 0.0584 | 0.0538 | 0.0658 | 0.0777 |
        | PEP  | 0.0576 | 0.0594 | 0.0679 | 0.0705 | 0.0637 |
        """
        check_option(
            "method",
            method,
            [
                "easton",
                "gebhardt_lee_swaminathan",
                "claus_thomas",
                "ohlson_juettner_nauroth",
                "gordon",
                "average",
            ],
        )
        if self._analyst_estimates.empty:
            logger.error(
                "No analyst estimates available. This requires an api_key to be set and a "
                "Premium FMP subscription, and with point_in_time an end date within the last "
                "week."
            )
            return pd.DataFrame()

        years = {
            "easton": 2,
            "ohlson_juettner_nauroth": 2,
            "gordon": 1,
            "gebhardt_lee_swaminathan": 3,
        }.get(method, 5)
        earnings_per_share = self._forward_earnings_per_share(min_analysts, years)
        share_price = self._period_prices()
        rates = {}

        if method in {"easton", "ohlson_juettner_nauroth", "average"}:
            dividends_per_share = self._trailing_dividends_per_share()
        if method in {"claus_thomas", "ohlson_juettner_nauroth", "average"}:
            # The expected inflation, which Claus and Thomas and Gode and Mohanram approximate as the 10-year risk-free rate minus 3%.  # noqa: E501
            perpetual_growth_rate = (
                self._values_at_market_dates(
                    self._risk_free_rate_data["daily"]["Adj Close"]
                )
                - easton_model.REAL_RISK_FREE_RATE
            )
        if method in {"gebhardt_lee_swaminathan", "claus_thomas", "average"}:
            book_value_per_share = self._book_value_per_share()
            payout_ratio = self._forecast_payout_ratio()

        if method in {"easton", "average"}:
            rates["easton"] = easton_model.get_implied_cost_of_capital(
                earnings_per_share_one=earnings_per_share[0],
                earnings_per_share_two=earnings_per_share[1],
                share_price=share_price,
                dividends_per_share=dividends_per_share,
                modified=modified,
            )
        if method in {"gebhardt_lee_swaminathan", "average"}:
            columns = self._balance_sheet_statement.columns
            target = helpers.rates_per_period(
                target_return_on_equity,
                self._tickers,
                columns,
                "target return on equity",
                self._median_return_on_equity,
            )
            rates["gebhardt_lee_swaminathan"] = (
                easton_model.get_gebhardt_lee_swaminathan_cost_of_capital(
                    book_value_per_share=book_value_per_share,
                    earnings_per_share_one=earnings_per_share[0],
                    earnings_per_share_two=earnings_per_share[1],
                    earnings_per_share_three=earnings_per_share[2],
                    share_price=share_price,
                    payout_ratio=payout_ratio,
                    target_return_on_equity=target,
                )
            )
        if method in {"claus_thomas", "average"}:
            rates["claus_thomas"] = easton_model.get_claus_thomas_cost_of_capital(
                book_value_per_share=book_value_per_share,
                earnings_per_share_one=earnings_per_share[0],
                earnings_per_share_two=earnings_per_share[1],
                earnings_per_share_three=earnings_per_share[2],
                earnings_per_share_four=earnings_per_share[3],
                earnings_per_share_five=earnings_per_share[4],
                share_price=share_price,
                payout_ratio=payout_ratio,
                perpetual_growth_rate=perpetual_growth_rate,
            )
        if method in {"ohlson_juettner_nauroth", "average"}:
            rates["ohlson_juettner_nauroth"] = (
                easton_model.get_ohlson_juettner_nauroth_cost_of_capital(
                    earnings_per_share_one=earnings_per_share[0],
                    earnings_per_share_two=earnings_per_share[1],
                    share_price=share_price,
                    dividends_per_share=dividends_per_share,
                    perpetual_growth_rate=perpetual_growth_rate,
                )
            )
        if method in {"gordon", "average"}:
            rates["gordon"] = easton_model.get_gordon_cost_of_capital(
                earnings_per_share_one=earnings_per_share[0],
                share_price=share_price,
            )

        implied_cost_of_capital = (
            pd.concat(rates.values()).groupby(level=0, sort=False).mean()
            if method == "average"
            else rates[method]
        ).reindex(self._tickers)

        return finalize_dataset(
            dataset=implied_cost_of_capital,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="columns",
            transform=transform,
        )

    @handle_errors
    def get_frankel_lee_value(
        self,
        cost_of_equity: float | dict[str, float] | None = None,
        min_analysts: int | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the intrinsic value of Frankel and Lee (1998) and its ratio to the share price
        (V/P): what the analysts' earnings forecasts make a share worth against what it costs.

        The Frankel and Lee (1998) value of a share is its book value plus three years of residual income
        forecast from the analyst consensus, the third held as a perpetuity. Its ratio to the share price, V/P,
        shows what the analysts' earnings forecasts make a share worth against what it costs. Frankel and Lee
        show that V/P predicts returns better than the book-to-price ratio, as it adds the profitability that
        analysts expect to the book value.

        The formula for the Frankel and Lee value is as follows:

            - V = B_0 + (FROE_1 - r) * B_0 / (1 + r) + (FROE_2 - r) * B_1 / (1 + r)^2 + (FROE_3 - r) * B_2 /
              ((1 + r)^2 * r)
            - FROE_t = EPS_t / B(t-1)
            - B_t = B(t-1) + EPS_t * (1 - Payout Ratio)
            - Value to Price = V / P_0

        Where B₀ is the book value of common equity per share at the end of the period, EPSₜ the
        analyst consensus EPS of the t-th fiscal year after it, P₀ the share price and r the cost
        of equity, a yearly rate, annually compounded.

        A V/P above 1 means the share is cheap against those forecasts at the cost of equity used.

        For more information, see the following papers:

        - Frankel, R. and Lee, C. M. C. (1998). Accounting Valuation, Market Expectation, and
          Cross-Sectional Stock Returns. Journal of Accounting and Economics, 25(3), 283-319.
        - Ohlson, J. A. (1995). Earnings, Book Values, and Dividends in Equity Valuation.
          Contemporary Accounting Research, 11(2), 661-687.

        Also known as: V/P, Frankel-Lee value, residual income value from analyst forecasts.

        Args:
            cost_of_equity (float | dict[str, float] | None, optional): The cost of equity (r), one
                number or a number per ticker. Defaults to None, which uses each company's Cost of
                Equity of the period (the CAPM of the weighted average cost of capital, over a
                year with quarterly data).
            min_analysts (int | None, optional): The minimum number of analysts behind the EPS
                consensus of an estimate period; a period that relies on one covered by fewer is
                NaN. Defaults to None, which keeps every period.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the values. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per ticker the Book Value per Share, Cost of Equity, Payout Ratio,
            Intrinsic Value, Share Price and Value to Price per period.

        Notes:
        - The estimates are the analysts' consensus from FinancialModelingPrep, as in
          the implied cost of capital, which requires an `api_key` and a Premium FMP subscription.
        - EPS₁ to EPS₃ are the consensus estimates of the three fiscal years after the period (on
        quarterly data each the sum of four quarters), the Payout Ratio and the book value as in
        the implied cost of capital: dividends over the net income of the year (over 6% of the
        total assets when it is not positive), kept within 0 and 1.
        - Frankel and Lee divide the forecast earnings by the average book value of the year;
        this takes the book value at its start, so that the residual income of every year is the
        forecast earnings minus the cost of equity on the capital invested at its start (Ohlson,
        1995), which gives the same value.
        - FinancialModelingPrep keeps the latest consensus for every fiscal year, so historical
        periods use today's estimates and look ahead: they may include later revisions; only the
        latest periods are ex-ante. With `point_in_time` on the Toolkit, which has no earlier estimates to take, only the
        last statement period has a value and only with an end date within the last week; every earlier
        period is NaN, and with an earlier end date the result is empty.
        - The value is NaN where the book value per share or the cost of equity is not positive.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "KO"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_frankel_lee_value().xs("Value to Price", level=1)
        ```

        Which returns:

        |      |   2021 |   2022 |   2023 |   2024 |   2025 |
        |:-----|-------:|-------:|-------:|-------:|-------:|
        | AAPL | 0.53   | 0.484  | 0.4978 | 0.4228 | 0.3534 |
        | KO   | 1.238  | 0.8926 | 0.9629 | 1.247  | 1.1627 |
        | MSFT | 0.6172 | 0.5295 | 0.4738 | 0.4084 | 0.5206 |
        """
        if self._analyst_estimates.empty:
            logger.error(
                "No analyst estimates available. This requires an api_key to be set and a "
                "Premium FMP subscription, and with point_in_time an end date within the last "
                "week."
            )
            return pd.DataFrame()

        earnings_per_share = self._forward_earnings_per_share(min_analysts, 3)
        columns = self._balance_sheet_statement.columns
        share_price = self._period_prices()

        components = {}
        components["Book Value per Share"] = self._book_value_per_share()
        components["Cost of Equity"] = helpers.rates_per_period(
            cost_of_equity,
            self._tickers,
            columns,
            "cost of equity",
            self._cost_of_equity,
        )
        components["Payout Ratio"] = self._forecast_payout_ratio()
        components["Intrinsic Value"] = intrinsic_model.get_frankel_lee_value(
            book_value_per_share=components["Book Value per Share"],
            earnings_per_share_one=earnings_per_share[0],
            earnings_per_share_two=earnings_per_share[1],
            earnings_per_share_three=earnings_per_share[2],
            payout_ratio=components["Payout Ratio"],
            cost_of_equity=components["Cost of Equity"],
        )
        components["Share Price"] = share_price
        components["Value to Price"] = components[
            "Intrinsic Value"
        ] / share_price.where(share_price > 0)

        return self._finalize_components(
            components, rounding, growth, lag, standardize, transform=transform
        )

    @handle_errors
    def get_equity_duration(
        self,
        forecast_years: int = 10,
        cost_of_equity: float = 0.12,
        long_run_return_on_equity: float = 0.12,
        long_run_sales_growth: float = 0.06,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the implied equity duration of Dechow, Sloan and Soliman (2004): the weighted
        average time, in years, at which the shareholders receive the cash flows that make up
        the market value of the shares.

        The implied equity duration of Dechow, Sloan and Soliman (2004) is the weighted average time, in years,
        at which the shareholders receive the cash flows that make up the market value of the shares. Like a
        bond's duration, it measures how sensitive the value of the shares is to the discount rate.

        The cash flows to equity of the forecast years follow from a return on equity and a sales growth that
        revert to their long-run levels, with the book value growing at the sales growth. The part of the market
        value they do not explain is received as a perpetuity from the end of the forecast.

        The formula for the implied equity duration is as follows:

            - ROE_t = Long Run ROE + 0.57^t * (ROE_0 - Long Run ROE)
            - Growth_t = Long Run Growth + 0.24^t * (Growth_0 - Long Run Growth)
            - B_t = B(t-1) * (1 + Growth_t)
            - E_t = ROE_t * B(t-1)
            - CF_t = E_t - (B_t - B(t-1))
            - Duration = sum(t=1..T, t * CF_t / (1 + r)^t) / P + (T + (1 + r) / r) *
              (P - sum(t=1..T, CF_t / (1 + r)^t)) / P

        Where the sums run over the forecast years t = 1 to T, ROE₀ is the Return on Equity of
        the year up to the period (Net Income over the shareholders' equity at its start),
        Growth₀ the revenue growth over that year, B₀ the Total Shareholder Equity minus the
        Preferred Stock, P the market value of equity (the share price times the diluted
        shares) and r the cost of equity, a yearly rate, annually compounded. The
        autoregressive coefficients 0.57 and 0.24 are those Dechow, Sloan and Soliman estimate.

        A longer duration means the value of the shares rests on cash flows further in the future, so the shares are
        more sensitive to a change in the cost of equity. Growth companies sit at the long end and value companies at
        the short end, and Weber (2018) finds that the short-duration shares earned the higher returns, so the figure
        is a risk measure as well as a description of growth. Read the duration in years, and compare it only with
        companies at a similar cost of equity.

        For more information, see the following papers:

        - Dechow, P. M., Sloan, R. G. and Soliman, M. T. (2004). Implied Equity Duration: A New
          Measure of Equity Risk. Review of Accounting Studies, 9(2-3), 197-228.
        - Weber, M. (2018). Cash Flow Duration and the Term Structure of Equity Returns. Journal
          of Financial Economics, 128(3), 486-503.

        Also known as: implied equity duration, cash flow duration, equity duration.

        Args:
            forecast_years (int, optional): The number of forecast years (T), at least 1.
                Defaults to 10, as in the paper.
            cost_of_equity (float, optional): The cost of equity (r), the same for every company
                as in the paper, so that the duration reflects the timing of the cash flows only.
                Defaults to 0.12.
            long_run_return_on_equity (float, optional): The Return on Equity the forecast
                reverts to. Defaults to 0.12, as in the paper.
            long_run_sales_growth (float, optional): The sales growth the forecast reverts to.
                Defaults to 0.06, as in the paper.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the values. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The equity duration in years per ticker (rows) and period (columns).

        Notes:
        - On quarterly data the Return on Equity and the revenue growth are those of the trailing
        twelve months against the four quarters before, as the forecast years are years.
        - The first period (the first four quarters on quarterly data) has no year before it and
        is NaN, so set an earlier start date to obtain it.
        - The duration is NaN where the book value or the market value of equity is not
        positive. A market value far above what the forecast cash flows explain gives a long
        duration, one below them a short or even negative one.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "KO", "XOM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_equity_duration()
        ```

        Which returns:

        |      |    2021 |    2022 |    2023 |    2024 |    2025 |
        |:-----|--------:|--------:|--------:|--------:|--------:|
        | AAPL | 18.5402 | 18.637  | 18.4158 | 18.8083 | 18.5437 |
        | KO   | 18.163  | 18.3327 | 18.0971 | 18.2586 | 17.8533 |
        | MSFT | 18.4179 | 18.2008 | 18.3622 | 18.4005 | 18.3437 |
        | XOM  | 16.2457 | 15.6105 | 15.2809 | 15.3117 | 16.2173 |
        """
        validate_window("forecast_years", forecast_years, 1)
        trailing, periods_per_year = self._annual_trailing(None)

        return_on_equity, _ = self._return_on_equity_and_payout(trailing)
        revenue = trailing_sum(self._rows(self._income_statement, "Revenue"), trailing)
        previous_revenue = calendar_periods(revenue).shift(periods_per_year, axis=1)
        previous_revenue = previous_revenue.reindex(columns=revenue.columns)
        # Growth from a negative base is measured against its absolute value.
        sales_growth = (revenue - previous_revenue) / previous_revenue.abs().where(
            previous_revenue != 0
        )

        balance = self._balance_sheet_statement
        book_value = self._rows(balance, "Total Shareholder Equity") - self._rows(
            balance, "Preferred Stock"
        ).fillna(0)
        market_value = self._period_prices() * self._rows(
            self._income_statement, "Weighted Average Shares Diluted"
        )

        equity_duration = intrinsic_model.get_equity_duration(
            return_on_equity=return_on_equity.reindex(self._tickers),
            sales_growth=sales_growth,
            book_value_of_equity=book_value,
            market_value_of_equity=market_value,
            forecast_years=forecast_years,
            cost_of_equity=cost_of_equity,
            long_run_return_on_equity=long_run_return_on_equity,
            long_run_sales_growth=long_run_sales_growth,
        )

        return finalize_dataset(
            dataset=equity_duration,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="columns",
            transform=transform,
        )

    @handle_errors
    def get_analyst_growth_forecast(
        self,
        min_analysts: int | None = 3,
        diluted: bool = True,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the EPS growth the analysts' consensus implies: for the next fiscal year, per
        year over the furthest years they cover, and the disparity between the two.

        The analyst growth forecast is the growth in earnings per share that the analysts' consensus implies,
        both for the next fiscal year and per year over the furthest years they cover. The long-term growth
        forecast is biased: La Porta (1996) finds
        that the companies analysts expect to grow fastest underperform, as the forecasts are too optimistic and
        the market believes them, and Da and Warachka (2011) that a long-term forecast far above the short-term
        one predicts lower returns.

        FinancialModelingPrep gives the consensus EPS per fiscal year rather than a long-term growth figure, so
        the long-term growth is the compound growth between the consensus of the first and the furthest
        estimated year.

        The formula for the analyst growth forecast is as follows:

            - Short Term Growth = EPS_FY1 / EPS_FY0 - 1
            - Long Term Growth = (EPS_FYn / EPS_FY1)^(1 / Y) - 1
            - Growth Disparity = Long Term Growth - Short Term Growth

        Where FY0 is the last fiscal year of the statements (its reported EPS), FY1 the year after it, FYn the
        furthest year whose consensus enough analysts cover and Y the years between FY1 and FYn. Short Term
        Growth is the growth over the next fiscal year and Long Term Growth the compound growth per year from FY1
        to FYn.

        A higher Long Term Growth means the analysts expect earnings per share to grow faster per year over the later
        years. A positive Growth Disparity means the long-term figure is above the short-term one, which Da and
        Warachka link to lower returns. Both are forecasts of the consensus and not of the company, and the long-term
        growth weights the furthest year with enough estimates, so compare it with the company's own growth history
        before using it.

        For more information, see the following papers:

        - La Porta, R. (1996). "Expectations and the Cross-Section of Stock Returns." The
          Journal of Finance, 51(5), 1715-1742.
        - Da, Z. and Warachka, M. (2011). "The Disparity between Long-Term and Short-Term
          Forecasted Earnings Growth." Journal of Financial Economics, 100(2), 424-442.

        Also known as: long-term growth forecast, LTG, implied EPS growth, consensus growth,
        earnings forecast disparity, growth disparity.

        Args:
            min_analysts (int | None, optional): The minimum number of analysts behind the
                consensus of a year for it to count as FY1 or FYn. Defaults to 3, as the furthest
                years are often one analyst's forecast; None keeps every year.
            diluted (bool, optional): Whether the reported EPS is the diluted one (FinancialModelingPrep's
                consensus is of the diluted EPS). Defaults to True.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the Toolkit (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per ticker the Last Reported Period, EPS FY0, EPS FY1, Furthest Period,
            EPS FYn, Short-Term Growth, Long-Term Growth and Growth Disparity (the growth rates as
            decimals).

        Notes:
        - FYn is the furthest year that at least `min_analysts` analysts cover.
        - The estimates are the analysts' consensus from FinancialModelingPrep (see
          `Toolkit.get_analyst_estimates`), which requires an `api_key` and a Premium FMP subscription.
        - A growth rate is NaN where an EPS it compares is zero or negative, and the long-term
        growth also when only one year is estimated.
        - The estimates are today's consensus, so the result describes the expectations now; with
        `point_in_time` only an end date within the last week has estimates.
        - On quarterly data the short-term growth compares the first estimated quarter with the
        same quarter a year earlier and the long-term growth is annualized.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "KO", "NVDA"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2022-01-01",
            end_date="2026-12-31",
        )

        toolkit.models.get_analyst_growth_forecast(
            show_columns=["Furthest Period", "Short-Term Growth", "Long-Term Growth", "Growth Disparity"]
        )
        ```

        Which returns:

        |      |   Furthest Period |   Short-Term Growth |   Long-Term Growth |   Growth Disparity |
        |:-----|------------------:|--------------------:|-------------------:|-------------------:|
        | AAPL |              2031 |              0.0506 |             0.0759 |             0.0252 |
        | KO   |              2030 |              0.1004 |             0.0623 |            -0.0381 |
        | MSFT |              2031 |              0.1189 |             0.2322 |             0.1134 |
        | NVDA |              2030 |              0.9644 |             0.2942 |            -0.6702 |
        """
        analyst_estimates = self._analyst_estimates

        if analyst_estimates.empty:
            logger.error(
                "No analyst estimates available. This requires an api_key to be set and a "
                "Premium FMP subscription, and with point_in_time an end date within the last "
                "week."
            )
            return pd.DataFrame()

        estimated_eps = consensus_estimates(analyst_estimates, min_analysts)
        income = self._income_statement
        reported_eps = income.loc[:, "EPS", :]
        if diluted and "EPS Diluted" in income.index.get_level_values(1):
            reported_eps = income.loc[:, "EPS Diluted", :].combine_first(reported_eps)

        forecasts = {
            ticker: growth_model.get_analyst_growth_forecast(
                (
                    reported_eps.loc[ticker]
                    if ticker in reported_eps.index
                    else pd.Series()
                ),
                (
                    estimated_eps.loc[ticker]
                    if ticker in estimated_eps.index
                    else pd.Series()
                ),
                4 if self._quarterly else 1,
            )
            for ticker in self._tickers
        }
        forecasts = pd.DataFrame(forecasts).T
        numeric = [
            "EPS FY0",
            "EPS FY1",
            "EPS FYn",
            "Short-Term Growth",
            "Long-Term Growth",
            "Growth Disparity",
        ]
        forecasts[numeric] = apply_rounding(
            forecasts[numeric].astype(float),
            rounding if rounding is not None else self._rounding,
        )

        return forecasts

    @handle_errors
    def get_analyst_forecast_dispersion(
        self,
        item: Literal["eps", "revenue", "ebitda"] = "eps",
        min_analysts: int | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the dispersion of the analysts' forecasts of the EPS, revenue or EBITDA: how far
        apart the highest and lowest estimate of a fiscal year lie relative to the consensus.

        The analyst forecast dispersion measures how much analysts disagree about a company: how far apart the
        highest and lowest estimate of a fiscal year lie relative to the consensus. Diether, Malloy and
        Scherbina (2002) find that shares with a higher dispersion of analyst forecasts earn lower returns:
        with short sales constrained, the price reflects the more optimistic investors when opinions differ
        widely.

        They measure dispersion as the standard deviation of the forecasts over the absolute mean forecast.
        FinancialModelingPrep gives the highest, lowest and average estimate but no standard deviation, so the
        range of the forecasts takes its place.

        The formula for the analyst forecast dispersion is as follows:

            - Forecast Dispersion = (Estimated EPS High - Estimated EPS Low) / abs(Estimated EPS Average)

        The dispersion of the revenue and the EBITDA follows in the same way from their estimates. Disagreement
        about the revenue separates uncertainty about the business from uncertainty about costs and
        accounting, which the EPS dispersion mixes.

        For more information, see the following paper:

        - Diether, K. B., Malloy, C. J. and Scherbina, A. (2002). Differences of Opinion and the
          Cross Section of Stock Returns. The Journal of Finance, 57(5), 2113-2141.

        Also known as: analyst disagreement, dispersion in analysts' earnings forecasts, EPS
        forecast range, revenue forecast dispersion, EBITDA forecast dispersion.

        Args:
            item (str, optional): The estimate. Options are: "eps" (the earnings per share),
                "revenue" (the revenue), "ebitda" (the EBITDA). Defaults to "eps".
            min_analysts (int | None, optional): The minimum number of analysts behind the
                consensus of an estimate period (the EPS analysts for "eps", the revenue analysts
                otherwise, as FinancialModelingPrep reports no separate EBITDA count); a period
                covered by fewer is NaN, as the range of one or two forecasts says little about
                disagreement. Defaults to None, which keeps every period.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The forecast dispersion per ticker (rows) and estimated fiscal period
            (columns) as a decimal, from the start date onwards, the future fiscal periods
            included.

        Notes:
        - The estimates are the analysts' consensus from FinancialModelingPrep (see
          `Toolkit.get_analyst_estimates`), which requires an `api_key` and a Premium FMP subscription.
        - The range grows with the number of analysts while the standard deviation does not, so
        compare companies with a similar coverage or set `min_analysts`. With two forecasts the range is twice their
        standard deviation (with n in the denominator) and √2 times it (with $$n - 1$$ in the denominator).
        - The dispersion is NaN where the consensus EPS is zero.
        - FinancialModelingPrep keeps the latest estimates for every fiscal year: a fiscal year
        that has been reported mostly shows the dispersion analysts had left at its end, which is
        small, and every year shows today's estimates rather than those known before, so they look
        ahead. With `point_in_time` on the Toolkit only the fiscal years after the last one filed have
        a value, and only with an end date within the last week; with an earlier end date the
        result is empty.
        - For some fiscal years FinancialModelingPrep gives a high and low estimate that lie a fixed
        12.4% around the mean (AAPL's 2022, 2024, 2030 and 2031), which is not a spread of actual
        forecasts: such years show a dispersion of exactly 0.2481.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "KO", "ASML.AS"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2026-01-01",
            end_date="2026-12-31",
        )

        toolkit.models.get_analyst_forecast_dispersion()
        ```

        Which returns:

        |         |   2026 |   2027 |   2028 |   2029 |   2030 |   2031 |
        |:--------|-------:|-------:|-------:|-------:|-------:|-------:|
        | AAPL    | 0.0056 | 0.2286 | 0.2373 | 0.269  | 0.2481 | 0.2481 |
        | ASML.AS | 0.1607 | 0.4644 | 0.6083 | 0.3714 | 0.3714 |        |
        | KO      | 0.012  | 0.0283 | 0.1183 | 0.0626 | 0.0626 |        |
        | MSFT    | 0.011  | 0.0231 | 0.1092 | 0.1877 | 0.1481 | 0.1481 |
        """
        analyst_estimates = self._analyst_estimates

        if analyst_estimates.empty:
            logger.error(
                "No analyst estimates available. This requires an api_key to be set and a "
                "Premium FMP subscription, and with point_in_time an end date within the last "
                "week."
            )
            return pd.DataFrame()

        check_option("item", item, ("eps", "revenue", "ebitda"))
        name = {"eps": "EPS", "revenue": "Revenue", "ebitda": "EBITDA"}[item]
        count_row = (
            "Number of Analysts EPS" if item == "eps" else "Number of Analysts Revenue"
        )
        estimates = {
            bound: consensus_estimates(
                analyst_estimates,
                min_analysts,
                f"Estimated {name} {bound}",
                count_row,
            )
            for bound in ("High", "Low", "Average")
        }
        dispersion = easton_model.get_forecast_dispersion(
            high_estimate=estimates["High"],
            low_estimate=estimates["Low"],
            average_estimate=estimates["Average"],
        ).reindex(self._tickers)

        dispersion = apply_rounding(
            dispersion.astype(float),
            rounding if rounding is not None else self._rounding,
        )
        return dispersion.loc[:, self._start_date :]

    @handle_errors
    def get_economic_value_added(
        self,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        trailing: int | None = None,
        market_risk_premium: float | None = None,
        method: Literal["standard", "momentum"] = "standard",
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Economic Value Added (EVA) shows the value a company creates above the return its
        capital providers require.

        Economic profit is the profit a company makes after charging the cost of all of its capital, which shows
        whether it earns more on its capital than that capital costs. Accounting profit charges the cost of debt
        against the earnings but not the cost of equity, so a company can report a profit while earning less than
        its shareholders could earn elsewhere at the same risk. Stewart (1991) made economic profit operational as
        Economic Value Added, with adjustments to the accounts, as a measure of performance and a basis for
        management compensation.

        The Economic Value Added (EVA) is the operating profit after tax less a charge for the capital invested to
        earn it, at the weighted average cost of capital. It is mostly used to compare value creation across
        business units or companies and over time.

        The formula for the Economic Value Added starts from the net operating profit after tax (NOPAT), the
        earnings before interest and taxes (EBIT) after tax at the Corporate Tax Rate, and the Invested Capital,
        the equity plus the debt that finance the business:

        - NOPAT = EBIT * (1 - Corporate Tax Rate)
        - Invested Capital = Total Equity + Total Debt

        It compares the return on that capital with its cost, the Weighted Average Cost of Capital (WACC); the
        difference is the EVA Spread:

        - Return on Invested Capital = NOPAT / Invested Capital
        - EVA Spread = Return on Invested Capital - Weighted Average Cost of Capital

        The Economic Value Added subtracts the cost of the capital from the NOPAT; the result equals the EVA Spread
        times the Invested Capital:

        - EVA = NOPAT - Weighted Average Cost of Capital * Invested Capital

        A positive Economic Value Added means the company earns more than its capital costs and creates value for
        its capital providers; a negative one means it destroys value even when it reports a profit. As the EVA is
        the spread times the capital, a company with a high return on a small capital base can create less EVA
        than a larger, less profitable one; the EVA Spread compares value creation between companies of different
        sizes.

        The Economic Value Added Momentum (EVA Momentum) of Stewart (2009) is the change in the Economic Value
        Added over a year as a share of the revenue of the year before. It rises only when the company creates more
        value than a year earlier, through margins, capital efficiency or profitable growth, and compares companies
        of every size because the revenue, unlike the invested capital, is rarely tiny or negative.

        The formula for the Economic Value Added Momentum starts from the Economic Value Added of the period: the
        net operating profit after tax (NOPAT, the EBIT after tax) less the Weighted Average Cost of Capital times
        the Invested Capital (the equity plus the debt):

        - EVA = NOPAT - Weighted Average Cost of Capital * Invested Capital

        It divides the change in the EVA over a year, with t-1 the same period a year earlier, by the revenue of
        that earlier period:

        - EVA Momentum = (EVA(t) - EVA(t-1)) / Revenue(t-1)

        A positive EVA Momentum means growing economic profit, and Stewart presented it as the one ratio a company
        should maximize, since raising it requires creating more value rather than only being large. A company
        whose EVA is negative but less negative than a year earlier also has a positive EVA Momentum.

        For more information, see the following sources:

        - Economic Value Added: Stewart, G. B. (1991). "The Quest for Value." HarperBusiness.
        - Economic Value Added: Stern, J. M., Stewart, G. B. and Chew, D. H. (1995). "The EVA Financial Management
          System." Journal of Applied Corporate Finance, 8(2), 32-46.
        - Economic Value Added Momentum: Stewart, G. B. (2009). "EVA Momentum: The One Ratio That Tells the Whole
          Story." Journal of Applied Corporate Finance, 21(2), 74-86.

        Also known as:
        - Economic Value Added: EVA, economic profit, EVA spread, economic spread, ROIC minus WACC
        - Economic Value Added Momentum: EVA Momentum

        Args:
            rounding (int, optional): The number of decimals to round the results to. Defaults to None.
            growth (bool, optional): Whether to calculate the growth of the values. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            trailing (int | None, optional): The number of periods to sum the flows (EBIT, taxes)
                over, with the Total Equity and Total Debt averaged over the trailing + 1 period ends
                that open and close those periods, so trailing=1 equals the default average of the
                opening and closing balance. E.g. 4 with quarterly data gives the trailing twelve
                months (TTM). The window counts calendar periods, so a period without a report makes
                it NaN. Defaults to None.
            market_risk_premium (float | None, optional): The annual equity risk premium the Cost of Equity
                uses. Defaults to None, which takes the equity risk premium of each company's country
                (Damodaran's Total Equity Risk Premium, see the market risk premium) and, where that is
                not available, the benchmark's average return above the risk-free rate over the company's periods.
            method (str, optional): The measures to show. Options are: "standard" (Economic Value Added, the
                EVA and its components), "momentum" (Economic Value Added Momentum, also the Revenue of a year
                earlier and the EVA Momentum). Defaults to "standard".
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: DataFrame containing the EVA and its components: NOPAT, Invested Capital, the
            WACC, the Return on Invested Capital, the EVA Spread and the EVA, and with the momentum
            also the Prior Revenue and the Economic Value Added Momentum.

        Notes:
        - A positive EVA indicates that the company is generating returns in excess of its cost of
        capital, i.e. it is creating value for its capital providers. A negative EVA indicates the
        company is destroying value.
        - EBIT is the reported Operating Income, as in the other models of this module and the
        EBIT based ratios of the Ratios module.
        - The Corporate Tax Rate is the effective tax rate (Income Tax Expense / Income Before Tax)
        kept within 0 and 1, and 0 for a period without a pre-tax profit, the same rate the
        Weighted Average Cost of Capital uses.
        - Invested Capital is the sum of the average Total Equity and the average Total Debt over
        the period ends that open and close the period (the trailing + 1 period ends with
        `trailing` set), i.e. the capital employed over the course of the period rather than its
        closing balance, consistent with the Return on Invested Capital calculation in the Ratios
        module.
        - The Weighted Average Cost of Capital comes from
          the weighted average cost of capital, with the market risk premium given by
          `market_risk_premium` (by default the equity risk premium of the company's country)
          and the same `trailing`, so that it covers the span of the NOPAT (an annual rate for
          four trailing quarters).
        - EVA Momentum compares each period with the same period a year earlier (four quarters back
          with quarterly data), so a quarterly EVA Momentum without `trailing` is the change of one
          quarter's EVA over the revenue of that quarter a year before; trailing=4 gives the annual
          measure of Stewart. A period a year back without an EVA or revenue leaves it NaN.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["V", "MA", "HD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2022-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_economic_value_added().xs("Economic Value Added", level=1)
        ```

        Which returns:

        |    |        2022 |        2023 |        2024 |         2025 |
        |:---|------------:|------------:|------------:|-------------:|
        | HD | 1.51589e+10 | 1.23635e+10 | 1.2118e+10  |              |
        | MA | 8.7863e+09  | 9.8349e+09  | 1.15046e+10 |   1.3298e+10 |
        | V  | 1.1435e+10  | 1.30387e+10 | 1.5465e+10  |   1.5322e+10 |
        """
        check_option("method", method, ("standard", "momentum"))
        eva = {}

        income_tax_expense = trailing_sum(
            self._income_statement.loc[:, "Income Tax Expense", :], trailing
        )
        income_before_tax = trailing_sum(
            self._income_statement.loc[:, "Income Before Tax", :], trailing
        )
        # The invested capital of the return on invested capital of the Ratios module: averaged
        # over the period ends that open and close the (trailing) periods the NOPAT covers.
        period_ends = (trailing or 1) + 1
        total_equity = trailing_mean(
            self._balance_sheet_statement.loc[:, "Total Equity", :], period_ends
        )
        total_debt = trailing_mean(
            self._balance_sheet_statement.loc[:, "Total Debt", :], period_ends
        )

        ebit = self._earnings_before_interest_and_taxes(trailing)
        # The tax rate the WACC uses: kept within 0 and 1 and 0 without a pre-tax profit, so that a tax benefit does not lift NOPAT above EBIT and a loss year is not taxed at the ratio of two negatives.  # noqa: E501
        effective_tax_rate = wacc_model.get_corporate_tax_rate(
            income_tax_expense=income_tax_expense,
            income_before_tax=income_before_tax,
        )

        eva["Net Operating Profit After Taxes"] = (
            eva_model.get_net_operating_profit_after_taxes(
                ebit=ebit,
                effective_tax_rate=effective_tax_rate,
            )
        )

        eva["Invested Capital"] = eva_model.get_invested_capital(
            total_equity=total_equity,
            total_debt=total_debt,
        )

        # Full precision, so that the EVA is not charged a WACC rounded to the display rounding.
        eva["Weighted Average Cost of Capital"] = (
            self._weighted_average_cost_of_capital(
                trailing=trailing, market_risk_premium=market_risk_premium
            ).loc[:, "Weighted Average Cost of Capital", :]
        )

        invested_capital = eva["Invested Capital"]
        eva["Return on Invested Capital"] = eva[
            "Net Operating Profit After Taxes"
        ] / invested_capital.where(invested_capital > 0)
        eva["Economic Value Added Spread"] = eva_model.get_economic_value_added_spread(
            return_on_invested_capital=eva["Return on Invested Capital"],
            weighted_average_cost_of_capital=eva["Weighted Average Cost of Capital"],
        )

        eva["Economic Value Added"] = eva_model.get_economic_value_added(
            net_operating_profit_after_taxes=eva["Net Operating Profit After Taxes"],
            weighted_average_cost_of_capital=eva["Weighted Average Cost of Capital"],
            invested_capital=eva["Invested Capital"],
        )

        if method == "momentum":
            # A year back on calendar periods, so a period that is not reported is not skipped.
            year = 4 if self._quarterly else 1
            columns = eva["Economic Value Added"].columns
            revenue = trailing_sum(
                self._income_statement.loc[:, "Revenue", :], trailing
            )
            eva["Prior Revenue"] = (
                calendar_periods(revenue).shift(year, axis=1).reindex(columns=columns)
            )
            eva["Economic Value Added Momentum"] = (
                eva_model.get_economic_value_added_momentum(
                    economic_value_added=eva["Economic Value Added"],
                    prior_economic_value_added=calendar_periods(
                        eva["Economic Value Added"]
                    )
                    .shift(year, axis=1)
                    .reindex(columns=columns),
                    prior_revenue=eva["Prior Revenue"],
                )
            )

        return self._finalize_components(
            eva, rounding, growth, lag, standardize, transform=transform
        )

    @handle_errors
    def get_market_value_added(
        self,
        diluted: bool = True,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        trailing: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Market Value Added (MVA) shows the difference between a company's market value and the
        capital invested in it.

        Market Value Added (MVA) is the difference between a company's market value, that of both its equity
        and its debt, and all the capital that has been invested in it. It answers how much wealth the company
        has created for its investors over and above what they put in, as the market judges it today. Stewart
        (1991) introduced it next to the economic value added, as its market-priced counterpart: where the
        economic value added measures a single period's excess return over the cost of capital, the MVA reflects
        the market's verdict on all the economic value added it expects in the future, discounted to today.

        The formula for the Market Value Added is as follows:

        - Market Value of Equity = Share Price * Total Shares Outstanding
        - Invested Capital = Total Equity + Total Debt
        - MVA = (Market Value of Equity + Market Value of Debt) - Invested Capital

        Where Share Price is the closing price at the end of the fiscal period, Total Shares Outstanding the
        weighted average (diluted) shares of the income statement, Total Equity and Total Debt the balances of
        the balance sheet of that day and Market Value of Debt the book value of the Total Debt. With the debt at
        its book value on both sides, the MVA comes down to the market value of the equity minus its book value,
        in the reporting currency.

        A positive MVA means the market values the company above the capital invested in it, because it expects
        returns above the cost of capital; a negative one means the market expects the capital to earn less than
        it costs, so the company is worth less than was put in. The MVA grows when the company invests in projects
        that earn more than their cost of capital and when the market raises its expectations. As an amount it
        favours large companies, so divide it by the invested capital, or look at the price-to-book ratio and
        Tobin's Q, to compare companies of different sizes, and follow it over time next to the economic value
        added that should justify it.

        The MVA moves with the share price, so a market rally or sell-off can change it more than a year of
        operations does, and it measures expectations rather than results. The invested capital is the book
        value, which understates the capital put in wherever accounting has written it off: research and brand
        building expensed under IAS 38, accumulated losses, and goodwill impaired under IAS 36 all lower the book
        value and raise the MVA without any value being created. Stewart (1991) adds such items back as equity
        equivalents; this calculation takes the balance sheet as reported. The Total Equity includes the
        minority interests while the market value covers only the common shares, which lowers the MVA of
        companies with large minority stakes.

        Also known as: MVA, market value added.

        Args:
            diluted (bool, optional): Whether to use diluted shares in the calculation. Defaults to True.
            rounding (int, optional): The number of decimals to round the results to. Defaults to None.
            growth (bool, optional): Whether to calculate the growth of the values. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            trailing (int | None, optional): The number of periods the Invested Capital is averaged
                over. The window counts calendar periods, so a period without a report makes it
                NaN. Defaults to None, which uses the closing balances.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: DataFrame containing the MVA and its components.

        Notes:
        - The Market Value of Debt is approximated as the closing book value of Total Debt,
        the same simplification used in the Weighted Average Cost of Capital calculation
        elsewhere in this module.
        - The Market Value of Equity is the closing share price at the end of the fiscal period
        times the period's weighted average shares, and the Invested Capital is the Total
        Equity plus the Total Debt on the balance sheet of that day, so both sides of the MVA
        have the same date. With the debt at its book value on both sides, it cancels out:
        the MVA is the market value of equity minus the book Total Equity.
        - With `trailing` set, the Invested Capital is the average of the closing balances of
        the trailing periods, while the market values stay those at the end of the period.

        References:
        - Stern, Joel M., G. Bennett Stewart, and Donald H. Chew. "The EVA Financial
        Management System." Journal of Applied Corporate Finance, Vol. 8, No. 2, 1995, pp. 32-46.
        https://doi.org/10.1111/j.1745-6622.1995.tb00285.x
        - Stewart, G. Bennett. "The Quest for Value: A Guide for Senior Managers." HarperBusiness, 1991.
        - IFRS Foundation, IAS 36 Impairment of Assets:
        https://www.ifrs.org/issued-standards/list-of-standards/ias-36-impairment-of-assets/
        - IFRS Foundation, IAS 38 Intangible Assets:
        https://www.ifrs.org/issued-standards/list-of-standards/ias-38-intangible-assets/

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["LLY", "JNJ", "MRK"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_market_value_added().xs("Market Value Added", level=1)
        ```

        Which returns:

        |     |        2021 |        2022 |        2023 |        2024 |        2025 |
        |:----|------------:|------------:|------------:|------------:|------------:|
        | JNJ | 3.83418e+11 | 3.93774e+11 | 3.32543e+11 | 2.80894e+11 | 4.22872e+11 |
        | LLY | 2.4267e+11  | 3.2017e+11  | 5.15679e+11 | 6.83662e+11 | 9.3853e+11  |
        | MRK | 1.56255e+11 | 2.35977e+11 | 2.40039e+11 | 2.06407e+11 | 2.11225e+11 |
        """
        mva = {}

        share_prices = self._period_prices()

        average_shares = self._income_statement.loc[
            :,
            "Weighted Average Shares Diluted" if diluted else "Weighted Average Shares",
            :,
        ]

        # The invested capital on the balance sheet of the day the market value is taken on (an
        # average over the trailing periods only with `trailing` set), so both sides of the MVA
        # have the same date.
        total_equity = trailing_mean(
            self._balance_sheet_statement.loc[:, "Total Equity", :], trailing
        )
        total_debt = trailing_mean(
            self._balance_sheet_statement.loc[:, "Total Debt", :], trailing
        )

        market_cap = valuation_model.get_market_cap(
            share_price=share_prices,
            total_shares_outstanding=average_shares,
        )

        # A market value is a point-in-time quantity, so the closing balance of Total Debt is its proxy. With the invested capital at the same date, the debt cancels out and the MVA is the market value of equity minus the book Total Equity.  # noqa: E501
        market_value_of_debt = self._balance_sheet_statement.loc[:, "Total Debt", :]

        mva["Market Value of Equity"] = market_cap
        mva["Market Value of Debt"] = market_value_of_debt

        mva["Invested Capital"] = eva_model.get_invested_capital(
            total_equity=total_equity,
            total_debt=total_debt,
        )

        mva["Market Value Added"] = eva_model.get_market_value_added(
            market_value_of_equity=mva["Market Value of Equity"],
            market_value_of_debt=mva["Market Value of Debt"],
            invested_capital=mva["Invested Capital"],
        )

        return self._finalize_components(
            mva, rounding, growth, lag, standardize, transform=transform
        )

    @handle_errors
    def get_return_on_incremental_invested_capital(
        self,
        years: int = 1,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        trailing: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the Return on Incremental Invested Capital (ROIIC): the growth in after-tax
        operating profit over the capital invested to produce it.

        The Return on Incremental Invested Capital (ROIIC) is the growth in after-tax operating profit over the
        capital invested to produce it. Where the Return on Invested Capital measures the return on all the
        capital in place, ROIIC measures the return on the newest investments, which shows whether growth
        creates value: growth adds value only while the ROIIC exceeds the cost of capital (Koller, Goedhart and
        Wessels, 2020). It answers the question behind every plan to grow: does the next unit of capital earn as
        much as the capital already in the business, or is the company investing in ever weaker projects?

        The formula for the Return on Incremental Invested Capital is as follows:

        - NOPAT = EBIT * (1 - Tax Rate)
        - Invested Capital = Total Equity + Total Debt
        - ROIIC_t = (NOPAT_t - NOPAT_{t-n}) / (Invested Capital_{t-1} - Invested Capital_{t-1-n})

        Where n is the number of years and t the year, EBIT the reported Operating Income (summed over the
        trailing four quarters on quarterly data), Tax Rate the effective tax rate kept within 0 and 1, NOPAT the
        net operating profit after taxes, and Total Equity and Total Debt the balances at the end of the year.
        Following Mauboussin and Callahan (2014), the invested capital is lagged by a year: the capital invested
        in a year earns its profit in the years after. A longer span (such as 3 or 5 years) smooths the lumpy
        year-to-year changes. The result is a decimal, and NaN where the invested capital did not grow.

        An ROIIC above the cost of capital means the new investments create value and growth is worth pursuing; one
        below it means the company grows by investing at returns its investors could beat elsewhere, and an
        ROIIC well above the return on invested capital means the returns on the business are rising. Compare it
        with the weighted average cost of capital, with the return on invested capital, which it pulls towards
        itself over time, and with the economic value added, which turns the spread over the cost of capital into
        an amount.

        A single year's ROIIC swings wildly, as a small change in invested capital in the denominator can make
        it huge, and the NOPAT moves with the cycle, prices and one-off items that have nothing to do with the
        new capital: a recovery from a recession shows a high ROIIC on little investment. The invested capital
        is the book value, so acquisitions add their full price including goodwill while organic investment in
        research, brands or people, expensed under IAS 38, adds nothing, which makes companies that grow
        organically through the income statement show a high ROIIC. Buybacks lower the equity and with it the
        invested capital, and goodwill impairments under IAS 36 do the same without any capital being returned.
        Read it over several years and next to the growth in NOPAT, as a high ROIIC on a tiny investment says
        little about the room the company has to reinvest.

        For more information, see the following sources:

        - Mauboussin, M. J. and Callahan, D. (2014). "Calculating Return on Invested Capital."
          Credit Suisse Global Financial Strategies.
        - Koller, T., Goedhart, M. and Wessels, D. (2020). "Valuation: Measuring and Managing the
          Value of Companies." Wiley, 7th edition.
        - IFRS Foundation, IAS 36 Impairment of Assets:
          https://www.ifrs.org/issued-standards/list-of-standards/ias-36-impairment-of-assets/
        - IFRS Foundation, IAS 38 Intangible Assets:
          https://www.ifrs.org/issued-standards/list-of-standards/ias-38-intangible-assets/

        Also known as: ROIIC, incremental ROIC, return on new invested capital, RONIC.

        Args:
            years (int, optional): The number of years n the changes span, at least 1. Defaults to 1.
            rounding (int, optional): The number of decimals to round the results to. Defaults to None.
            growth (bool, optional): Whether to calculate the growth of the values. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            trailing (int | None, optional): The number of periods to sum the NOPAT over. The window
                counts calendar periods, so a period without a report makes it NaN. Defaults to None,
                which is 4 on quarterly data (a trailing twelve months, with every lag counted in
                years of four quarters) and single years on yearly data.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per ticker the Net Operating Profit After Taxes, the Change in NOPAT, the
            Invested Capital (a year earlier), the Change in Invested Capital and the Return on
            Incremental Invested Capital (a decimal).

        Notes:
        - The span of n years is set with years.
        - NOPAT and the Invested Capital are calculated as in the economic value added (the effective tax
        rate kept within 0 and 1, EBIT the reported Operating Income), with the Invested Capital at
        the period end rather than averaged, as its change is what was invested.
        - The ROIIC is NaN where the invested capital did not grow: a ratio on shrinking capital
        has no meaning as a return (a fall in NOPAT on less capital would show as a positive return).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["COST", "WMT", "TGT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_return_on_incremental_invested_capital().xs(
            "Return on Incremental Invested Capital", level=1
        )
        ```

        Which returns:

        |      |   2021 |   2022 |     2023 |    2024 |   2025 |
        |:-----|-------:|-------:|---------:|--------:|-------:|
        | COST |        |        |   0.0657 |  0.2493 |        |
        | TGT  |        |        |   1.3141 | -0.0469 |        |
        | WMT  |        |        |          |  0.264  |        |
        """
        validate_window("years", years, 1)
        trailing, periods_per_year = self._annual_trailing(trailing)
        span = years * periods_per_year

        nopat = self._net_operating_profit_after_taxes(trailing).reindex(self._tickers)
        closing_capital = self._rows(
            self._balance_sheet_statement, "Total Equity"
        ) + self._rows(self._balance_sheet_statement, "Total Debt")
        invested_capital = shift_periods(closing_capital, periods_per_year)

        components = {}
        components["Net Operating Profit After Taxes"] = nopat
        components["Change in NOPAT"] = nopat - shift_periods(nopat, span)
        components["Invested Capital"] = invested_capital
        components["Change in Invested Capital"] = invested_capital - shift_periods(
            closing_capital, periods_per_year + span
        )
        components["Return on Incremental Invested Capital"] = (
            eva_model.get_return_on_incremental_invested_capital(
                change_in_net_operating_profit_after_taxes=components[
                    "Change in NOPAT"
                ],
                change_in_invested_capital=components["Change in Invested Capital"],
            )
        )

        return self._finalize_components(
            components, rounding, growth, lag, standardize, transform=transform
        )

    @handle_errors
    def get_owner_earnings(
        self,
        method: Literal["total", "greenwald"] = "total",
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        trailing: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate Warren Buffett's owner earnings: the cash a business could pay its owners
        while keeping its competitive position and unit volume.

        Owner earnings are the cash a business could pay its owners while keeping its competitive position and
        unit volume. Warren Buffett defines them in the 1986 Berkshire Hathaway letter as the reported earnings
        plus depreciation, depletion and amortization and other non-cash charges, less the average yearly
        capital expenditure the business needs to keep its position (and any additional working capital that
        requires).

        The formula for the owner earnings is as follows:

            - Owner Earnings = Net Income + Depreciation and Amortization - Maintenance Capital
              Expenditure - Change in Working Capital
            - Owner Earnings per Share = Owner Earnings / Weighted Average Shares Diluted

        The statements do not split the capital expenditure into maintenance and growth, which
        Buffett himself calls a guess. There are two estimates of the maintenance part:

            - Total: all the capital expenditure, the conservative estimate (owner earnings then
              differ from the free cash flow only by the non-cash items other than depreciation).
            - Greenwald: the capital expenditure minus the growth capital expenditure, the
              investment the growth in revenue required at the company's ratio of property, plant
              and equipment to revenue a year earlier (Greenwald et al., 2001), at least 0.

        The formula for Greenwald's maintenance capital expenditure is as follows, with t-1 a
        year earlier:

            - Maintenance Capital Expenditure = max(Capital Expenditure - PPE(t-1) / Revenue(t-1) *
              max(Change in Revenue, 0), 0)

        A higher owner earnings figure means more cash could be paid out without shrinking the business, so it is the
        figure to set against the price. The Total and Greenwald estimates bracket it: Total gives the lower figure,
        and Greenwald the same or a higher one, since it takes the growth capital expenditure out of the capital
        expenditure. The gap between the two is the growth spending the Greenwald estimate assumes, so a company that
        invests heavily in growth looks much better on Greenwald than on Total, and the Greenwald figure depends on
        that assumption.

        For more information, see the following sources:

        - Buffett, W. E. (1986). "Chairman's Letter." Berkshire Hathaway Inc. Annual Report 1986,
          appendix on purchase-price accounting adjustments and owner earnings.
        - Greenwald, B. C. N., Kahn, J., Sonkin, P. D. and van Biema, M. (2001). "Value Investing:
          From Graham to Buffett and Beyond." Wiley, chapter 6.

        Also known as: owner earnings, Buffett owner earnings, maintenance free cash flow.

        Args:
            method (str, optional): The estimate of the maintenance capital expenditure. Options are: "total" (all
                the capital expenditure), "greenwald" (the capital expenditure minus the growth capital expenditure,
                Greenwald et al., 2001). Defaults to "total".
            rounding (int, optional): The number of decimals to round the results to. Defaults to None.
            growth (bool, optional): Whether to calculate the growth of the values. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            trailing (int | None, optional): The number of periods to sum the flows over. The window
                counts calendar periods, so a period without a report makes it NaN. Defaults to None,
                which uses single periods (per quarter on quarterly data).
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per ticker the Net Income, Depreciation and Amortization, Capital
            Expenditure, Maintenance Capital Expenditure, Change in Working Capital, Owner Earnings
            and Owner Earnings per Share.

        Notes:
        - The Change in Working Capital is that of the cash flow statement with its sign turned, so
        an increase in working capital (a use of cash) is positive and lowers the owner earnings.
        - Depreciation and Amortization is that of the cash flow statement; other non-cash charges
        (such as share-based compensation) are not added back, as Buffett adds back only the
        charges that do not reflect an economic cost.
        - With Greenwald's estimate on quarterly data, the change in revenue is measured against
          the same period a year earlier and divided over the four quarters of that year when
          `trailing` is not set.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["KO", "PEP", "MDLZ"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_owner_earnings().xs("Owner Earnings", level=1)
        ```

        Which returns:

        |      |       2021 |      2022 |      2023 |      2024 |      2025 |
        |:-----|-----------:|----------:|----------:|----------:|----------:|
        | KO   | 1.1181e+10 | 8.713e+09 | 9.144e+09 | 3.408e+09 | 4.837e+09 |
        | MDLZ | 3.799e+09  | 2.405e+09 | 4.553e+09 | 3.557e+09 | 1.556e+09 |
        | PEP  | 6.926e+09  | 6.095e+09 | 6.737e+09 | 6.379e+09 | 6.358e+09 |
        """
        method = method.lower()
        check_option("method", method, ("total", "greenwald"))
        periods_per_year = 4 if self._quarterly else 1

        def flow(statement: pd.DataFrame, row: str) -> pd.DataFrame:
            return trailing_sum(self._rows(statement, row), trailing)

        capital_expenditure = -flow(self._cash_flow_statement, "Capital Expenditure")

        if method == "total":
            maintenance_capital_expenditure = capital_expenditure
        else:
            revenue = self._rows(self._income_statement, "Revenue")
            # The change in revenue over the window the capital expenditure covers: compared with a year earlier, a year's change divided over its quarters for a single quarter.  # noqa: E501
            window = trailing or 1
            yearly_revenue = trailing_sum(revenue, periods_per_year)
            change_in_revenue = (
                (yearly_revenue - shift_periods(yearly_revenue, periods_per_year))
                * window
                / periods_per_year
            )
            ppe_to_revenue = shift_periods(
                self._rows(
                    self._balance_sheet_statement, "Property, Plant and Equipment"
                )
                / yearly_revenue.where(yearly_revenue > 0),
                periods_per_year,
            )
            maintenance_capital_expenditure = (
                intrinsic_model.get_greenwald_maintenance_capital_expenditure(
                    capital_expenditure=capital_expenditure,
                    property_plant_and_equipment_to_revenue=ppe_to_revenue,
                    change_in_revenue=change_in_revenue,
                )
            )

        components = {}
        components["Net Income"] = flow(self._income_statement, "Net Income")
        components["Depreciation and Amortization"] = flow(
            self._cash_flow_statement, "Depreciation and Amortization"
        )
        components["Capital Expenditure"] = capital_expenditure
        components["Maintenance Capital Expenditure"] = maintenance_capital_expenditure
        components["Change in Working Capital"] = -flow(
            self._cash_flow_statement, "Change in Working Capital"
        )
        components["Owner Earnings"] = intrinsic_model.get_owner_earnings(
            net_income=components["Net Income"],
            depreciation_and_amortization=components["Depreciation and Amortization"],
            maintenance_capital_expenditure=maintenance_capital_expenditure,
            change_in_working_capital=components["Change in Working Capital"],
        )
        components["Owner Earnings per Share"] = components["Owner Earnings"] / (
            self._rows(self._income_statement, "Weighted Average Shares Diluted")
        )

        return self._finalize_components(
            components, rounding, growth, lag, standardize, transform=transform
        )

    @handle_errors
    def get_normalized_earnings(
        self,
        method: Literal["margin", "return_on_capital", "average"] = "margin",
        window: int = 5,
        diluted: bool = True,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        trailing: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Normalized earnings show what a company earns in a typical year of its business cycle, rather
        than in the boom or bust of the latest year, the earnings to value a cyclical company on.

        Normalized earnings are what a company earns in a typical year of its business cycle, rather than in
        the boom or bust of the latest year, and they are the earnings to value a cyclical company on. A steel
        maker, chip maker or airline at the top of its cycle reports earnings that a multiple or a DCF should
        not carry forward, and at the bottom a loss that leaves no earnings to value.

        Damodaran (2012, chapter 22) normalizes such earnings over a whole cycle in three ways, which Graham and
        Dodd (1934) already did with the average earnings of seven to ten years:

        - The average margin over the cycle times the current revenue, which keeps the growth of the
          company over the cycle and suits a company whose margins swing with the cycle.
        - The average return on capital over the cycle times the capital at the start of the period,
          which also keeps the growth and suits a company whose capital grew over the cycle.
        - The average earnings over the cycle, which suits a company that did not grow over it.

        The formula for the average margin is as follows:

        - Normalized Operating Income = mean(Operating Income / Revenue) * Revenue
        - Normalized Net Income = mean(Net Income / Revenue) * Revenue
        - Normalized EPS = Normalized Net Income / Weighted Average Shares Diluted

        The formula for the average return on capital is as follows, with Beginning Invested Capital and
        Beginning Shareholder Equity those at the start of the period:

        - Normalized Operating Income = mean(Operating Income / Beginning Invested Capital) * Beginning
          Invested Capital
        - Normalized Net Income = mean(Net Income / Beginning Shareholder Equity) * Beginning Shareholder
          Equity

        The formula for the average earnings is as follows:

        - Normalized Operating Income = mean(Operating Income)
        - Normalized Net Income = mean(Net Income)

        A higher normalized figure means the company earns more in a typical year of its cycle than its latest reported
        earnings show. A normalized figure above the reported one means the latest year is below the cycle average, a
        trough, and one below it means a peak, so compare the two with the company's own cycle. The average-earnings
        method suits a company that did not grow over the cycle, while the margin and return methods keep its growth,
        and each is only as good as the years it averages over.

        For more information, see the following sources:

        - Damodaran, A. (2012). "Investment Valuation." Wiley, 3rd edition, chapter 22.
        - Graham, B. and Dodd, D. L. (1934). "Security Analysis." McGraw-Hill, chapter 37.

        Also known as: normalised earnings, mid-cycle earnings, cyclically adjusted earnings.

        Args:
            method (str, optional): How the earnings are normalized. Options are: "margin" (the average
                margin times the revenue), "return_on_capital" (the average return on capital times the
                capital), "average" (the average earnings). Defaults to "margin".
            window (int, optional): The years of the cycle the averages cover, at least 2. At least
                three years (or the whole window when shorter) are needed. Defaults to 5.
            diluted (bool, optional): Whether the Normalized EPS uses the diluted shares. Defaults to True.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the values. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            trailing (int | None, optional): The number of periods to sum the earnings and revenue over.
                The window counts calendar periods, so a period without a report makes it NaN. Defaults
                to None, which is 4 (a trailing year) with quarterly data and a single year with yearly data.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per ticker the scale of the method (Revenue, or the Invested Capital and
            Shareholder Equity at the start of the period), the Operating Income and Net Income, their
            normalized values and the Normalized EPS.

        Notes:
        - Each mean covers the window up to and including the period, so no period uses later
          figures.
        - The Operating Income is the reported operating income, as in the other models of this module.
        - The Invested Capital is the Total Equity plus the Total Debt, as in the economic value added,
          and the Shareholder Equity excludes the minority interests, as the Net Income is the income
          of the shareholders. A margin or return on a revenue or capital that is not positive counts
          as missing.
        - With quarterly data the window covers `window` years of quarters, each a trailing year, so
          that the seasons do not move the average.
        - The statements start at `start_date`, so the first periods average fewer years; a start
          date a cycle before the first period of interest gives every period its full window.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["X", "NUE", "STLD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2016-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_normalized_earnings().loc[:, "2021":].xs(
            "Normalized Operating Income", level=1
        )
        ```

        Which returns:

        |      |        2021 |        2022 |        2023 |        2024 |          2025 |
        |:-----|------------:|------------:|------------:|------------:|--------------:|
        | NUE  | 4.76162e+09 | 6.74758e+09 | 5.9373e+09  | 5.3169e+09  |   5.63271e+09 |
        | STLD | 2.48048e+09 | 3.51991e+09 | 3.0545e+09  | 2.90834e+09 |   2.98828e+09 |
        | X    | 1.11321e+09 | 1.60929e+09 | 1.50028e+09 | 1.28996e+09 |               |
        """
        check_option("method", method, ("margin", "return_on_capital", "average"))
        validate_window("window", window, 2)
        trailing, periods_per_year = self._annual_trailing(trailing)
        cycle = window * periods_per_year

        def flow(statement: pd.DataFrame, row: str) -> pd.DataFrame:
            return calendar_periods(trailing_sum(self._rows(statement, row), trailing))

        components = {}
        operating_income = calendar_periods(
            self._earnings_before_interest_and_taxes(trailing)
        )
        net_income = flow(self._income_statement, "Net Income")

        if method == "margin":
            revenue = flow(self._income_statement, "Revenue")
            components["Revenue"] = revenue
            scales = (revenue, revenue)
        elif method == "return_on_capital":
            # The capital at the start of the (trailing) period, which the earnings are a return on.
            balance = self._balance_sheet_statement
            start = trailing or 1
            components["Invested Capital"] = calendar_periods(
                self._rows(balance, "Total Equity") + self._rows(balance, "Total Debt")
            ).shift(start, axis=1)
            components["Shareholder Equity"] = calendar_periods(
                self._rows(balance, "Total Shareholder Equity")
            ).shift(start, axis=1)
            scales = (components["Invested Capital"], components["Shareholder Equity"])
        else:
            scales = (None, None)

        components["Operating Income"] = operating_income
        components["Normalized Operating Income"] = (
            earnings_model.get_normalized_earnings(
                income=operating_income,
                scale=scales[0],
                window=cycle,
                min_periods=min(window, 3) * periods_per_year,
            )
        )
        components["Net Income"] = net_income
        components["Normalized Net Income"] = earnings_model.get_normalized_earnings(
            income=net_income,
            scale=scales[1],
            window=cycle,
            min_periods=min(window, 3) * periods_per_year,
        )
        shares = calendar_periods(
            self._rows(
                self._income_statement,
                (
                    "Weighted Average Shares Diluted"
                    if diluted
                    else "Weighted Average Shares"
                ),
            )
        )
        components["Normalized EPS"] = components[
            "Normalized Net Income"
        ] / shares.where(shares > 0)

        # Back on the reported periods, as every other model.
        periods = self._income_statement.columns
        return self._finalize_components(
            {
                name: frame.reindex(columns=periods)
                for name, frame in components.items()
            },
            rounding,
            growth,
            lag,
            standardize,
            transform=transform,
        )

    @handle_errors
    def get_lintner_dividend_model(
        self,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Lintner's dividend model shows the payout ratio a company aims for and how fast it moves its
        dividend towards that target when its earnings change.

        Lintner's dividend model describes how companies set their dividends: they aim for a target share of
        the earnings, but move the dividend only part of the way to that target each year, so that they rarely
        have to cut it again. Lintner (1956) found this pattern when he interviewed the managers of 28
        companies. Regressing the yearly change in the dividends on the earnings and the dividends of the year
        before estimates both parts.

        Fama and Babiak (1968) confirmed the model on 392 companies, and Brav, Graham, Harvey and
        Michaely (2005) found that managers still smooth dividends this way, while share buybacks
        take the role of the flexible payout.

        The formula for Lintner's dividend model is as follows:

            - Dividends_t - Dividends(t-1) = a + b * Net Income_t - c * Dividends(t-1) + e_t
            - Speed of Adjustment = c
            - Target Payout Ratio = b / c

        A speed of adjustment close to 1 means the dividend follows the earnings each year, and one close to 0 means
        the dividend is smooth and hardly reacts to them. The target payout ratio is the long-run share of earnings
        the company aims for, so a payout that sits below it is one the dividend has yet to close the gap on over the
        years. Lintner's companies had a speed of about 0.3 and a target of about 0.5, so read the estimates against
        the company's own history and not against these figures.

        For more information, see the following sources:

        - Lintner, J. (1956). "Distribution of Incomes of Corporations Among Dividends, Retained
          Earnings, and Taxes." The American Economic Review, 46(2), 97-113.
        - Fama, E. F. and Babiak, H. (1968). "Dividend Policy: An Empirical Analysis." Journal of the
          American Statistical Association, 63(324), 1132-1161.
        - Brav, A., Graham, J. R., Harvey, C. R. and Michaely, R. (2005). "Payout Policy in the 21st
          Century." Journal of Financial Economics, 77(3), 483-527.

        Also known as: partial adjustment model of dividends, dividend smoothing, target payout ratio.

        Args:
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per ticker (rows) the Intercept, Earnings Coefficient, Speed of Adjustment,
            Target Payout Ratio, R Squared and number of Observations of the least-squares fit
            over every year of the statements.

        Notes:
        - The dividends are the Dividends Paid of the cash flow statement (as a positive amount) and
          the earnings the Net Income, both of the whole company, as in Lintner's study.
        - The model is fitted on yearly figures: with quarterly data, on the trailing years that end
          every fourth quarter back from the latest one, so the years do not overlap.
        - The fit needs at least four years with a dividend change and earnings, and gives a stable
          estimate only with ten or more, so a `start_date` well before today is needed. A company
          that pays no dividend gives a speed of zero and no target payout.
        - There is no Target Payout Ratio when the speed of adjustment is zero or less or the earnings
          coefficient negative, since the ratio of the two would not be a payout the company aims for.
        - A dividend that grows by a steady amount each year, whatever the earnings do, ends up in the
          Intercept with a speed of adjustment near zero and no Target Payout Ratio, as for JNJ and KO
          below; a low R Squared says the model does not describe the
          company's dividend policy.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["JNJ", "PG", "KO"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2005-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_lintner_dividend_model()
        ```

        Which returns:

        |     |   Intercept |   Earnings Coefficient |   Speed of Adjustment |   Target Payout Ratio |   R Squared |   Observations |
        |:----|------------:|-----------------------:|----------------------:|----------------------:|------------:|---------------:|
        | JNJ | 4.99995e+08 |                -0.0008 |                0.007  |                       |      0.0214 |             21 |
        | KO  | 2.2009e+08  |                 0.0044 |               -0.009  |                       |      0.1177 |             21 |
        | PG  | 4.97458e+08 |                 0.0137 |                0.0482 |                0.2843 |      0.138  |             21 |
        """
        dividends = -calendar_periods(
            self._rows(self._cash_flow_statement, "Dividends Paid")
        )
        net_income = calendar_periods(self._rows(self._income_statement, "Net Income"))

        if self._quarterly:
            # Trailing years ending every fourth quarter back from the latest, so they do not overlap.
            dividends = trailing_sum(dividends, 4).iloc[:, ::-4].iloc[:, ::-1]
            net_income = trailing_sum(net_income, 4).loc[:, dividends.columns]

        results = pd.DataFrame(
            {
                ticker: earnings_model.get_lintner_dividend_model(
                    dividends=dividends.loc[ticker], earnings=net_income.loc[ticker]
                )
                for ticker in self._tickers
            }
        ).T

        warn_about_short_histories(
            results["Speed of Adjustment"].notna(),
            results["Observations"],
            "Lintner dividend model",
            "its three coefficients are fitted on the yearly changes of the dividends and need "
            f"{earnings_model.LINTNER_MINIMUM_OBSERVATIONS} years of them with the earnings",
            "Pass an earlier start_date.",
            needed=earnings_model.LINTNER_MINIMUM_OBSERVATIONS,
        )

        return apply_rounding(
            results, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_relative_valuation(
        self,
        method: Literal[
            "price_to_earnings", "price_to_book", "price_to_sales"
        ] = "price_to_earnings",
        growth_years: int = 3,
        diluted: bool = True,
        trailing: int | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Relative valuation by regression shows the multiple each company would trade at given its
        growth, payout and risk, and how far its actual multiple lies above or below that.

        Relative valuation by regression estimates the multiple each company would trade at given its growth,
        payout and risk. Comparing a company's P/E with the average of its peers ignores that a company with
        higher growth, a higher payout or lower risk deserves a higher multiple. Damodaran (2012, chapters 18 to
        20) therefore regresses the multiple of every company in a market or sector on the fundamentals that
        drive it in a discounted cash flow model, and compares each company with the multiple the regression
        predicts for its fundamentals. The regression runs per period across the Toolkit's tickers:

        - Price-to-Earnings on the expected growth, the payout ratio and the beta.
        - Price-to-Book on the return on equity, the expected growth, the payout ratio and the beta.
        - Price-to-Sales on the net profit margin, the expected growth, the payout ratio and the beta.

        The formula for the relative valuation is as follows:

        - Multiple_i = a + sum(j=1..k, b_j * Fundamental_{j,i}) + e_i
        - Predicted Multiple_i = a + sum(j=1..k, b_j * Fundamental_{j,i})
        - Mispricing_i = (Multiple_i - Predicted Multiple_i) / Predicted Multiple_i

        The regression of the $$Multiple_i$$ is fitted by least squares across the companies of each period.

        A negative mispricing means the company trades below what the others' pricing of its
        fundamentals implies. The regression is only as good as its universe: Damodaran runs it on
        hundreds or thousands of companies, and the coefficients of a handful of tickers are unstable,
        so the R Squared and number of Observations come with every period.

        For more information, see the following sources:

        - Damodaran, A. (2012). "Investment Valuation." Wiley, 3rd edition, chapters 18 to 20.
        - Damodaran, A. (2006). "Damodaran on Valuation." Wiley, 2nd edition, chapter 8.

        Also known as: relative valuation regression, market regression, sector regression, fair multiple.

        Args:
            method (str, optional): The multiple to explain. Options are: "price_to_earnings" (the P/E on
                the growth, payout and beta), "price_to_book" (the P/B on the return on equity, growth,
                payout and beta), "price_to_sales" (the P/S on the net profit margin, growth, payout and
                beta). Defaults to "price_to_earnings".
            growth_years (int, optional): The years over which the Expected Growth, the compound growth
                of the revenue, is measured, at least 1. Defaults to 3.
            diluted (bool, optional): Whether the market value uses the diluted shares. Defaults to True.
            trailing (int | None, optional): The number of periods to sum the flows (Net Income, Revenue,
                Dividends) over and the beta's daily returns cover. The window counts calendar periods,
                so a period without a report makes it NaN. Defaults to None, which is 4 (a trailing year)
                with quarterly data and a single year with yearly data.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per ticker and period the multiple, the fundamentals, the Predicted multiple
            and the Mispricing, and under "Regression" the Intercept, the coefficient of every
            fundamental, the R Squared and the Observations of each period's fit.

        Notes:
        - The market value is the closing share price at the end of the fiscal period times the
          period's weighted average shares, as in the other models of this module.
        - The Expected Growth is the compound annual growth of the revenue over `growth_years`
          years up to the period. Damodaran uses the analysts' expected growth in earnings, which
          needs estimates for every company; the revenue growth is available for all of them and
          is not distorted by one-off items in the earnings.
        - The Payout Ratio is the Dividends Paid over the Net Income, and the Return on Equity the Net
          Income over the shareholder equity at the start of the period. A company with a loss has
          no P/E, payout ratio or return on equity, and a company without positive book equity no
          P/B, so it is left out of the fit of that period; it still gets a predicted multiple where
          its fundamentals are known.
        - The Beta is that of the daily returns within the period against the benchmark, as in
          the weighted average cost of capital.
        - A period needs more companies with every value than coefficients plus one; with fewer the
          fit and predictions are NaN.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["KO", "PEP", "MDLZ", "HSY", "GIS", "KHC", "K", "CPB"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_relative_valuation().loc[:, "2024"]
        ```

        Which returns:

        |            |                             |     2024 |
        |:-----------|:----------------------------|---------:|
        | CPB        | Price-to-Earnings           |  24.7354 |
        | CPB        | Expected Growth             |   0.0437 |
        | CPB        | Payout Ratio                |   0.7848 |
        | CPB        | Beta                        |  -0.1615 |
        | CPB        | Predicted Price-to-Earnings |  25.1809 |
        | CPB        | Mispricing                  |  -0.0177 |
        | GIS        | Price-to-Earnings           |  13.0255 |
        | GIS        | Expected Growth             |   0.0086 |
        | GIS        | Payout Ratio                |   0.5859 |
        | GIS        | Beta                        |  -0.2218 |
        | GIS        | Predicted Price-to-Earnings |  18.4263 |
        | GIS        | Mispricing                  |  -0.2931 |
        | HSY        | Price-to-Earnings           |  15.5141 |
        | HSY        | Expected Growth             |   0.0768 |
        | HSY        | Payout Ratio                |   0.4884 |
        | HSY        | Beta                        |   0.0874 |
        | HSY        | Predicted Price-to-Earnings |  16.1007 |
        | HSY        | Mispricing                  |  -0.0364 |
        | K          | Price-to-Earnings           |  20.912  |
        | K          | Expected Growth             |  -0.0349 |
        | K          | Payout Ratio                |   0.5778 |
        | K          | Beta                        |  -0.3181 |
        | K          | Predicted Price-to-Earnings |  16.4525 |
        | K          | Mispricing                  |   0.2711 |
        | KHC        | Price-to-Earnings           |  13.5846 |
        | KHC        | Expected Growth             |  -0.0025 |
        | KHC        | Payout Ratio                |   0.7037 |
        | KHC        | Beta                        |   0.101  |
        | KHC        | Predicted Price-to-Earnings |  15.1732 |
        | KHC        | Mispricing                  |  -0.1047 |
        | KO         | Price-to-Earnings           |  25.2999 |
        | KO         | Expected Growth             |   0.0678 |
        | KO         | Payout Ratio                |   0.7863 |
        | KO         | Beta                        |   0.0507 |
        | KO         | Predicted Price-to-Earnings |  23.5547 |
        | KO         | Mispricing                  |   0.0741 |
        | MDLZ       | Price-to-Earnings           |  17.4488 |
        | MDLZ       | Expected Growth             |   0.0826 |
        | MDLZ       | Payout Ratio                |   0.5094 |
        | MDLZ       | Beta                        |   0.1636 |
        | MDLZ       | Predicted Price-to-Earnings |  15.8118 |
        | MDLZ       | Mispricing                  |   0.1035 |
        | PEP        | Price-to-Earnings           |  21.9965 |
        | PEP        | Expected Growth             |   0.0494 |
        | PEP        | Payout Ratio                |   0.7548 |
        | PEP        | Beta                        |   0.0216 |
        | PEP        | Predicted Price-to-Earnings |  21.817  |
        | PEP        | Mispricing                  |   0.0082 |
        | Regression | Intercept                   |  -0.7743 |
        | Regression | Expected Growth             |  77.5695 |
        | Regression | Payout Ratio                |  25.3281 |
        | Regression | Beta                        | -16.6498 |
        | Regression | R Squared                   |   0.6487 |
        | Regression | Observations                |   8      |
        """
        check_option(
            "method", method, ("price_to_earnings", "price_to_book", "price_to_sales")
        )
        validate_window("growth_years", growth_years, 1)
        trailing, periods_per_year = self._annual_trailing(trailing)
        columns = self._balance_sheet_statement.columns

        def flow(statement: pd.DataFrame, row: str) -> pd.DataFrame:
            return self._calendar_sum(statement, row, trailing)

        revenue = flow(self._income_statement, "Revenue")
        net_income = flow(self._income_statement, "Net Income")
        profitable = net_income.where(net_income > 0)
        equity = calendar_periods(
            self._rows(self._balance_sheet_statement, "Total Shareholder Equity")
        )
        shares = self._rows(
            self._income_statement,
            "Weighted Average Shares Diluted" if diluted else "Weighted Average Shares",
        )
        market_value = (self._period_prices() * shares).reindex(columns=columns)

        span = growth_years * periods_per_year
        earlier_revenue = revenue.shift(span, axis=1)
        fundamentals = {
            "Expected Growth": (
                revenue / earlier_revenue.where(earlier_revenue > 0)
            ).where(revenue > 0)
            ** (1 / growth_years)
            - 1,
            "Payout Ratio": -flow(self._cash_flow_statement, "Dividends Paid").fillna(0)
            / profitable,
            "Beta": self._beta_per_period(str(columns[0]), str(columns[-1]), trailing)
            .T.reindex(index=self._tickers)
            .reindex(columns=columns),
        }
        if method == "price_to_earnings":
            name, multiple = "Price-to-Earnings", market_value / profitable.reindex(
                columns=columns
            )
        elif method == "price_to_book":
            name = "Price-to-Book"
            fundamentals = {
                "Return on Equity": net_income
                / equity.shift(trailing or 1, axis=1)
                .where(lambda frame: frame > 0)
                .where(net_income > 0),
                **fundamentals,
            }
            book = equity.reindex(columns=columns)
            multiple = market_value / book.where(book > 0)
        else:
            name = "Price-to-Sales"
            fundamentals = {
                "Net Profit Margin": net_income / revenue.where(revenue > 0),
                **fundamentals,
            }
            sales = revenue.reindex(columns=columns)
            multiple = market_value / sales.where(sales > 0)

        fundamentals = {
            key: frame.reindex(index=self._tickers, columns=columns).astype(float)
            for key, frame in fundamentals.items()
        }
        multiple = multiple.reindex(index=self._tickers, columns=columns).astype(float)

        predictions, fits = {}, {}
        for period in columns:
            predicted, fit = peers_model.get_relative_valuation_regression(
                multiple=multiple[period],
                fundamentals=pd.DataFrame(
                    {key: frame[period] for key, frame in fundamentals.items()}
                ),
            )
            predictions[period], fits[period] = predicted, fit

        predicted = pd.DataFrame(predictions)
        components = {
            name: multiple,
            **fundamentals,
            f"Predicted {name}": predicted,
            "Mispricing": (multiple - predicted) / predicted.where(predicted > 0),
        }
        result = (
            concat_frames(components).swaplevel(0, 1).reindex(self._tickers, level=0)
        )
        regression = pd.DataFrame(fits)
        regression.index = pd.MultiIndex.from_product(
            [["Regression"], regression.index]
        )
        result = pd.concat([result, regression]).dropna(axis=1, how="all")

        return apply_rounding(
            slice_periods(result, self._start_date, self._end_date),
            rounding if rounding is not None else self._rounding,
        )

    @handle_errors
    def get_unlevered_beta(
        self,
        method: Literal["hamada", "harris_pringle", "miles_ezzell"] = "hamada",
        debt_beta: float = 0.0,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        trailing: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the unlevered (asset) beta: the beta each company's shares would have without
        debt, its business risk apart from its financial leverage, with the formula of Hamada
        (1972), Harris and Pringle (1985) or Miles and Ezzell (1985).

        The unlevered or asset beta is the beta a company's shares would have without debt: the risk of its
        business alone. The beta of the shares measures the risk of the business and the risk its debt adds on
        top: the more debt, the more the shareholders' returns swing with those of the business. Removing the
        effect of the debt gives a beta that can be compared across companies with different amounts of debt,
        averaged over an industry and relevered at a company's own leverage (Damodaran's bottom-up beta).

        The formulas differ in what they assume about the debt policy, and with it about the risk
        of the tax shields the debt brings (Fernandez, 2004). All of them can take a debt beta, the beta of the
        debt itself, which is close to zero for investment grade debt; a debt beta above zero suits companies whose
        debt trades well below investment grade, as its holders then share the business risk.

        The Hamada Unlevered Beta assumes a fixed amount of debt, whose tax shields are as risky as the debt itself.
        Hamada (1972) combined the capital structure theory of Modigliani and Miller with the Capital Asset Pricing
        Model to separate the business risk from the financial risk in the beta of the shares.

        The formula for the Hamada Unlevered Beta starts from the Debt to Equity, the Total Debt over the market
        value of the equity:

        - Debt to Equity = Total Debt / Market Value of Equity

        It removes the leverage from the Levered Beta, the regression beta of the shares against the benchmark,
        with the Tax Rate shielding part of the debt and $$beta_D$$ the debt beta:

        - Unlevered Beta = (Levered Beta + beta_D * (1 - Tax Rate) * Debt to Equity) /
          (1 + (1 - Tax Rate) * Debt to Equity)

        With a debt beta of zero this is the familiar Unlevered Beta = Levered Beta / ($$1 + (1 - Tax Rate) * Debt$$ to
        Equity). It gives a higher unlevered beta than the Harris-Pringle and Miles-Ezzell formulas for the same
        leverage (with a debt beta below the Levered Beta), as it counts the debt net of its tax shield.

        The Harris-Pringle Unlevered Beta assumes that the company keeps its debt at a fixed share of its value,
        so that the debt and its tax shields rise and fall with the value of the business and
        the tax shields are as risky as the assets (Harris and Pringle, 1985). The tax rate then drops out.

        The formula for the Harris-Pringle Unlevered Beta starts from the Debt to Equity, the Total Debt over the
        market value of the equity:

        - Debt to Equity = Total Debt / Market Value of Equity

        It removes the leverage from the Levered Beta, the regression beta of the shares against the benchmark,
        with $$beta_D$$ the debt beta:

        - Unlevered Beta = (Levered Beta + beta_D * Debt to Equity) / (1 + Debt to Equity)

        With a debt beta of zero this is the "practitioners'" formula of Fernandez (2004). It gives a lower unlevered
        beta than the Hamada and Miles-Ezzell formulas for the same leverage.

        The Miles-Ezzell Unlevered Beta assumes that the company rebalances its debt to a target share of its value
        once a year: the tax shield of the coming year is known and as risky as the debt, those of later years as
        risky as the assets (Miles and Ezzell, 1980, 1985).

        The formula for the Miles-Ezzell Unlevered Beta starts from the Debt to Equity, the Total Debt over the
        market value of the equity:

        - Debt to Equity = Total Debt / Market Value of Equity

        The tax shield of the coming year enters through x, with the Tax Rate and the Cost of Debt:

        - x = 1 - Tax Rate * Cost of Debt / (1 + Cost of Debt)

        It removes the leverage from the Levered Beta, the regression beta of the shares against the benchmark,
        with $$beta_D$$ the debt beta:

        - Unlevered Beta = (Levered Beta + beta_D * x * Debt to Equity) / (1 + x * Debt to Equity)

        As x lies just below 1, the Miles-Ezzell Unlevered Beta lies between the Hamada and the Harris-Pringle
        Unlevered Beta, close to the Harris-Pringle Unlevered Beta.

        For more information, see the following sources:

        - Hamada Unlevered Beta: Hamada, R. S. (1972). "The Effect of the Firm's Capital Structure on the Systematic
          Risk of Common Stocks." The Journal of Finance, 27(2), 435-452.
        - Hamada Unlevered Beta: Damodaran, A. (2012). "Investment Valuation." Wiley, 3rd edition, chapter 8.
        - Harris-Pringle Unlevered Beta: Harris, R. S. and Pringle, J. J. (1985). "Risk-Adjusted Discount Rates:
          Extensions from the Average-Risk Case." Journal of Financial Research, 8(3), 237-244.
        - Miles-Ezzell Unlevered Beta: Miles, J. A. and Ezzell, J. R. (1980). "The Weighted Average Cost of
          Capital, Perfect Capital Markets, and Project Life: A Clarification." Journal of Financial and
          Quantitative Analysis, 15(3), 719-730.
        - Miles-Ezzell Unlevered Beta: Miles, J. A. and Ezzell, J. R. (1985). "Reformulating Tax Shield Valuation:
          A Note." The Journal of Finance, 40(5), 1485-1492.
        - Hamada Unlevered Beta, Harris-Pringle Unlevered Beta, Miles-Ezzell Unlevered Beta: Fernandez, P. (2004).
          "The Value of Tax Shields Is NOT Equal to the Present Value of Tax Shields." Journal of Financial
          Economics, 73(1), 145-165.

        Also known as:
        - Hamada Unlevered Beta: Hamada equation, asset beta, unlevered beta, business risk beta
        - Harris-Pringle Unlevered Beta: Harris-Pringle beta, practitioners' beta, Fernandez beta
        - Miles-Ezzell Unlevered Beta: Miles-Ezzell beta

        Args:
            method (str, optional): The unlevering formula. Options are: "hamada" (Hamada Unlevered Beta, a
                fixed amount of debt), "harris_pringle" (Harris-Pringle Unlevered Beta, debt at a fixed share of
                the value), "miles_ezzell" (Miles-Ezzell Unlevered Beta, debt rebalanced yearly, with the Cost of
                Debt of the weighted average cost of capital). Defaults to "hamada".
            debt_beta (float, optional): The beta of the debt. Defaults to 0, debt without market
                risk.
            rounding (int, optional): The number of decimals to round the results to. Defaults to None.
            growth (bool, optional): Whether to calculate the growth of the values. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            trailing (int | None, optional): The number of periods the beta is measured over (and the
                taxes summed over). The window counts calendar periods, so a period without a report
                makes it NaN. Defaults to None, which is a single period.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per ticker the Levered Beta, Debt to Equity, Tax Rate and Unlevered Beta.

        Notes:
        - The Levered Beta, the market value of equity and the tax rate are those of
        the weighted average cost of capital: the beta of the daily returns within the period
        against the benchmark, the closing price at the fiscal period end times the diluted
        weighted average shares, and the effective tax rate kept within 0 and 1 (0 without a
        pre-tax profit). The debt is the book value of Total Debt, the usual stand-in for its
        market value.
        - By default the debt is assumed to carry no market risk (a debt beta of zero), as Hamada
        and Damodaran's bottom-up betas do. Damodaran also corrects the unlevered beta for the cash a
        company holds (Unlevered Beta / ($$1 - Cash / Firm Value$$)), which this leaves out.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["F", "GM", "TSLA"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_unlevered_beta().xs("Unlevered Beta", level=1)
        ```

        Which returns:

        |      |   2021 |   2022 |   2023 |   2024 |   2025 |
        |:-----|-------:|-------:|-------:|-------:|-------:|
        | F    | 0.4549 | 0.3568 | 0.3472 | 0.2686 | 0.1996 |
        | GM   | 0.6333 | 0.4549 | 0.4088 | 0.3555 | 0.3454 |
        | TSLA | 1.9416 | 1.7191 | 2.223  | 2.3614 | 2.2258 |
        """
        check_option("method", method, ("hamada", "harris_pringle", "miles_ezzell"))
        years = self._cash_flow_statement.columns
        beta = self._beta_per_period(str(years[0]), str(years[-1]), trailing).T
        wacc = self._weighted_average_cost_of_capital(trailing=trailing)

        market_value_equity = wacc.xs("Market Value Equity", level=1).reindex(
            self._tickers
        )
        debt_to_equity = self._rows(
            self._balance_sheet_statement, "Total Debt"
        ) / market_value_equity.where(market_value_equity > 0)
        tax_rate = wacc.xs("Corporate Tax Rate", level=1).reindex(self._tickers)

        components = {}
        components["Levered Beta"] = beta.reindex(
            index=self._tickers, columns=debt_to_equity.columns
        )
        components["Debt to Equity"] = debt_to_equity
        components["Tax Rate"] = tax_rate
        components["Unlevered Beta"] = wacc_model.get_unlevered_beta(
            levered_beta=components["Levered Beta"],
            debt_to_equity=debt_to_equity,
            tax_rate=tax_rate,
            method=method,
            debt_beta=debt_beta,
            cost_of_debt=(
                wacc.xs("Cost of Debt", level=1).reindex(self._tickers)
                if method == "miles_ezzell"
                else None
            ),
        )

        return self._finalize_components(
            components, rounding, growth, lag, standardize, transform=transform
        )

    @handle_errors
    def get_bottom_up_beta(
        self,
        region: str | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate Damodaran's bottom-up beta: the unlevered beta of each company's industry,
        relevered at the company's own debt to equity, a steadier beta than a regression on the
        company's own returns.

        Damodaran's bottom-up beta is the unlevered beta of a company's industry, relevered at the company's
        own debt to equity. A regression beta of one company over a year or a few has a standard error of 0.2
        to 0.3 and reflects the company's past mix of businesses and leverage. The average unlevered beta of
        the hundreds of companies in an industry is far more precise, and relevering it at the company's
        current debt to equity gives the beta of its business at its leverage today (Damodaran, Investment
        Valuation, chapter 8).

        The formula for the bottom-up beta is as follows:

            - Debt to Equity = Total Debt / Market Value of Equity
            - Bottom Up Beta = Industry Unlevered Beta * (1 + (1 - Tax Rate) * Debt to Equity)

        Where the Industry Unlevered Beta is Damodaran's unlevered beta of the industry, corrected for cash: the
        average regression beta unlevered at the industry's debt to equity, divided by one minus the industry's
        cash over firm value.

        A higher bottom-up beta means the business is more sensitive to the market, given the industry's unlevered
        beta and the company's own debt. Compare it with the company's regression beta: a large difference points to a
        mix of businesses or leverage that differs from the industry, which the bottom-up figure is designed to set
        aside. The figure changes with the debt, the tax rate and the industry's annual update, not with the company's
        recent returns.

        For more information, see the following sources:

        - Damodaran, A. (2012). "Investment Valuation." Wiley, 3rd edition, chapter 8.
        - Damodaran, A. "Betas by Sector" and "Industry Classifications", the data sets on his
          Current Data page: https://pages.stern.nyu.edu/~adamodar/New_Home_Page/datacurrent.html
        - Damodaran, A. "Betas by Sector" of earlier years, on his Archived Data page:
          https://pages.stern.nyu.edu/~adamodar/New_Home_Page/dataarchived.html
        - Hamada, R. S. (1972). "The Effect of the Firm's Capital Structure on the Systematic Risk
          of Common Stocks." The Journal of Finance, 27(2), 435-452.

        Also known as: bottom-up beta, relevered industry beta, pure play beta.

        Args:
            region (str | None, optional): The region whose industry betas to use for every
                company. Options are: "United States", "Europe", "Japan", "Australia, New Zealand
                and Canada", "Emerging Markets", "China", "India", "Global". Defaults to None, which
                uses the region of each company (Damodaran's region of its country); "Global" suits
                companies that sell worldwide.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the values. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per ticker the Industry Unlevered Beta, Debt to Equity, Tax Rate and
            Bottom-Up Beta per period.

        Notes:
        - The industry of each company and its region are those Damodaran assigns it in his list of
          companies, found by its listing (or, for a share class or listing the list does not hold,
          by its name), and the industry betas those of his betas dataset for that region (United
          States, Europe, Japan, Australia, New Zealand and Canada, China, India or the other
          emerging markets).
        - Each period uses the industry betas Damodaran published at the start of its year: he
        updates them every January from the returns up to the previous year and archives each year's
        file, so the fiscal year 2023 uses the betas of January 2023 (his archive file of the 2022
        data), and the years from the one his current file was published in use the current file.
        A backtest sees the industry risk as it was known then. A year whose archive file does not
        exist (the regional files start with the betas of January 2012, the US file with those of
        January 2000, and the Australia, New Zealand and Canada files of January 2014 and 2015 are
        missing) or whose file does not have the company's industry (most industries of the files
        before January 2014 are named differently) is NaN.
        - The industry of each company is the one Damodaran assigns it in his current company list,
        also for the earlier years.
        - The debt to equity and the tax rate are calculated as in the unlevered beta: the book value of
        Total Debt over the closing price at the fiscal period end times the diluted shares, and
        the effective tax rate kept within 0 and 1 (over the trailing year with quarterly data).
        Damodaran relevers with the marginal tax rate of the country.
        - The industry and region found for each ticker are logged. A ticker the company list does
        not hold (by listing or name) is NaN, which is logged as well.
        - Damodaran publishes his data sets openly on his Current Data page, the same source as the
        industry statistics in Discovery, and the earlier years on his
        Archived Data page; they are retrieved from his website when first needed and cached for 30
        days (the company list is about 22 MB), the archive files for a year.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "KO", "ASML.AS"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_bottom_up_beta()
        ```

        Which returns:

        |         |                         |   2021 |   2022 |   2023 |   2024 |   2025 |
        |:--------|:------------------------|-------:|-------:|-------:|-------:|-------:|
        | AAPL    | Industry Unlevered Beta | 1.1386 | 1.2488 | 1.227  | 1.1004 | 1.12   |
        | AAPL    | Debt to Equity          | 0.0551 | 0.0539 | 0.0458 | 0.0339 | 0.0293 |
        | AAPL    | Tax Rate                | 0.133  | 0.162  | 0.1472 | 0.2409 | 0.1561 |
        | AAPL    | Bottom-Up Beta          | 1.1929 | 1.3052 | 1.2749 | 1.1287 | 1.1477 |
        | ASML.AS | Industry Unlevered Beta | 1.3669 | 1.4989 | 1.8277 | 1.743  | 1.8275 |
        | ASML.AS | Debt to Equity          | 0.0158 | 0.0212 | 0.0172 | 0.0175 | 0.0076 |
        | ASML.AS | Tax Rate                | 0.1479 | 0.1471 | 0.1548 | 0.1816 | 0.1732 |
        | ASML.AS | Bottom-Up Beta          | 1.3853 | 1.5261 | 1.8543 | 1.768  | 1.8389 |
        | KO      | Industry Unlevered Beta | 0.7063 | 1.1155 | 1.2014 | 0.7018 | 0.51   |
        | KO      | Debt to Equity          | 0.1733 | 0.1467 | 0.1698 | 0.17   | 0.1566 |
        | KO      | Tax Rate                | 0.2109 | 0.181  | 0.1736 | 0.1862 | 0.1788 |
        | KO      | Bottom-Up Beta          | 0.8029 | 1.2496 | 1.37   | 0.7989 | 0.5756 |
        | MSFT    | Industry Unlevered Beta | 0.8935 | 1.1225 | 1.413  | 1.2725 | 1.22   |
        | MSFT    | Debt to Equity          | 0.0399 | 0.0405 | 0.0312 | 0.0293 | 0.0302 |
        | MSFT    | Tax Rate                | 0.1383 | 0.1311 | 0.1898 | 0.1823 | 0.1763 |
        | MSFT    | Bottom-Up Beta          | 0.9243 | 1.1619 | 1.4487 | 1.303  | 1.2504 |
        """
        if region is not None:
            check_option("region", region, damodaran_model.INDUSTRY_REGIONS)

        companies = damodaran_model.get_company_industries()
        if companies.empty:
            logger.error(
                "Damodaran's company list could not be retrieved, so the bottom-up beta is not "
                "calculated."
            )
            return pd.DataFrame()

        trailing = 4 if self._quarterly else None
        wacc = self._weighted_average_cost_of_capital(trailing=trailing)
        market_value_equity = wacc.xs("Market Value Equity", level=1).reindex(
            self._tickers
        )
        debt_to_equity = self._rows(
            self._balance_sheet_statement, "Total Debt"
        ) / market_value_equity.where(market_value_equity > 0)
        tax_rate = wacc.xs("Corporate Tax Rate", level=1).reindex(self._tickers)

        profile = self._profile
        names = (
            profile.loc["Company Name"]
            if profile is not None and "Company Name" in profile.index
            else pd.Series(dtype=object)
        )

        # Each period uses the betas published in the January of its year: the current file from
        # the year it was published, the archive file of the year before for earlier years.
        current_betas: dict[str, pd.DataFrame] = {}
        archived_betas: dict[tuple[str, int], pd.DataFrame] = {}
        archive_failures: dict[str, str] = {}
        industry_betas = {}
        not_found = []
        for ticker in self._peer_tickers:
            company = damodaran_model.find_company(ticker, names.get(ticker), companies)
            if company is None:
                not_found.append(ticker)
                continue
            company_region = region or company["Region"]
            if company_region not in current_betas:
                current_betas[company_region] = damodaran_model.get_industry_betas(
                    company_region
                )
            current = current_betas[company_region]
            if company["Industry"] not in current.index:
                not_found.append(ticker)
                continue
            current_year = int(current["Year Published"].max())

            betas = {}
            for period in debt_to_equity.columns:
                year = int(str(period)[:4])
                if year >= current_year:
                    published = current
                else:
                    if (company_region, year) not in archived_betas:
                        archived_betas[company_region, year] = (
                            damodaran_model.get_industry_betas(
                                company_region, year, archive_failures
                            )
                        )
                    published = archived_betas[company_region, year]
                betas[period] = (
                    float(
                        published.loc[
                            company["Industry"], damodaran_model.UNLEVERED_BETA_COLUMN
                        ]
                    )
                    if company["Industry"] in published.index
                    else np.nan
                )
            industry_betas[ticker] = betas
            logger.info(
                "%s is in Damodaran's industry %s (%s).",
                ticker,
                company["Industry"],
                company_region,
            )

        if not_found:
            logger.warning(
                "%s could not be found in Damodaran's company list or industry betas, so their "
                "bottom-up beta is NaN.",
                ", ".join(not_found),
            )

        if archive_failures:
            logger.warning(
                "Damodaran's archived industry betas %s could not be retrieved, so the bottom-up "
                "beta of the years they cover is NaN.",
                "; ".join(
                    f"{file_name}.xls ({reason})"
                    for file_name, reason in archive_failures.items()
                ),
            )

        components = {}
        components["Industry Unlevered Beta"] = (
            pd.DataFrame(industry_betas, index=debt_to_equity.columns, dtype=float)
            .T.reindex(self._tickers)
            .reindex(columns=debt_to_equity.columns)
        )
        components["Debt to Equity"] = debt_to_equity
        components["Tax Rate"] = tax_rate
        components["Bottom-Up Beta"] = wacc_model.get_relevered_beta(
            unlevered_beta=components["Industry Unlevered Beta"],
            debt_to_equity=debt_to_equity,
            tax_rate=tax_rate,
        )

        return self._finalize_components(
            components, rounding, growth, lag, standardize, transform=transform
        )

    @handle_errors
    def get_fama_french_cost_of_equity(
        self,
        window: int = 60,
        region: str = "United States",
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the cost of equity of the Fama and French three-factor model: the return
        each company's exposure to the market, size and value factors requires.

        The Fama and French cost of equity is the return a company's exposure to the market, size and value
        factors requires. Where the Capital Asset Pricing Model prices only the market risk, Fama and French
        (1997) estimate industry costs of equity from the loadings on all three factors times their long-run
        premiums. Small companies and value companies load positively on the size (SMB) and value (HML) factors
        and get a higher cost of equity than their market beta alone gives; large growth companies a lower one.

        The loadings come from a regression over the months up to the period end. The premium $$lambda_F$$ of each
        factor F is its average monthly return $$R_{F,m}$$ over the N months from the start of the factor file
        (July 1963) up to the period end, times 12.

        The formula for the Fama and French cost of equity is as follows:

            - R_i - R_f = alpha + beta_M * (R_M - R_f) + beta_SMB * SMB + beta_HML * HML + epsilon
            - lambda_F = 12 * sum(m=1..N, R_{F,m}) / N
            - Cost of Equity = Risk Free Rate + beta_M * lambda_M + beta_SMB * lambda_SMB + beta_HML * lambda_HML

        The cost of equity is a yearly rate.

        A higher cost of equity means the company's exposure to the size and value factors, times their premiums,
        requires a higher return than its market beta alone. A company with a positive value loading gets a higher
        rate than the CAPM gives when the value premium is positive over the sample, and a large growth company with
        negative loadings gets a lower one. The premiums come from the same history as the loadings, so compare the
        rate with the CAPM rate of the same company rather than reading it as an absolute number.

        For more information, see the following papers:

        - Fama, E. F. and French, K. R. (1993). Common Risk Factors in the Returns on Stocks and
          Bonds. Journal of Financial Economics, 33(1), 3-56.
        - Fama, E. F. and French, K. R. (1997). Industry Costs of Equity. Journal of Financial
          Economics, 43(2), 153-193.

        Also known as: three-factor cost of equity, Fama-French cost of capital, FF3 required
        return.

        Args:
            window (int, optional): The number of months of returns the loadings are estimated on,
                up to each period end; a period with fewer than 24 months of returns is NaN.
                Defaults to 60, five years as in Fama and French (1997).
            region (str, optional): The region whose factors to use. Options are: "United
                States", "Developed", "Developed ex US", "Europe", "Japan", "Asia Pacific ex
                Japan", "North America". Every region's factors are U.S. dollar returns. Defaults
                to "United States".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the values. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per ticker and period the Mkt-RF, SMB and HML Beta, the Mkt-RF, SMB and
            HML Premium, the Risk Free Rate and the Cost of Equity.

        Notes:
        - The regression runs over the window months up to the period end.
        - The monthly returns are compounded from the daily returns of the stock and of the factors
          of Kenneth French's data library (the market's total return and the one-month Treasury
          bill rate compounded apart, their difference the market factor). The risk-free rate is the
          Toolkit's risk-free rate (the 10-year Treasury yield unless set otherwise) at the fiscal
          period end, as in the Cost of Equity of the CAPM in the weighted average cost of capital.
        - The loadings need months of returns before the start date: the Toolkit's daily data
        reaches a year before it at most, so set the start date `window` months before the first
        period wanted (five years by default), or a smaller window.
        - The premiums are long-run averages from the same factor file, so every period uses only
        the factor returns up to its end. Fama and French (1997) stress that the premiums, more
        than the loadings, make any factor cost of equity imprecise: over 1963 to 2025 the yearly
        premiums are about 6% for the market, 2% for size and 3% for value, each with a standard
        error of about 2 percentage points.
        - The factors are measured against the one-month Treasury bill, while the risk-free rate
        here is the Toolkit's (a long rate by default, as the CAPM Cost of Equity uses), so the
        cost of equity is higher by the term spread than Fama and French's short-rate version.
        Compounding the daily long-short factor returns into months approximates Kenneth
        French's monthly factors, which are built from monthly portfolio returns.
        - Companies outside the region of the factors (such as European shares against the United
        States factors) have lower loadings from the time difference between the markets; pass
        the region of the company.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "KO", "XOM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2016-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_fama_french_cost_of_equity().xs("Cost of Equity", level=1).loc[:, "2021":]
        ```

        Which returns:

        |      |   2021 |   2022 |   2023 |   2024 |   2025 |
        |:-----|-------:|-------:|-------:|-------:|-------:|
        | AAPL | 0.0801 | 0.0986 | 0.1146 | 0.1065 | 0.1005 |
        | KO   | 0.0682 | 0.0835 | 0.085  | 0.0984 | 0.0838 |
        | MSFT | 0.0603 | 0.0739 | 0.0815 | 0.0883 | 0.0882 |
        | XOM  | 0.1274 | 0.1584 | 0.1426 | 0.1496 | 0.1246 |
        """
        validate_window("window", window, 24)
        factor_names = ["Mkt-RF", "SMB", "HML"]
        daily_factors = performance_model.obtain_fama_and_french_dataset(region=region)
        if daily_factors.empty:
            logger.error(
                "The Fama and French factors of %s could not be retrieved, so the cost of "
                "equity is not calculated.",
                region,
            )
            return pd.DataFrame()

        # Months compounded from the days: the market's total return and the bill rate apart, so their difference is the monthly market factor.  # noqa: E501
        months = daily_factors.index.asfreq("M")
        monthly_risk_free = (1 + daily_factors["RF"]).groupby(months).prod() - 1
        monthly_factors = (1 + daily_factors[["SMB", "HML"]]).groupby(months).prod() - 1
        monthly_factors.insert(
            0,
            "Mkt-RF",
            (1 + daily_factors["Mkt-RF"] + daily_factors["RF"]).groupby(months).prod()
            - 1
            - monthly_risk_free,
        )

        daily_returns = self._historical_data["daily"]["Return"]
        lookback = self._historical_data.get("lookback")
        if lookback is not None and not lookback.empty:
            daily_returns = pd.concat([lookback["Return"], daily_returns])
            daily_returns = daily_returns[~daily_returns.index.duplicated(keep="last")]
        daily_returns = daily_returns.reindex(columns=self._tickers)
        stock_months = daily_returns.index.asfreq("M")
        monthly_returns = (1 + daily_returns).groupby(stock_months).prod(
            min_count=1
        ) - 1
        excess_returns = monthly_returns.sub(
            monthly_risk_free.reindex(monthly_returns.index), axis=0
        )

        market_dates = self._market_dates()
        risk_free_rates = self._values_at_market_dates(
            self._risk_free_rate_data["daily"]["Adj Close"]
        )

        components: dict[str, pd.DataFrame] = {}
        for ticker in self._tickers:
            for period in market_dates.columns:
                end_month = pd.Period(market_dates.loc[ticker, period], freq="M")
                # Only complete months up to the period end: a month in the factor file is complete.
                history = (
                    excess_returns[ticker]
                    .reindex(monthly_factors.loc[:end_month].index)
                    .dropna()
                    .iloc[-window:]
                )
                premiums = monthly_factors.loc[:end_month, factor_names].mean() * 12
                result = wacc_model.get_fama_french_cost_of_equity(
                    excess_returns=history,
                    factor_returns=monthly_factors[factor_names],
                    factor_premiums=premiums,
                    risk_free_rate=float(risk_free_rates.loc[ticker, period]),
                )
                for name, value in result.items():
                    components.setdefault(
                        name,
                        pd.DataFrame(
                            float("nan"),
                            index=self._tickers,
                            columns=market_dates.columns,
                        ),
                    ).loc[ticker, period] = value

        return self._finalize_components(
            components, rounding, growth, lag, standardize, transform=transform
        )

    @handle_errors
    def get_capitalized_research_and_development(
        self,
        amortization_years: int = 5,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Capitalize the research and development expenses as Aswath Damodaran does: accounting
        treats R&D as an expense, while it is an investment whose benefit lasts several years.

        Capitalizing research and development (R&D) treats it as the investment it is rather than as an
        expense: accounting books R&D as an expense, while its benefit lasts several years. Following Aswath
        Damodaran, every year's R&D becomes an asset amortized straight-line over its amortizable life, which
        changes the operating income, the net income, the book equity, the invested capital and with them the
        return on capital of research-intensive companies.

        The formula for the capitalized research and development is as follows:

            - Research Asset = sum(k=0..n-1, RD(t-k) * (n - k) / n)
            - Amortization = sum(k=1..n, RD(t-k) / n)
            - Adjusted Operating Income = Operating Income + RD - Amortization
            - Adjusted Net Income = Net Income + RD - Amortization
            - Adjusted Total Equity = Total Equity + Research Asset
            - Adjusted Invested Capital = Total Equity + Total Debt + Research Asset
            - Adjusted Return on Invested Capital = Adjusted Operating Income * (1 - Tax Rate) /
              Adjusted Invested Capital(t-1)

        Where n is the amortizable life in years, RD the research and development expense, RD(t-k) that of k
        years before year t, and Adjusted Invested Capital(t-1) the Adjusted Invested Capital at the beginning
        of the period (a year earlier).

        The expense of the current year is not amortized yet, and that of n years ago is written
        off in full this year, as in Damodaran's R&D converter.

        The adjusted return differs from the reported one only through the research spending: where R&D is growing,
        the adjusted operating income is above the reported one, since the spending is larger than its amortization,
        and the invested capital rises as well, so the two effects partly offset. Compare the adjusted and reported
        returns of the same company over time, because the gap moves with the growth of research spending rather than
        with the return itself.

        For more information, see the following sources:

        - Damodaran, A. (2012). "Investment Valuation." Wiley, 3rd edition, chapter 9.
        - Damodaran, A. "R&D Converter" (R&D.xls),
          https://pages.stern.nyu.edu/~adamodar/New_Home_Page/spreadsh.htm
        - Lev, B. and Sougiannis, T. (1996). "The Capitalization, Amortization, and Value-Relevance
          of R&D." Journal of Accounting and Economics, 21(1), 107-138.

        Also known as: R&D capitalization, research asset, capitalized R&D, adjusted operating
        income for R&D.

        Args:
            amortization_years (int, optional): The amortizable life n of the research asset in
                years, at least 1. Damodaran uses 2 years for software, 3 to 5 for most industries and up
                to 10 for pharmaceuticals (the life it takes to turn research into products). Defaults to 5.
            rounding (int, optional): The number of decimals to round the results to. Defaults to None.
            growth (bool, optional): Whether to calculate the growth of the values. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per ticker the Research and Development Expenses, Research Asset,
            Amortization of Research Asset, Adjusted Operating Income, Adjusted Net Income,
            Adjusted Total Equity, Adjusted Invested Capital and Adjusted Return on Invested Capital.

        Notes:
        - The asset needs the expenses of the n years before: with a start date less than n years
        back the results are NaN (set an earlier `start_date`). A year without a reported R&D expense
        leaves the years that include it NaN rather than counting it as zero.
        - On quarterly data every quarter holds the expenses of the trailing year, the asset and
        amortization are those of the years ending with the quarter, and the adjusted incomes are
        trailing twelve months figures.
        - The tax rate is the effective tax rate kept within 0 and 1 (0 without a pre-tax profit),
        as in the economic value added. Damodaran notes that the tax benefit of R&D stays that of
        the expense, which these adjustments keep by not changing the taxes.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["MRK", "PFE", "LLY"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2015-01-01",
            end_date="2025-12-31",
        )

        # The last four years, the first with ten years of spending behind them
        toolkit.models.get_capitalized_research_and_development(
            amortization_years=10
        ).loc["MRK"].iloc[:, -4:]
        ```

        Which returns:

        |                                     |         2022 |          2023 |        2024 |        2025 |
        |:------------------------------------|-------------:|--------------:|------------:|------------:|
        | Research and Development Expenses   |   1.3548e+10 |   3.0531e+10  | 1.7938e+10  | 1.2514e+10  |
        | Research Asset                      |              |   8.18812e+10 | 8.74511e+10 | 8.65212e+10 |
        | Amortization of Research Asset      |              |   1.00653e+10 | 1.23681e+10 | 1.34439e+10 |
        | Adjusted Operating Income           |              |   2.34197e+10 | 2.57909e+10 | 2.25561e+10 |
        | Adjusted Net Income                 |              |   2.08307e+10 | 2.26869e+10 | 1.73241e+10 |
        | Adjusted Total Equity               |              |   1.19516e+11 | 1.33823e+11 | 1.39183e+11 |
        | Adjusted Invested Capital           |              |   1.55784e+11 | 1.72093e+11 | 1.89717e+11 |
        | Adjusted Return on Invested Capital |              |               | 0.1423      | 0.1136      |
        """
        validate_window("amortization_years", amortization_years, 1)
        periods_per_year = 4 if self._quarterly else 1
        trailing = periods_per_year if self._quarterly else None

        def flow(statement: pd.DataFrame, row: str) -> pd.DataFrame:
            return trailing_sum(self._rows(statement, row), trailing)

        research_and_development = flow(
            self._income_statement, "Research and Development Expenses"
        )

        # Companies that report no research and development have nothing to capitalize,
        # which would otherwise only show as empty rows.
        without_research = research_and_development.index[
            research_and_development.isna().all(axis=1)
        ]
        if len(without_research):
            logger.warning(
                "No Research and Development Expenses are reported for %s, so there is no "
                "research asset to capitalize and their adjusted figures are not calculated.",
                ", ".join(map(str, without_research)),
            )
        research_asset, amortization = eva_model.get_research_and_development_asset(
            research_and_development=research_and_development,
            amortization_years=amortization_years,
            periods_per_year=periods_per_year,
        )
        adjustment = research_and_development - amortization
        balance = self._balance_sheet_statement

        components = {}
        components["Research and Development Expenses"] = research_and_development
        components["Research Asset"] = research_asset
        components["Amortization of Research Asset"] = amortization
        components["Adjusted Operating Income"] = (
            flow(self._income_statement, "Operating Income") + adjustment
        )
        components["Adjusted Net Income"] = (
            flow(self._income_statement, "Net Income") + adjustment
        )
        components["Adjusted Total Equity"] = (
            self._rows(balance, "Total Equity") + research_asset
        )
        components["Adjusted Invested Capital"] = (
            self._rows(balance, "Total Equity")
            + self._rows(balance, "Total Debt")
            + research_asset
        )
        tax_rate = wacc_model.get_corporate_tax_rate(
            income_tax_expense=flow(self._income_statement, "Income Tax Expense"),
            income_before_tax=flow(self._income_statement, "Income Before Tax"),
        )
        beginning_capital = shift_periods(
            components["Adjusted Invested Capital"], periods_per_year
        )
        components["Adjusted Return on Invested Capital"] = (
            components["Adjusted Operating Income"]
            * (1 - tax_rate)
            / beginning_capital.where(beginning_capital > 0)
        )

        return self._finalize_components(
            components, rounding, growth, lag, standardize, transform=transform
        )

    @handle_errors
    def get_organization_capital(
        self,
        depreciation_rate: float = 0.15,
        growth_rate: float = 0.10,
        inflation_adjusted: bool = True,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the organization capital of Eisfeldt and Papanikolaou (2013): the stock of know-how,
        processes and talent a company builds with its selling, general and administrative expenses, as an
        amount and against its total assets.

        Organization capital is the stock of know-how, processes and talent a company builds with its selling,
        general and administrative expenses. Accounting expenses this spending, while much of it builds lasting
        capabilities that the balance sheet does not show. Eisfeldt and Papanikolaou (2013) accumulate it with
        the perpetual inventory method, as is done for physical capital, and find that companies with more
        organization capital relative to their assets earn higher returns, as the key talent that embodies it
        can leave.

        The formula for the organization capital is as follows:

            - Organization Capital_0 = SGA_0 / CPI_0 / (g + delta)
            - Organization Capital_t = (1 - delta) * Organization Capital(t-1) + SGA_t / CPI_t
            - Organization Capital in Money_t = Organization Capital_t * CPI_t
            - Organization Capital to Assets = Organization Capital in Money / Total Assets

        Where $$SGA_t$$ is the selling, general and administrative expense of period t, $$CPI_t$$ the consumer price
        index and period 0 the first year with expenses. The paper uses a depreciation delta of 15% a year and
        starts the stock at its steady state for a growth g of 10%. The stock is shown in the money of each
        period, so it compares with the total assets of the same date.

        For more information, see the following sources:

        - Eisfeldt, A. L. and D. Papanikolaou (2013). "Organization Capital and the Cross-Section of Expected
          Returns." The Journal of Finance, 68(4), 1365-1406.
        - Lev, B. and S. Radhakrishnan (2005). "The Valuation of Organization Capital." In Measuring Capital
          in the New Economy, University of Chicago Press, 73-110.

        Also known as: OrgCap, organizational capital, capitalized SG&A.

        Args:
            depreciation_rate (float, optional): The yearly depreciation δ of the organization capital, as
                a decimal. Defaults to 0.15.
            growth_rate (float, optional): The yearly growth g of the expenses before the first year, which
                sets the starting stock, as a decimal. Defaults to 0.10.
            inflation_adjusted (bool, optional): Whether to deflate the expenses by the consumer price
                index before accumulating them. Defaults to True.
            rounding (int, optional): The number of decimals to round the results to. Defaults to None.
            growth (bool, optional): Whether to calculate the growth of the values. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per ticker the Selling, General and Administrative Expenses, the Organization
            Capital and the Organization Capital to Assets.

        Notes:
        - The expenses are deflated by the US consumer price index (CPI-U, all items, as the Bank for
          International Settlements publishes it) of the month the fiscal period ends in. Without
          `inflation_adjusted`, $$CPI_t$$ is 1.
        - The stock starts in the first period with statements, so its level depends on the start date for
        the first years; an earlier start date gives a stock closer to the paper's, which starts with the
        first year in Compustat.
        - A period without expenses between the first and the last reported one counts as zero.
        - With quarterly data the expenses are those of each quarter and both rates are converted to
        quarterly rates.
        - The paper standardizes the ratio within industries before sorting on it; compare companies of the
        same industry.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2015-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_organization_capital().loc["MSFT"].iloc[:, -4:]
        ```

        Which returns:

        |                                              |        2022 |        2023 |        2024 |        2025 |
        |:---------------------------------------------|------------:|------------:|------------:|------------:|
        | Selling, General and Administrative Expenses | 2.7725e+10  | 3.0334e+10  | 3.2065e+10  | 3.2877e+10  |
        | Organization Capital                         | 1.60166e+11 | 1.70518e+11 | 1.81312e+11 | 1.91106e+11 |
        | Organization Capital to Assets               | 0.439       | 0.4139      | 0.354       | 0.3087      |
        """
        if not 0 < depreciation_rate < 1:
            raise InvalidArgumentError(
                f"depreciation_rate is the yearly depreciation as a decimal between 0 and 1, not "
                f"{depreciation_rate!r}. Please pass a value such as 0.15."
            )
        if growth_rate + depreciation_rate <= 0:
            raise InvalidArgumentError(
                f"growth_rate plus depreciation_rate must be positive to start the stock, not "
                f"{growth_rate + depreciation_rate!r}. Please pass a growth_rate such as 0.10."
            )

        expenses = self._rows(
            self._income_statement, "Selling, General and Administrative Expenses"
        )
        price_level = (
            self._consumer_price_level()
            if inflation_adjusted
            else pd.DataFrame(1.0, index=expenses.index, columns=expenses.columns)
        )

        organization_capital = eva_model.get_organization_capital(
            selling_general_and_administrative_expenses=expenses,
            price_level=price_level.reindex_like(expenses),
            depreciation_rate=depreciation_rate,
            growth_rate=growth_rate,
            periods_per_year=4 if self._quarterly else 1,
        )
        total_assets = self._rows(self._balance_sheet_statement, "Total Assets")

        components = {
            "Selling, General and Administrative Expenses": expenses,
            "Organization Capital": organization_capital,
            "Organization Capital to Assets": organization_capital
            / total_assets.where(total_assets > 0),
        }

        return self._finalize_components(
            components, rounding, growth, lag, standardize, transform=transform
        )

    def _consumer_price_level(self) -> pd.DataFrame:
        """
        The US consumer price index (CPI-U, all items, not seasonally adjusted, as the Bank for
        International Settlements publishes it) of the month every ticker's fiscal period ends in,
        per ticker (rows) and period (columns), and for a month it has not published yet the latest
        published month. NaN, with a warning, when the index cannot be retrieved.
        """
        market_dates = self._market_dates()
        unavailable = pd.DataFrame(
            float("nan"), index=market_dates.index, columns=market_dates.columns
        )
        earliest = market_dates.min().min()
        start_year = earliest.year - 1 if pd.notna(earliest) else 2000

        try:
            prices = bis_model.get_consumer_prices(
                "consumer_price_index",
                f"{start_year}-01-01",
                datetime.today().strftime("%Y-%m-%d"),
            )
        except (requests.RequestException, ValueError) as error:
            logger.warning(
                "The US consumer price index could not be retrieved (%s), so the organization "
                "capital is NaN. Pass inflation_adjusted=False to accumulate the expenses "
                "without deflating them.",
                error,
            )
            return unavailable

        if prices.empty or "United States" not in prices.columns:
            logger.warning(
                "The US consumer price index could not be retrieved, so the organization "
                "capital is NaN. Pass inflation_adjusted=False to accumulate the expenses "
                "without deflating them."
            )
            return unavailable

        price_level = prices["United States"].dropna().to_timestamp()

        return helpers.values_on_or_before(
            pd.DataFrame({ticker: price_level for ticker in market_dates.index}),
            market_dates,
            tolerance=PRICE_LEVEL_TOLERANCE_DAYS,
        )

    @handle_errors
    def get_cash_flow_return_on_investment(
        self,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the Cash Flow Return on Investment (CFROI) of Bartley Madden (the HOLT model):
        the internal rate of return of a company's assets seen as one project.

        The Cash Flow Return on Investment (CFROI) of Bartley Madden (the HOLT model) is the internal rate of
        return of a company's assets seen as one project. The gross investment buys a gross cash flow for every
        year of the life of the depreciating assets, and the non-depreciating assets (working capital) come
        back at the end. Where the return on invested capital divides an accounting profit by depreciated book
        values, the CFROI compares cash flows with the original cost of the assets, which makes companies with
        old and new assets comparable.

        The formula for the Cash Flow Return on Investment is as follows, solved for the CFROI:

            - Gross Cash Flow = Net Income + Depreciation and Amortization + Interest Expense
            - Non Depreciating Assets = Total Current Assets - (Total Current Liabilities - Short
              Term Debt)
            - Gross Investment = Depreciating Assets + Non Depreciating Assets
            - Asset Life = Depreciating Assets / Depreciation and Amortization
            - Gross Investment = sum(t=1..N, Gross Cash Flow / (1 + CFROI)^t) +
              Non Depreciating Assets / (1 + CFROI)^N

        Where the Depreciating Assets are the gross property, plant and equipment (Gross PPE), or the net
        property, plant and equipment where the gross amount is not reported, and N is the Asset Life, a
        fractional life taking the annuity formula for the sum.

        This is the simplified, nominal form of Madden's model that the statements allow. HOLT's
        CFROI also restates the gross investment and the cash flows for inflation (a real
        return), capitalizes operating leases and R&D and adds the rental expense to the cash flow;
        practitioner versions differ in these choices, so the levels are best compared between
        companies and over time rather than with a published CFROI.

        For more information, see the following sources:

        - Madden, B. J. (1999). "CFROI Valuation: A Total System Approach to Valuing the Firm."
          Butterworth-Heinemann.
        - Madden, B. J. (2010). "Wealth Creation: A Systems Mindset for Building and Investing in
          Businesses for the Long Term." Wiley.

        Also known as: CFROI, HOLT CFROI, cash flow return on investment, Madden CFROI.

        Args:
            rounding (int, optional): The number of decimals to round the results to. Defaults to None.
            growth (bool, optional): Whether to calculate the growth of the values. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per ticker the Gross Cash Flow, Depreciating Assets, Non-Depreciating
            Assets, Gross Investment, Asset Life (years) and the Cash Flow Return on Investment (a
            decimal per year, annually compounded).

        Notes:
        - The balance sheet items are averaged over the period ends that open and close the year,
        as the invested capital of the economic value added. On quarterly data the flows are
        those of the trailing twelve months, so the CFROI stays a yearly rate.
        - FinancialModelingPrep reports the property, plant and equipment net of depreciation. The
        net amount understates the original cost and its life (Net PP&$$E / Depreciation$$) is the
        remaining life of the assets, which gives a remaining-life CFROI. Where the statements
        report the gross amount (Yahoo Finance), the gross amount and the full life are used.
        - The CFROI is NaN where the life or the gross investment is not positive or no rate
        between -99% and 1,000% solves the equation (such as a gross cash flow that never
        returns the investment).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["HD", "LOW"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_cash_flow_return_on_investment().loc["HD"]
        ```

        Which returns:

        |                                |         2021 |         2022 |        2023 |       2024 |
        |:-------------------------------|-------------:|-------------:|------------:|-----------:|
        | Gross Cash Flow                |  2.0642e+10  |  2.1697e+10  |  2.0333e+10 | 2.0888e+10 |
        | Depreciating Assets            |  3.0917e+10  |  3.18695e+10 |  3.3305e+10 | 3.4666e+10 |
        | Non-Depreciating Assets        |  5.2855e+09  |  7.218e+09   |  9.86e+09   | 8.524e+09  |
        | Gross Investment               |  3.62025e+10 |  3.90875e+10 |  4.3165e+10 | 4.319e+10  |
        | Asset Life                     | 10.8026      | 10.7124      | 10.2572     | 9.2172     |
        | Cash Flow Return on Investment |  0.5664      |  0.551       |  0.4637     | 0.4726     |
        """
        periods_per_year = 4 if self._quarterly else 1
        trailing = periods_per_year if self._quarterly else None
        balance = self._balance_sheet_statement

        def flow(statement: pd.DataFrame, row: str) -> pd.DataFrame:
            return trailing_sum(self._rows(statement, row), trailing)

        def average(row: str) -> pd.DataFrame:
            # The opening and closing balance of the year.
            values = self._rows(balance, row)
            return (values + shift_periods(values, periods_per_year)) / 2

        depreciation = flow(self._income_statement, "Depreciation and Amortization")
        gross_property = average("Gross Property, Plant and Equipment")
        depreciating_assets = gross_property.combine_first(
            average("Property, Plant and Equipment")
        )
        non_depreciating_assets = average("Total Current Assets") - (
            average("Total Current Liabilities") - average("Short Term Debt").fillna(0)
        )

        components = {}
        components["Gross Cash Flow"] = (
            flow(self._income_statement, "Net Income")
            + depreciation
            + flow(self._income_statement, "Interest Expense").abs().fillna(0)
        )
        components["Depreciating Assets"] = depreciating_assets
        components["Non-Depreciating Assets"] = non_depreciating_assets
        components["Gross Investment"] = depreciating_assets + non_depreciating_assets
        components["Asset Life"] = depreciating_assets / depreciation.where(
            depreciation > 0
        )
        components["Cash Flow Return on Investment"] = (
            cfroi_model.get_cash_flow_return_on_investment(
                gross_investment=components["Gross Investment"],
                gross_cash_flow=components["Gross Cash Flow"],
                non_depreciating_assets=non_depreciating_assets,
                asset_life=components["Asset Life"],
            )
        )

        return self._finalize_components(
            components, rounding, growth, lag, standardize, transform=transform
        )

    @handle_errors
    def get_intrinsic_valuation(
        self,
        growth_rate: float | list | dict[str, float] | None = None,
        perpetual_growth_rate: float | list | dict[str, float] | None = None,
        weighted_average_cost_of_capital: float | list | dict[str, float] | None = None,
        periods: int = 5,
        cash_flow_type: str = "Free Cash Flow to Firm",
        trailing: int | None = None,
        historical: bool = False,
        terminal_method: Literal[
            "perpetuity", "value_driver", "exit_multiple"
        ] = "perpetuity",
        return_on_new_invested_capital: float | list | dict[str, float] | None = None,
        exit_multiple: float | list | dict[str, float] | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Intrinsic value shows what a share is worth by its discounted future cash flows,
        independent of its market price.

        The intrinsic value of a share is what it is worth independent of its market price. A Discounted Cash Flow
        (DCF) valuation estimates it from the cash flows the business is expected to generate: those cash flows are
        projected for a number of periods and discounted to the present to account for the time value of money,
        and a terminal value captures everything after them.

        The formula for the Discounted Cash Flow valuation is as follows:

            - Cash Flow Projection_t = Cash Flow Projection(t-1) * (1 + Growth Rate)
            - Terminal Value = Cash Flow Projection_N * (1 + Perpetual Growth Rate) /
              (Weighted Average Cost of Capital - Perpetual Growth Rate)
            - Present Value of Cash Flows = sum(t=1..N, Cash Flow Projection_t / (1 + Weighted
              Average Cost of Capital)^t)
            - Present Value of Terminal Value = Terminal Value / (1 + Weighted Average Cost of
              Capital)^N
            - Enterprise Value = Present Value of Cash Flows + Present Value of Terminal Value
            - Equity Value = Enterprise Value + Cash and Cash Equivalents + Short Term Investments -
              Total Debt - Minority Interest - Preferred Stock
            - Intrinsic Value = Equity Value / Weighted Average Shares Diluted

        Where $$Cash Flow Projection_0$$ is the base cash flow and N the number of projection periods. The base cash
        flow is by default the Free Cash Flow to the Firm, the cash flow available to both debt and equity
        holders. That is the cash flow the Weighted Average Cost of Capital discounts into an Enterprise Value,
        from which the debt is then subtracted.

        Compare the intrinsic value with the share price: a value above the price means the market prices the share
        below what its projected cash flows are worth on these assumptions. In a five-year DCF the discounted terminal
        value can make up most of the enterprise value, so the result is driven mostly by the gap between the WACC and
        the perpetual growth rate. The intrinsic value is therefore better read as a range over several WACC and
        growth assumptions than as a single number, with the perpetual growth rate at or below long-run nominal GDP
        growth (Koller, Goedhart and Wessels, 2020).

        The terminal value can also come from the value driver formula of McKinsey or from an exit
        multiple. The growing perpetuity assumes the cash flow keeps growing with the reinvestment of
        the projection's last year, however much growth that reinvestment buys. The value driver
        formula ties the growth to the reinvestment it needs at a return on new capital (RONIC), so
        growth only adds value when RONIC exceeds the WACC. The exit multiple values the company at
        the end of the projection at a multiple of its EBITDA,
        which puts the market's pricing into the terminal value.

        The formula for these terminal values is as follows, with $$NOPAT_{N+1}$$ the NOPAT of the first year after
        the projection and the RONIC equal to the WACC unless one is given:

            - NOPAT_{N+1} = NOPAT * (1 + Growth Rate)^N * (1 + Perpetual Growth Rate)
            - Value Driver Terminal Value = NOPAT_{N+1} * (1 - Perpetual Growth Rate / RONIC) / (Weighted
              Average Cost of Capital - Perpetual Growth Rate)
            - Exit Multiple Terminal Value = EBITDA * (1 + Growth Rate)^N * Exit Multiple

        The economic profit valuation of McKinsey (Koller, Goedhart and Wessels, 2020, chapter 10) gives
        the same value as a DCF with the same assumptions, but splits it into the capital invested in the
        company and the present value of the economic profits it earns above the cost of that capital, so
        that it shows how much of the value rests on returns above the WACC. The NOPAT and the invested
        capital grow at the growth rate, so the return on capital stays that of the latest year, and the
        continuing value is McKinsey's economic profit formula, the value driver formula in other terms:

            - Economic Profit_t = NOPAT_t - WACC * Invested Capital(t-1)
            - Continuing Value = Economic Profit(T+1) / WACC + NOPAT(T+1) * (Perpetual Growth Rate / RONIC) *
            (RONIC - WACC) / (WACC * (WACC - Perpetual Growth Rate))
            - Enterprise Value = Invested Capital + Present Value of Economic Profits + Present Value of
            Continuing Value

        The Free Cash Flow to Equity Valuation discounts the Free Cash Flow to Equity, the cash flow left for the
        shareholders after the debt holders are paid, at the Cost of Equity, which gives the Equity Value directly
        (Damodaran, Investment Valuation, chapter 14).

        The formula for the Free Cash Flow to Equity Valuation is as follows:

            - Terminal Value = FCFE Projection_N * (1 + Perpetual Growth Rate) / (Cost of Equity -
              Perpetual Growth Rate)
            - Equity Value = Present Value of FCFE Projections + Present Value of Terminal Value
            - Intrinsic Value = Equity Value / Weighted Average Shares Diluted

        Where the FCFE Projections are the projected Free Cash Flows to Equity, discounted at the Cost of Equity, and
        N is the number of projection periods.

        The Free Cash Flow to Equity valuation gives the equity value directly, so its value per share sits beside the
        share price without subtracting the debt again. Because the free cash flow to equity counts the net borrowing,
        a company that raises debt to fund its projections shows a higher value, so check the leverage assumption
        before comparing it with the firm-level value.

        For more information, see the following book:

        - Damodaran, A. (2012). "Investment Valuation." Wiley, 3rd edition, chapters 12 to 15.
        - Koller, T., Goedhart, M. and Wessels, D. (2020). "Valuation: Measuring and Managing the
          Value of Companies." Wiley, 7th edition, chapter 14.

        Also known as: DCF, discounted cash flow, fair value, intrinsic value.

        Args:
            growth_rate (float, list or dict, optional): The growth rate to use for the cash flow projections. Can be
            one number to use for all tickers, or a list or dict that contains a growth rate for each ticker.
            Defaults to None, which uses the growth the company's reinvestment supports (Damodaran): the
            Reinvestment Rate times the Return on Invested Capital, its reinvestment (NOPAT minus the Free Cash
            Flow to Firm) per year as a share of its invested capital (equity plus debt) over the data up to
            the period valued: the latest period, or each period with `historical=True`.
            perpetual_growth_rate (float, list or dict, optional): The perpetual growth rate to use for the
            terminal value. Can be one number to use for all tickers, or a list or dict that contains a perpetual
            growth rate for each ticker. Defaults to None, which uses the company's growth (as for growth_rate)
            kept within 0 and the long-run growth rate of 2.5%, and 2.5% where it has none.
            weighted_average_cost_of_capital (float, list or dict, optional): The weighted average cost of capital
            used to discount the projected cash flows and to calculate the terminal value. Can be one number to
            use for all tickers, or a list or dict that contains a weighted average cost of capital for each
            ticker. Defaults to None, which uses the Weighted Average Cost of Capital of each company of the
            period valued, calculated over a year (the last 4 quarters with quarterly data, with a beta of
            their daily returns). With the Free Cash Flow to Equity it is the cost of equity instead, which
            defaults to the Cost of Equity of the weighted average cost of capital (the Capital Asset
            Pricing Model) of the period valued. A period can have no rate, such as one with debt and no
            interest expense, which has no cost of debt: that period is not valued with `historical=True`,
            while the valuation of the latest period then uses the rate of the latest period with one and a
            warning names that period and rate.
            periods (int, optional): The number of periods to use for the cash flow projections, at least 1.
                Defaults to 5.
            cash_flow_type (str, optional): The type of cash flow to use for the cash flow projections. Both
                reported cash flows are after interest, so discounting them at the WACC and subtracting the debt
                counts the cost of debt twice. Options are: "Free Cash Flow to Firm", "Free Cash Flow to Equity"
                (Free Cash Flow to Equity Valuation, discounted at the cost of equity into the equity value),
                "Free Cash Flow" (as reported on the cash flow statement), "Operating Cash Flow" (as reported
                on the cash flow statement), "Economic Profit" (the economic profit valuation from the NOPAT
                and the invested capital, not historically and with its own continuing value). Defaults to
                "Free Cash Flow to Firm".
            trailing (int | None, optional): The number of trailing periods to sum for the base cash flow.
                The window counts calendar periods, so a period without a report makes it NaN.
            When set, uses the sum of the latest N consecutive calendar periods that are all reported instead
            of only the most recent period. Defaults to None, which uses 4 (the trailing twelve months) with
            quarterly data and the most recent year with yearly data.
            historical (bool, optional): Whether to value every period instead of only the most recent one,
            which gives the intrinsic value per share over time. Each period is valued from the base cash
            flow ending in it and the cash, debt and shares reported at its end. Defaults to False.
            terminal_method (str, optional): How the terminal value is calculated. Options are: "perpetuity"
                (the growing perpetuity of the last cash flow), "value_driver" (McKinsey's value driver formula
                on the NOPAT), "exit_multiple" (a multiple of the EBITDA at the end of the projection). The
                last two value the Free Cash Flow to Firm, not historically. Defaults to "perpetuity".
            return_on_new_invested_capital (float, list or dict, optional): The RONIC of the value driver
                formula and of the continuing value of the economic profit valuation, one number or one per
                ticker. Defaults to None, which uses the WACC: growth beyond
                the projection then adds no value, McKinsey's recommendation for companies without a lasting
                competitive advantage.
            exit_multiple (float, list or dict, optional): The EV/EBITDA multiple of the exit, one number or
                one per ticker. Defaults to None, which uses the company's current Enterprise Value over its
                latest (trailing) EBITDA.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: DataFrame containing per ticker the Terminal Value, the Cash Flow
            Projection (the last projected cash flow), the Present Value of Cash Flows, the
            Present Value of Terminal Value, the Enterprise Value, the Equity Value and the
            Intrinsic Value, or for the historical valuation the intrinsic value per share for
            each ticker (rows) and period (columns). The economic profit valuation has the Invested
            Capital, the Economic Profit Projection (of the last projected year), the Present Value of
            Economic Profits, the Continuing Value and its Present Value in place of the cash flow rows.

        Notes:
        - N is the periods argument. The Free Cash Flow to the Firm and to Equity are those of
          the free cash flow to firm and the free cash flow to equity.
        - The results are highly dependent on the input. Therefore, think carefully about each input parameter to
        ensure the results are accurate (given your beliefs)
        - The growth rate, perpetual growth rate and WACC are annual rates, so the base cash flow is an annual
        one: with quarterly data the four quarters of the latest year with all four reported are summed. A
        company reporting half-yearly has no such year and is not valued with quarterly data (use yearly
        data). Setting `trailing` with yearly data sums several years into one base cash flow, which logs a
        warning.
        - The WACC must be greater than the perpetual growth rate; otherwise the terminal value is infinite
        and the valuation is not calculated. Within 2 percentage points of it the valuation is calculated
        with a warning, as a tenth of a percentage point on either rate then moves it by about 5%.
        - The cash flows are discounted at the end of each period and the Terminal Value at the end
        of the last projected period, so the Present Value of Cash Flows and the Present Value of
        Terminal Value add up to the Enterprise Value and show how much of it the terminal value
        carries.
        - The Total Debt, Cash and Cash Equivalents and Short Term Investments are those of the most
        recent period. Short Term Investments are added back with the cash, the same cash and marketable
        securities the enterprise value breakdown deducts, and count as 0 when the balance sheet has no
        such row.
        - The Equity Value is divided by the Weighted Average Shares Diluted of the most recent period.
        - With the Free Cash Flow to Equity no cash, debt, minority interest or preferred stock is added or
        deducted: the cash flow is already after the payments to and from the debt holders, and the Net
        Income it starts from includes the interest earned on the cash, so adding the cash would count
        it twice. Its Net Borrowing makes it lumpy, so a `trailing` sum of several years or a given
        growth rate keeps one year's borrowing from driving the projection. The growth rate defaults to
        the reinvestment growth of the operating income, as for the other cash flows.
        - The economic profit valuation starts from the NOPAT of the latest year (EBIT after the
          effective tax rate, as in the economic value added) and the Invested Capital (Total Equity
          plus Total Debt) at its end. With the RONIC equal to the WACC, its default, the growth after
          the projection adds no value and the continuing value is the next economic profit as a
          perpetuity.
        - In the historical valuation no period uses figures reported after it, so the series
          shows what this DCF gave at each period end, with the growth and WACC known at that
          period end when they are not given. A period whose cash flow, cash, debt or shares are
          missing is NaN, while the single valuation takes the most recent value of each.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["ADBE", "CRM", "INTU"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_intrinsic_valuation().xs("Intrinsic Value", level=1)
        ```

        Which returns:

        |      |   Periods = 5 |
        |:-----|--------------:|
        | ADBE |      213.31   |
        | CRM  |       67.9174 |
        | INTU |      172.144  |
        """
        check_option(
            "cash_flow_type",
            cash_flow_type,
            [
                "Free Cash Flow to Firm",
                "Free Cash Flow to Equity",
                "Free Cash Flow",
                "Operating Cash Flow",
                "Economic Profit",
            ],
        )
        # The Free Cash Flow to Equity is discounted at the Cost of Equity into the equity value directly.
        to_equity = cash_flow_type == "Free Cash Flow to Equity"
        validate_window("periods", periods, 1)
        check_option(
            "terminal_method",
            terminal_method,
            ("perpetuity", "value_driver", "exit_multiple"),
        )
        if cash_flow_type == "Economic Profit" and (
            historical or terminal_method != "perpetuity"
        ):
            raise InvalidArgumentError(
                'cash_flow_type="Economic Profit" has its own continuing value and values the latest '
                'period only. Use historical=False and terminal_method="perpetuity".'
            )
        if terminal_method != "perpetuity" and (
            cash_flow_type != "Free Cash Flow to Firm" or historical
        ):
            raise InvalidArgumentError(
                f'terminal_method="{terminal_method}" values the Free Cash Flow to Firm, as its '
                "NOPAT and EBITDA are those of the whole firm, and not historically. Use "
                'cash_flow_type="Free Cash Flow to Firm" and historical=False, or '
                'terminal_method="perpetuity".'
            )

        # The growth and discount rates are annual, so a quarterly base cash flow is the trailing twelve months.
        if trailing is None and self._quarterly:
            trailing = 4
        elif trailing and not self._quarterly:
            logger.warning(
                "The trailing parameter sums %s years of cash flow into the base cash flow of the DCF, "
                "while the growth rates and the WACC are annual rates.",
                trailing,
            )

        if cash_flow_type == "Economic Profit":
            return self._economic_profit_valuation(
                growth_rate,
                perpetual_growth_rate,
                weighted_average_cost_of_capital,
                return_on_new_invested_capital,
                periods,
                trailing,
                rounding,
            )

        if cash_flow_type == "Free Cash Flow to Firm":
            free_cash_flow_to_firm = self.get_free_cash_flow_to_firm(rounding=15)
            require_input(free_cash_flow_to_firm, "free cash flow to firm")
            cash_flows = free_cash_flow_to_firm.xs("Free Cash Flow to Firm", level=1)
        elif to_equity:
            free_cash_flow_to_equity = self.get_free_cash_flow_to_equity(rounding=15)
            require_input(free_cash_flow_to_equity, "free cash flow to equity")
            cash_flows = free_cash_flow_to_equity.xs(
                "Free Cash Flow to Equity", level=1
            )
        else:
            cash_flows = self._cash_flow_statement.loc[:, cash_flow_type, :]

        operating_growth = cache(self._operating_growth)

        if historical:
            # Every period is valued with the rates and growth known at its end.
            periods_index = cash_flows.columns
            return self._historical_intrinsic_values(
                cash_flows=cash_flows,
                growth_rates=helpers.rates_per_period(
                    growth_rate,
                    self._tickers,
                    periods_index,
                    "growth rate",
                    operating_growth,
                ),
                perpetual_growth_rates=helpers.rates_per_period(
                    perpetual_growth_rate,
                    self._tickers,
                    periods_index,
                    "perpetual growth rate",
                    lambda: self._stable_growth(operating_growth()),
                ),
                waccs=helpers.rates_per_period(
                    weighted_average_cost_of_capital,
                    self._tickers,
                    periods_index,
                    (
                        "cost of equity"
                        if to_equity
                        else "weighted average cost of capital"
                    ),
                    (
                        self._cost_of_equity
                        if to_equity
                        else self._weighted_average_cost_of_capital_rates
                    ),
                ),
                periods=periods,
                trailing=trailing,
                rounding=rounding,
                to_equity=to_equity,
            )

        growth_rate_dict = helpers.rates_per_ticker(
            growth_rate,
            self._tickers,
            "growth rate",
            lambda: self._latest(operating_growth()),
        )
        perpetual_growth_rate_dict = helpers.rates_per_ticker(
            perpetual_growth_rate,
            self._tickers,
            "perpetual growth rate",
            lambda: self._stable_growth(self._latest(operating_growth())),
        )
        wacc_dict = helpers.rates_per_ticker(
            weighted_average_cost_of_capital,
            self._tickers,
            "cost of equity" if to_equity else "weighted average cost of capital",
            (
                self._latest_cost_of_equity
                if to_equity
                else self._latest_weighted_average_cost_of_capital
            ),
        )

        terminal_values = (
            self._terminal_values(
                terminal_method,
                free_cash_flow_to_firm,
                trailing,
                periods,
                return_on_new_invested_capital,
                exit_multiple,
            )
            if terminal_method != "perpetuity"
            else {}
        )

        intrinsic_values_dict = {}
        for ticker in self._tickers:
            perpetual_growth_rate_float = perpetual_growth_rate_dict[ticker]
            growth_rate_float = growth_rate_dict[ticker]
            weighted_average_cost_of_capital_float = wacc_dict[ticker]
            if not helpers.exceeds_growth(
                ticker,
                weighted_average_cost_of_capital_float,
                perpetual_growth_rate_float,
                "weighted average cost of capital",
            ):
                continue
            # A value per share needs the shares, which the Total of a basket has none of.
            shares_outstanding = self._income_statement.loc[
                ticker, "Weighted Average Shares Diluted"
            ].dropna()
            if shares_outstanding.empty:
                continue
            # Summed on the calendar periods before the NaNs are dropped, so that the base is the
            # latest complete trailing window: a company reporting half-yearly has no complete
            # four-quarter year and is not valued, rather than summing two years of cash flow.
            cash_flow_series = (
                trailing_sum(cash_flows.loc[[ticker]], trailing).loc[ticker].dropna()
            )
            if cash_flow_series.empty:
                logger.warning(
                    "%s has no %s with a %s, so its intrinsic value is not calculated.",
                    ticker,
                    f"{trailing} periods in a row" if trailing else "period",
                    cash_flow_type,
                )
                continue

            terminal_value = (
                None
                if terminal_method == "perpetuity"
                else terminal_values[ticker](
                    growth_rate_float,
                    perpetual_growth_rate_float,
                    weighted_average_cost_of_capital_float,
                )
            )
            if terminal_value is not None and not np.isfinite(terminal_value):
                logger.warning(
                    "%s has no %s terminal value (a NOPAT or EBITDA, or a positive RONIC or exit "
                    "multiple, is missing), so its intrinsic value is not calculated.",
                    ticker,
                    terminal_method.replace("_", " "),
                )
                continue

            intrinsic_values_dict[ticker] = intrinsic_model.get_intrinsic_value(
                terminal_value=terminal_value,
                cash_flow=cash_flow_series.iloc[-1],
                growth_rate=growth_rate_float,
                perpetual_growth_rate=perpetual_growth_rate_float,
                weighted_average_cost_of_capital=weighted_average_cost_of_capital_float,
                **{
                    # The equity value of the FCFE needs no bridge from an enterprise value.
                    name: 0.0 if to_equity else value
                    for name, value in self._latest_capital(ticker).items()
                    if name != "shares_outstanding"
                },
                shares_outstanding=shares_outstanding.iloc[-1],
                periods=periods,
            )
            intrinsic_values_dict[ticker] = intrinsic_values_dict[ticker].pipe(
                apply_rounding, rounding if rounding is not None else self._rounding
            )

        if not intrinsic_values_dict:
            return pd.DataFrame()

        return pd.concat(intrinsic_values_dict).loc[:, self._start_date :]

    def _economic_profit_valuation(
        self,
        growth_rate: float | list | dict[str, float] | None,
        perpetual_growth_rate: float | list | dict[str, float] | None,
        weighted_average_cost_of_capital: float | list | dict[str, float] | None,
        return_on_new_invested_capital: float | list | dict[str, float] | None,
        periods: int,
        trailing: int | None,
        rounding: int | None,
    ) -> pd.DataFrame:
        """
        The economic profit valuation of the intrinsic valuation for every ticker, from the
        latest NOPAT and invested capital and the rates given or of each company, as the DCF
        takes them.
        """
        operating_growth = cache(self._operating_growth)
        growth = helpers.rates_per_ticker(
            growth_rate,
            self._tickers,
            "growth rate",
            lambda: self._latest(operating_growth()),
        )
        perpetual = helpers.rates_per_ticker(
            perpetual_growth_rate,
            self._tickers,
            "perpetual growth rate",
            lambda: self._stable_growth(self._latest(operating_growth())),
        )
        wacc = helpers.rates_per_ticker(
            weighted_average_cost_of_capital,
            self._tickers,
            "weighted average cost of capital",
            self._latest_weighted_average_cost_of_capital,
        )
        ronic = helpers.rates_per_ticker(
            return_on_new_invested_capital,
            self._tickers,
            "return on new invested capital",
            lambda: pd.Series(wacc),
        )
        nopat = calendar_periods(self._net_operating_profit_after_taxes(trailing))
        invested_capital = self._rows(
            self._balance_sheet_statement, "Total Equity"
        ) + self._rows(self._balance_sheet_statement, "Total Debt")

        values = {}
        for ticker in self._tickers:
            latest_nopat = nopat.loc[ticker].dropna()
            capital = invested_capital.loc[ticker].dropna()
            if latest_nopat.empty or capital.empty:
                logger.warning(
                    "%s has no NOPAT or invested capital, so its economic profit valuation is not "
                    "calculated.",
                    ticker,
                )
                continue
            if not helpers.exceeds_growth(
                ticker,
                wacc[ticker],
                perpetual[ticker],
                "weighted average cost of capital",
            ):
                continue
            capital_items = self._latest_capital(ticker)
            values[ticker] = intrinsic_model.get_economic_profit_value(
                net_operating_profit_after_taxes=float(latest_nopat.iloc[-1]),
                invested_capital=float(capital.iloc[-1]),
                growth_rate=growth[ticker],
                perpetual_growth_rate=perpetual[ticker],
                weighted_average_cost_of_capital=wacc[ticker],
                return_on_new_invested_capital=ronic[ticker],
                periods=periods,
                **capital_items,
            ).pipe(apply_rounding, rounding if rounding is not None else self._rounding)

        if not values:
            return pd.DataFrame()

        return pd.concat(values)

    def _terminal_values(
        self,
        terminal_method: str,
        free_cash_flow_to_firm: pd.DataFrame,
        trailing: int | None,
        periods: int,
        return_on_new_invested_capital: float | list | dict[str, float] | None,
        exit_multiple: float | list | dict[str, float] | None,
    ) -> dict:
        """
        Per ticker a function of the growth rate, perpetual growth rate and WACC that gives the
        value driver or exit multiple terminal value of the intrinsic valuation, from the latest
        (trailing) NOPAT or EBITDA.
        """
        if terminal_method == "value_driver":
            nopat = self._latest(
                trailing_sum(
                    free_cash_flow_to_firm.xs(
                        "Net Operating Profit After Taxes", level=1
                    ),
                    trailing,
                )
            ).reindex(self._tickers)
            ronic = helpers.rates_per_ticker(
                return_on_new_invested_capital,
                self._tickers,
                "return on new invested capital",
                lambda: pd.Series(np.nan, index=self._tickers),
            )

            return {
                ticker: partial(
                    self._value_driver_terminal_value,
                    nopat=nopat[ticker],
                    ronic=ronic[ticker],
                    periods=periods,
                )
                for ticker in self._tickers
            }

        ebitda = self._latest(
            trailing_sum(self._rows(self._income_statement, "EBITDA"), trailing)
        ).reindex(self._tickers)
        enterprise_value = self._latest(
            self.get_enterprise_value_breakdown(rounding=15).xs(
                "Enterprise Value", level=1
            )
        ).reindex(self._tickers)
        multiples = helpers.rates_per_ticker(
            exit_multiple,
            self._tickers,
            "exit multiple",
            lambda: enterprise_value / ebitda.where(ebitda > 0),
        )

        return {
            ticker: partial(
                self._exit_multiple_terminal_value,
                ebitda=ebitda[ticker],
                multiple=multiples[ticker],
                periods=periods,
            )
            for ticker in self._tickers
        }

    @staticmethod
    def _value_driver_terminal_value(
        growth_rate: float,
        perpetual_growth_rate: float,
        weighted_average_cost_of_capital: float,
        nopat: float,
        ronic: float,
        periods: int,
    ) -> float:
        """The value driver terminal value at the end of the projection (RONIC = WACC by default)."""
        return intrinsic_model.get_value_driver_terminal_value(
            net_operating_profit_after_taxes=nopat
            * (1 + growth_rate) ** periods
            * (1 + perpetual_growth_rate),
            perpetual_growth_rate=perpetual_growth_rate,
            weighted_average_cost_of_capital=weighted_average_cost_of_capital,
            return_on_new_invested_capital=(
                weighted_average_cost_of_capital if np.isnan(ronic) else ronic
            ),
        )

    @staticmethod
    def _exit_multiple_terminal_value(
        growth_rate: float,
        perpetual_growth_rate: float,  # noqa: ARG004
        weighted_average_cost_of_capital: float,  # noqa: ARG004
        ebitda: float,
        multiple: float,
        periods: int,
    ) -> float:
        """The EBITDA at the end of the projection times the exit multiple."""
        if not multiple > 0:
            return np.nan

        return ebitda * (1 + growth_rate) ** periods * multiple

    def _historical_intrinsic_values(
        self,
        cash_flows: pd.DataFrame,
        growth_rates: pd.DataFrame,
        perpetual_growth_rates: pd.DataFrame,
        waccs: pd.DataFrame,
        periods: int,
        trailing: int | None,
        rounding: int | None,
        to_equity: bool = False,
    ) -> pd.DataFrame:
        """
        The intrinsic value per share of every period, each from the base cash flow ending
        in that period, the cash, debt and shares reported at its end and the rates of that
        period (ticker by period frames), so that no period uses figures reported after it.
        With `to_equity` the cash flows are to equity and give the equity value directly, so
        no cash, debt, minority interest or preferred stock is added or deducted.
        """
        cash_flows = cash_flows.reindex(self._tickers)
        base_cash_flows = trailing_sum(cash_flows, trailing)
        cash = self._rows(self._balance_sheet_statement, "Cash and Cash Equivalents")
        debt = self._rows(self._balance_sheet_statement, "Total Debt")
        # Added back with the cash, and the minority interest and preferred stock deducted
        # with the debt, as get_enterprise_value_breakdown does the reverse; not reported
        # counts as zero.
        investments = self._rows(
            self._balance_sheet_statement, "Short Term Investments"
        ).fillna(0)
        minority_interest = self._rows(
            self._balance_sheet_statement, "Minority Interest"
        ).fillna(0)
        preferred_stock = self._rows(
            self._balance_sheet_statement, "Preferred Stock"
        ).fillna(0)
        shares = self._rows(self._income_statement, "Weighted Average Shares Diluted")
        if to_equity:
            cash, debt, investments, minority_interest, preferred_stock = (
                pd.DataFrame(0.0, index=frame.index, columns=frame.columns)
                for frame in [
                    cash,
                    debt,
                    investments,
                    minority_interest,
                    preferred_stock,
                ]
            )

        intrinsic_values = pd.DataFrame(
            float("nan"), index=self._tickers, columns=base_cash_flows.columns
        )
        waccs = waccs.reindex(columns=base_cash_flows.columns)
        perpetual_growth_rates = perpetual_growth_rates.reindex(
            columns=base_cash_flows.columns
        )
        growth_rates = growth_rates.reindex(columns=base_cash_flows.columns)
        exceeds = helpers.exceeds_growth_per_period(
            waccs, perpetual_growth_rates, "weighted average cost of capital"
        )
        for ticker in self._tickers:
            for period in base_cash_flows.columns:
                if not exceeds.loc[ticker, period]:
                    continue
                inputs = [
                    base_cash_flows.loc[ticker, period],
                    cash.loc[ticker, period],
                    debt.loc[ticker, period],
                    shares.loc[ticker, period],
                    growth_rates.loc[ticker, period],
                    waccs.loc[ticker, period],
                ]
                if (
                    any(pd.isna(value) for value in inputs)
                    or not shares.loc[ticker, period]
                ):
                    continue
                intrinsic_values.loc[ticker, period] = (
                    intrinsic_model.get_intrinsic_value(
                        cash_flow=float(base_cash_flows.loc[ticker, period]),
                        growth_rate=float(growth_rates.loc[ticker, period]),
                        perpetual_growth_rate=float(
                            perpetual_growth_rates.loc[ticker, period]
                        ),
                        weighted_average_cost_of_capital=float(
                            waccs.loc[ticker, period]
                        ),
                        cash_and_cash_equivalents=float(cash.loc[ticker, period]),
                        total_debt=float(debt.loc[ticker, period]),
                        short_term_investments=float(investments.loc[ticker, period]),
                        minority_interest=float(minority_interest.loc[ticker, period]),
                        preferred_stock=float(preferred_stock.loc[ticker, period]),
                        shares_outstanding=float(shares.loc[ticker, period]),
                        periods=periods,
                    )
                    .loc["Intrinsic Value"]
                    .iloc[0]
                )

        intrinsic_values = apply_rounding(
            intrinsic_values.dropna(axis=1, how="all"),
            rounding if rounding is not None else self._rounding,
        )
        return slice_periods(intrinsic_values, self._start_date, self._end_date)

    @handle_errors
    def get_free_cash_flow_to_firm(
        self,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        trailing: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Free Cash Flow to the Firm (FCFF) is the cash flow available to all providers of
        capital, both debt and equity holders.

        Free Cash Flow to the Firm (FCFF) is the cash flow available to all providers of capital, both debt and
        equity holders: what is left after the company has paid all of its operating expenses and taxes and
        invested in the assets needed to sustain and grow its operations. It answers how much cash the business
        itself generates, whatever way it is financed. Because it is measured before any financing cash flows, it
        is the cash flow that a discounted cash flow valuation discounts at the weighted average cost of capital
        into the enterprise value (Damodaran, 2012).

        The formula for the Free Cash Flow to the Firm is as follows:

        - NOPAT = EBIT * (1 - Corporate Tax Rate)
        - FCFF = NOPAT + Depreciation and Amortization - Capital Expenditure - Change in Net Working Capital

        Where EBIT is the reported Operating Income, Corporate Tax Rate the effective tax rate (Income Tax Expense
        over Income Before Tax, kept within 0 and 1), NOPAT the net operating profit after taxes, Depreciation and
        Amortization the non-cash charge of the income statement, and Capital Expenditure and Change in Net
        Working Capital the amounts spent on fixed assets and the increase in working capital from the cash flow
        statement, both as positive amounts. The flows cover one period, or the sum of the trailing periods
        when a trailing window is given, in the reporting currency.

        A positive FCFF means the operations fund their own investment and leave cash for lenders and
        shareholders; a negative one means the company invests more than it earns and needs financing, which is
        healthy for a young company investing in returns above its cost of capital and a warning for a mature one.
        The FCFF is lumpy, as capital spending comes in waves, so read it over several years and against the
        NOPAT: the gap between the two is the reinvestment, and the reinvestment over the invested capital is
        the growth it can support. Compare it with the free cash flow to equity, which deducts the payments to
        lenders, and with the reported free cash flow, which is after interest.

        The capital expenditure covers only the purchases of fixed assets, so a company that grows by
        acquisitions shows a high FCFF while it spends its cash on businesses it buys. The change in working
        capital of the cash flow statement swings with the timing of payments around the period end, and a
        company that stretches its suppliers at the year end lifts its FCFF for that year only. Since IFRS 16,
        lease payments are split into depreciation of the right-of-use assets and interest, and the new leases
        do not count as capital expenditure, so the FCFF of a lease-heavy company is higher than under the old
        rules while the lease payments come out of the financing cash flows instead. The effective tax rate of a
        single year includes one-off tax items, and a year without a pre-tax profit gets a tax rate of 0, so its
        operating profit counts as untaxed. Share-based compensation is an expense under IFRS 2 that the EBIT includes, so
        it lowers the FCFF here, unlike in measures that start from the operating cash flow.

        Also known as: FCFF, unlevered free cash flow.

        For more information, see the following sources:

        - Damodaran, A. (2012). "Investment Valuation." Wiley, 3rd edition, chapter 15.
        - IFRS Foundation, IFRS 16 Leases: https://www.ifrs.org/issued-standards/list-of-standards/ifrs-16-leases/
        - IFRS Foundation, IFRS 2 Share-based Payment:
          https://www.ifrs.org/issued-standards/list-of-standards/ifrs-2-share-based-payment/

        Args:
            rounding (int, optional): The number of decimals to round the results to. Defaults to None.
            growth (bool, optional): Whether to calculate the growth of the values. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            trailing (int | None, optional): The trailing period to use for the calculation. The window counts
                calendar periods, so a period without a report makes it NaN. Defaults to None.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: DataFrame containing the FCFF and its components.

        Notes:
        - EBIT is the reported Operating Income, as in the Altman Z-Score and Economic Value
        Added calculations elsewhere in this module.
        - The Corporate Tax Rate is the effective tax rate (Income Tax Expense / Income Before Tax)
        kept within 0 and 1, and 0 for a period without a pre-tax profit, the same rate the
        Weighted Average Cost of Capital uses.
        - The Capital Expenditure and Change in Working Capital line items from the cash flow
        statement are stored using a cash-flow-impact sign convention (a use of cash is
        negative). This method negates them internally so that they represent positive
        magnitudes (amount spent / amount of the increase), matching the FCFF formula above.
        See the free cash flow to firm in the Intrinsic module for details.
        - FCFF is the default base cash flow of the intrinsic valuation, which discounts it
        at the Weighted Average Cost of Capital.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["XOM", "CVX"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_free_cash_flow_to_firm().xs("Free Cash Flow to Firm", level=1)
        ```

        Which returns:

        |     |        2021 |        2022 |        2023 |        2024 |        2025 |
        |:----|------------:|------------:|------------:|------------:|------------:|
        | CVX | 1.98409e+10 | 3.51075e+10 | 2.2617e+10  | 1.97109e+10 | 1.16812e+10 |
        | XOM | 3.08399e+10 | 5.28525e+10 | 2.78286e+10 | 2.68446e+10 | 1.83253e+10 |
        """
        fcff = {}

        income_tax_expense = trailing_sum(
            self._income_statement.loc[:, "Income Tax Expense", :], trailing
        )
        income_before_tax = trailing_sum(
            self._income_statement.loc[:, "Income Before Tax", :], trailing
        )
        depreciation_and_amortization = trailing_sum(
            self._cash_flow_statement.loc[:, "Depreciation and Amortization", :],
            trailing,
        )
        capital_expenditure = -1 * (
            trailing_sum(
                self._cash_flow_statement.loc[:, "Capital Expenditure", :], trailing
            )
        )
        change_in_net_working_capital = -1 * (
            trailing_sum(
                self._cash_flow_statement.loc[:, "Change in Working Capital", :],
                trailing,
            )
        )

        ebit = self._earnings_before_interest_and_taxes(trailing)
        # The tax rate the WACC uses: kept within 0 and 1 and 0 without a pre-tax profit, so that a tax benefit does not lift NOPAT above EBIT and a loss year is not taxed at the ratio of two negatives.  # noqa: E501
        effective_tax_rate = wacc_model.get_corporate_tax_rate(
            income_tax_expense=income_tax_expense,
            income_before_tax=income_before_tax,
        )

        fcff["Net Operating Profit After Taxes"] = (
            eva_model.get_net_operating_profit_after_taxes(
                ebit=ebit,
                effective_tax_rate=effective_tax_rate,
            )
        )
        fcff["Depreciation and Amortization"] = depreciation_and_amortization
        fcff["Capital Expenditure"] = capital_expenditure
        fcff["Change in Net Working Capital"] = change_in_net_working_capital

        fcff["Free Cash Flow to Firm"] = intrinsic_model.get_free_cash_flow_to_firm(
            net_operating_profit_after_taxes=fcff["Net Operating Profit After Taxes"],
            depreciation_and_amortization=fcff["Depreciation and Amortization"],
            capital_expenditure=fcff["Capital Expenditure"],
            change_in_net_working_capital=fcff["Change in Net Working Capital"],
        )

        return self._finalize_components(
            fcff, rounding, growth, lag, standardize, transform=transform
        )

    @handle_errors
    def get_free_cash_flow_to_equity(
        self,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        trailing: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Free Cash Flow to Equity (FCFE) is the cash flow available to a company's common equity
        holders.

        Free Cash Flow to Equity (FCFE) is the cash flow available to a company's common equity holders: what
        is left after all operating expenses, taxes, reinvestment needs, and net payments to (or from) debt
        holders have been accounted for. It answers how much cash the company could pay out to its shareholders
        as dividends and buybacks without running down its cash or changing its plans. Damodaran (2012) uses it
        as the potential dividend: unlike the free cash flow to the firm it is a levered cash flow, after the
        interest and the debt flows, so it is discounted at the cost of equity, not the weighted average cost of
        capital, when it values the equity directly.

        The formula for the Free Cash Flow to Equity is as follows:

        - FCFE = Net Income + Depreciation and Amortization - Capital Expenditure - Change in Net Working Capital
          + Net Borrowing

        Where Net Income is the bottom line of the income statement (after interest and taxes), Depreciation and
        Amortization the non-cash charge of the income statement, Capital Expenditure and Change in Net Working
        Capital the amounts spent on fixed assets and the increase in working capital from the cash flow
        statement, both as positive amounts, and Net Borrowing the Net Debt Issued of the cash flow statement,
        the new debt minus the repayments. The flows cover one period, or the sum of the trailing periods when a
        trailing window is given, in the reporting currency.

        A positive FCFE is cash the company can return to its shareholders; a negative one means it needs new
        equity or has to draw on its cash. Comparing the FCFE with what the company actually pays out in dividends
        and buybacks shows whether it hoards cash, pays out what it can afford, or pays more than it generates
        and funds the difference with debt or its cash balance. Read it over several years, as both the
        investment and the borrowing come in waves, and next to the free cash flow to the firm, the difference
        being mainly the after-tax interest and the net borrowing, and the residual income, its accrual-based
        counterpart for valuing the equity.

        The net borrowing makes the FCFE as high as the company chooses to borrow: a year with a large bond issue
        shows a high FCFE that is not sustainable, and a year of repayments a low one, so a valuation should use
        the borrowing that keeps the leverage stable rather than that of one year. The net income here includes
        the preferred dividends, which belong to the preferred shareholders, so the FCFE overstates what the
        common shareholders can receive where there is preferred stock. The capital expenditure covers only the
        purchases of fixed assets, so a company that grows by acquisitions shows a high FCFE while it spends its
        cash on businesses it buys, and one-off gains and losses in the net income that are not cash, such as an
        impairment under IAS 36, move it without any cash moving. Since IFRS 16 the principal of the lease
        payments is a financing cash flow that the net borrowing may not include, which overstates the FCFE of
        lease-heavy companies.

        Also known as: FCFE, levered free cash flow.

        For more information, see the following sources:

        - Damodaran, A. (2012). "Investment Valuation." Wiley, 3rd edition, chapter 14.
        - IFRS Foundation, IAS 36 Impairment of Assets:
          https://www.ifrs.org/issued-standards/list-of-standards/ias-36-impairment-of-assets/
        - IFRS Foundation, IFRS 16 Leases: https://www.ifrs.org/issued-standards/list-of-standards/ifrs-16-leases/

        Args:
            rounding (int, optional): The number of decimals to round the results to. Defaults to None.
            growth (bool, optional): Whether to calculate the growth of the values. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            trailing (int | None, optional): The trailing period to use for the calculation. The window counts
                calendar periods, so a period without a report makes it NaN. Defaults to None.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: DataFrame containing the FCFE and its components.

        Notes:
        - The Capital Expenditure and Change in Working Capital line items from the cash flow
        statement are stored using a cash-flow-impact sign convention (a use of cash is
        negative). This method negates them internally so that they represent positive
        magnitudes, matching the FCFE formula above. Net Debt Issued (used as
        Net Borrowing) is already reported using the cash-flow-impact convention (a positive
        value means the company was a net borrower) and is therefore used as-is.
        - FCFE is the natural cash-flow-based counterpart to Residual Income
        for equity-only valuation, in the same way FCFF is the
        counterpart to Economic Value Added for firm-level valuation.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["CMCSA", "CHTR", "VZ"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_free_cash_flow_to_equity().xs("Free Cash Flow to Equity", level=1)
        ```

        Which returns:

        |       |       2021 |       2022 |       2023 |        2024 |       2025 |
        |:------|-----------:|-----------:|-----------:|------------:|-----------:|
        | CHTR  | 1.5532e+10 | 1.1e+10    | 1.955e+09  | -1.31e+09   | 2.43e+09   |
        | CMCSA | 6.168e+09  | 3.618e+09  | 1.1394e+10 |  1.6448e+10 | 2.1732e+10 |
        | VZ    | 3.9649e+10 | 1.5507e+10 | 8.042e+09  |  1.0354e+10 | 2.3559e+10 |
        """
        fcfe = {}

        net_income = trailing_sum(
            self._income_statement.loc[:, "Net Income", :], trailing
        )
        depreciation_and_amortization = trailing_sum(
            self._cash_flow_statement.loc[:, "Depreciation and Amortization", :],
            trailing,
        )
        capital_expenditure = -1 * (
            trailing_sum(
                self._cash_flow_statement.loc[:, "Capital Expenditure", :], trailing
            )
        )
        change_in_net_working_capital = -1 * (
            trailing_sum(
                self._cash_flow_statement.loc[:, "Change in Working Capital", :],
                trailing,
            )
        )
        net_borrowing = trailing_sum(
            self._cash_flow_statement.loc[:, "Net Debt Issued", :], trailing
        )

        fcfe["Net Income"] = net_income
        fcfe["Depreciation and Amortization"] = depreciation_and_amortization
        fcfe["Capital Expenditure"] = capital_expenditure
        fcfe["Change in Net Working Capital"] = change_in_net_working_capital
        fcfe["Net Borrowing"] = net_borrowing

        fcfe["Free Cash Flow to Equity"] = intrinsic_model.get_free_cash_flow_to_equity(
            net_income=fcfe["Net Income"],
            depreciation_and_amortization=fcfe["Depreciation and Amortization"],
            capital_expenditure=fcfe["Capital Expenditure"],
            change_in_net_working_capital=fcfe["Change in Net Working Capital"],
            net_borrowing=fcfe["Net Borrowing"],
        )

        return self._finalize_components(
            fcfe, rounding, growth, lag, standardize, transform=transform
        )

    def _complete_period_dividends(self) -> pd.DataFrame:
        """
        The Dividends per Share of every complete period. The periods the start date cuts
        into (the year of the start date) take their dividends from the daily data of a year
        before the start date where it covers them. A period the data covers only part of, at
        either end (such as the current, unfinished year), is dropped, since its dividends
        would understate the base dividend and the growth of the dividend discount models.

        Returns:
            pd.DataFrame: The Dividends per Share per period (rows) and ticker (columns).
        """
        dividends_per_share = self._historical_data[
            "quarterly" if self._quarterly else "yearly"
        ]["Dividends"]

        if dividends_per_share.empty:
            return dividends_per_share

        daily = self._historical_data["daily"]
        first_observation = daily.index[0].to_timestamp()
        lookback = self._historical_data.get("lookback")
        if (
            lookback is not None
            and not lookback.empty
            and "Dividends" in lookback.columns.get_level_values(0)
        ):
            first_observation = min(first_observation, lookback.index[0].to_timestamp())
            # The periods before the start date, summed as the period data is.
            dividends = lookback["Dividends"].reindex(
                columns=dividends_per_share.columns
            )
            dividends_per_share = (
                dividends.groupby(
                    dividends.index.asfreq(dividends_per_share.index.freqstr)
                )
                .sum()
                .loc[: dividends_per_share.index[0]]
                .combine_first(dividends_per_share)
            )
        last_observation = daily.index[-1].to_timestamp()

        # A period counts as complete when at most one business day of it is missing from the data, which allows for an exchange holiday (such as Good Friday) on the first or last business day of the period.  # noqa: E501
        first_period_start = dividends_per_share.index[0].start_time.normalize()
        last_period_end = dividends_per_share.index[-1].end_time.normalize()
        missing_at_start = len(
            pd.bdate_range(first_period_start, first_observation - pd.Timedelta(days=1))
        )
        missing_at_end = len(
            pd.bdate_range(last_observation + pd.Timedelta(days=1), last_period_end)
        )

        return dividends_per_share.iloc[
            1 if missing_at_start > 1 else 0 : -1 if missing_at_end > 1 else None
        ]

    def _annual_per_share(
        self, statement: pd.DataFrame, rows: list[str], periods: pd.Index
    ) -> pd.DataFrame:
        """
        The sum of statement rows over a year (the trailing four quarters with quarterly data)
        per diluted share, per period (rows) and ticker (columns) on the given periods. A row a
        company does not report counts as zero, unless it reports none of them.
        """
        values = [self._rows(statement, row) for row in rows]
        total = sum(value.fillna(0) for value in values).where(
            pd.concat(values).notna().groupby(level=0).any().reindex(self._tickers)
        )
        annual = trailing_sum(total, 4 if self._quarterly else None)
        shares = self._rows(self._income_statement, "Weighted Average Shares Diluted")

        return (annual / shares.where(shares > 0)).T.reindex(periods)

    def _walter_values(
        self,
        dividends_per_share: pd.DataFrame,
        rate_of_return: float | list | dict[str, float] | None,
        rounding: int | None,
    ) -> pd.DataFrame:
        """
        Walter's value per share of each period (rows) and ticker (columns), from the annual
        dividends, the earnings per diluted share and the return on equity of that period.
        """
        periods = dividends_per_share.index
        earnings_per_share = self._annual_per_share(
            self._income_statement, ["Net Income"], periods
        )
        net_income = trailing_sum(
            self._rows(self._income_statement, "Net Income"),
            4 if self._quarterly else None,
        )
        equity = self._rows(self._balance_sheet_statement, "Total Equity")
        return_on_equity = (net_income / equity.where(equity > 0)).T.reindex(periods)
        rates = helpers.rates_per_period(
            rate_of_return,
            self._tickers,
            periods,
            "rate of return",
            self._cost_of_equity,
        ).T.reindex(periods)

        values = intrinsic_model.get_walter_value(
            dividends_per_share=dividends_per_share.reindex(columns=self._tickers),
            earnings_per_share=earnings_per_share,
            return_on_equity=return_on_equity,
            rate_of_return=rates,
        ).dropna(how="all")

        return apply_rounding(
            values, rounding if rounding is not None else self._rounding
        ).loc[self._start_date :]

    def _annual_dividends_per_share(self) -> pd.DataFrame:
        """
        Returns the annual Dividends per Share the dividend discount models start from: the
        dividends of each complete year, or with quarterly data the sum of the trailing four
        complete quarters. The rates of return and growth rates of these models are annual, so a
        single quarter's dividend would understate the base dividend by about a factor four.

        Returns:
            pd.DataFrame: The annual Dividends per Share per period (rows) and ticker (columns),
            without the first three quarters of quarterly data, which lack a full trailing year.
        """
        dividends_per_share = self._complete_period_dividends()

        if self._quarterly:
            # Only a full trailing year of quarters gives an annual dividend; fewer quarters would understate it.  # noqa: E501
            dividends_per_share = (
                dividends_per_share.rolling(4, min_periods=4).sum().iloc[3:]
            )

        return dividends_per_share

    @handle_errors
    @transform_result
    def get_gordon_growth_model(
        self,
        rate_of_return: float | list | dict[str, float] | None = None,
        growth_rate: float | list | dict[str, float] | None = None,
        project_periods: int = 5,
        method: Literal["dividends", "total_payout", "walter"] = "dividends",
        rounding: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        The Gordon Growth Model shows the intrinsic value of a stock from its expected future
        dividends.

        The Gordon Growth Model values a share whose dividend grows at a constant rate forever: next year's dividend
        divided by the required rate of return minus that growth rate. A value above the market price may indicate
        that the share is undervalued.

        It is named after Gordon (1959), who used it to study how dividends and earnings drive share prices. The
        value reacts strongly to both rates when they lie close together, so the model suits mature companies whose
        payouts grow steadily, and is best used together with other valuation methods.

        The formula for the Gordon Growth Model discounts next year's dividend, this year's Dividends Per Share grown
        once at the Growth Rate, at the Rate of Return (the return investors require) minus the Growth Rate (the
        rate at which the dividends grow forever):

        - Intrinsic Value = Dividends Per Share * (1 + Growth Rate) / (Rate of Return - Growth Rate)

        The assumption of constant dividend growth is often unrealistic: dividends may fluctuate or be suspended,
        and a company that pays no dividend has no value in the model, so other models suit companies whose
        dividends are irregular or absent.

        The Total Payout Model values the dividends plus the net buybacks per share, Damodaran's augmented
        dividends, as many companies return much of their cash through buybacks instead of dividends.

        The formula for the Total Payout Model first adds to the Dividends Per Share the shares bought back
        (Common Stock Purchased) less the shares issued (Common Stock Issued), per diluted weighted average share:

        - Total Payout per Share = Dividends Per Share + (abs(Common Stock Purchased) - Common Stock Issued) /
          Weighted Average Shares Diluted

        It then discounts next year's payout, this year's grown once at the Growth Rate, at the Rate of Return
        (the return investors require) minus the Growth Rate (the rate at which the payout grows forever):

        - Intrinsic Value = Total Payout per Share * (1 + Growth Rate) / (Rate of Return - Growth Rate)

        Buybacks vary more from year to year than dividends, so the value moves more with the year it starts from,
        and a year of net share issuance lowers the payout, which can turn negative.

        The Walter Model values the dividend and the retained earnings apart, with the retained earnings earning the
        company's return on equity forever (Walter, 1956). It has no growth rate: the growth comes from the earnings
        that are retained and what they earn.

        The formula for the Walter Model adds to the Dividends Per Share the retained earnings per share (the EPS
        less the Dividends Per Share) scaled by the ratio of the return on equity r to the rate of return k, and
        capitalizes the sum at k:

        - Intrinsic Value = (Dividends Per Share + (r / k) * (EPS - Dividends Per Share)) / k
        - r = Net Income / Total Equity

        Retaining earnings adds value when r exceeds k and destroys it when r is below k; when the two are equal
        the payout does not matter. With a return on equity far above the rate of return the value runs to many
        times the share price, so the model suits companies whose return on equity is close to the rate of return.

        For more information, see the following sources:

        - Gordon Growth Model, Total Payout Model: Gordon, M. J. (1959). "Dividends, Earnings, and Stock Prices."
          The Review of Economics and Statistics, 41(2), 99-105.
        - Walter Model: Walter, J. E. (1956). "Dividend Policies and Common Stock Prices." The Journal of Finance,
          11(1), 29-41.
        - Total Payout Model: Damodaran, A. (2012). "Investment Valuation." Wiley, 3rd edition, chapter 13.
        - Gordon Growth Model: Hurley, W. J. and Johnson, L. D. (1994). "A Realistic Dividend Valuation Model."
          Financial Analysts Journal, 50(4), 50-54.

        Also known as:
        - Gordon Growth Model: GGM, dividend discount model, DDM, constant growth dividend discount model
        - Total Payout Model: total payout, augmented dividend discount model, augmented dividends
        - Walter Model: Walter's model, Walter dividend model

        Args:
            rate_of_return (float, list or dict, optional): The required rate of return, one
                number, or a list or dict with a rate per ticker. Defaults to None, which uses
                each company's Cost of Equity of the period valued (the last one for the
                projections): the CAPM with the equity risk premium of its country and a beta
                of a year of daily returns, as in the weighted average cost of capital.
            growth_rate (float, list or dict, optional): The growth rate of the dividends,
                which holds forever. Defaults to None, which uses the compound annual growth of
                the company's Dividends per Share up to the period valued, kept within 0 and the
                long-run growth rate of 2.5% (2.5% where it has none).
            project_periods (int, optional): The number of years to project the intrinsic value for, beyond the
                last complete period. Defaults to 5.
            method (str, optional): What is discounted. Options are: "dividends" (Gordon Growth Model, the
                Dividends per Share), "total_payout" (Total Payout Model, the dividends plus the net buybacks per
                share), "walter" (Walter Model, the dividends and retained earnings, with no growth rate and no
                projections). Defaults to "dividends".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            transform (str | list[str] | None, optional): Time series steps applied to the result in order,
                such as "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), along the dates of each series. A window needs that many
                periods of the result, so its first periods are empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: DataFrame containing the intrinsic value for each ticker over time.

        Notes:
        - The results are highly dependent on the input. Therefore, think carefully about each input parameter to
        ensure the results are accurate (given your beliefs)
        - The rate of return and the growth rate are annual rates, so the model values an annual dividend:
        the Dividends per Share of each year, or with quarterly data the sum of the trailing four complete
        quarters. The first three quarters of quarterly data lack a full trailing year and are left out.
        - Each historical period is valued off that period's *actual* annual Dividends per Share, and only
        the years beyond the last complete period are projected forward at the given growth rate, one year
        per projection period (four quarters apart with quarterly data). With yearly data the current,
        unfinished year is projected as well, since its dividends so far cover only part of it. The first
        year of the historical window will often be understated, since it only covers the part of the year
        that falls inside the requested date range and so captures only part of the year's dividends. Use a
        `start_date` at least one full year before the first period you intend to read.
        - The total payout and Walter's model take the buybacks, earnings and equity of the fiscal period
        with the same label as the dividends' calendar period (summed over the trailing four quarters with
        quarterly data). A year of net share issuance lowers the total payout, which can turn negative.
        - Walter's model assumes the retained earnings earn the current return on equity forever. With a return
        on equity far above the rate of return, such as that of a company whose buybacks have shrunk its book
        equity, the value runs to many times the share price; the model suits companies whose return on
        equity is close to the rate of return.
        - Hurley and Johnson's (1994) geometric model, in which the dividend grows by g with probability p
        and stays flat otherwise, is the Gordon Growth Model at the growth rate p * g.
        - The Rate of Return must exceed the growth rate; periods where it doesn't are left out with a
        warning. Within 2 percentage points of it the value is calculated with a warning, as a tenth of a
        percentage point on either rate then moves it by about 5%.
        - The cash flow statement reports the Common Stock Purchased as a negative amount, hence its absolute
        value in the total payout.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["KO"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_gordon_growth_model()
        ```

        Which returns:

        |      |       KO |
        |:-----|---------:|
        | 2021 | 116.3    |
        | 2022 |  68.4591 |
        | 2023 |  59.3435 |
        | 2024 | 102.827  |
        | 2025 | 104.764  |
        | 2026 | 107.383  |
        | 2027 | 110.068  |
        | 2028 | 112.819  |
        | 2029 | 115.64   |
        | 2030 | 118.531  |
        """
        check_option("method", method, ("dividends", "total_payout", "walter"))
        dividends_per_share = self._annual_dividends_per_share()
        if method == "total_payout":
            # Common Stock Purchased is negative on the cash flow statement, Issued positive.
            dividends_per_share = dividends_per_share - self._annual_per_share(
                self._cash_flow_statement,
                ["Common Stock Purchased", "Common Stock Issued"],
                dividends_per_share.index,
            )
        if method == "walter":
            return self._walter_values(dividends_per_share, rate_of_return, rounding)

        if dividends_per_share.index.empty:
            return pd.DataFrame(columns=self._tickers, dtype=float)

        # The rate of return and growth rate are annual, so each projection step is one year: four quarters ahead with quarterly data.  # noqa: E501
        step = 4 if self._quarterly else 1
        last_known_period = dividends_per_share.index[-1]
        projected_periods = [
            last_known_period + step * distance
            for distance in range(1, project_periods + 1)
        ]

        # Every period is valued with the rate and growth known at its end; the projections
        # with those of the last period.
        rates = helpers.rates_per_period(
            rate_of_return,
            self._tickers,
            dividends_per_share.index,
            "rate of return",
            self._cost_of_equity,
        )
        growth_rates = helpers.rates_per_period(
            growth_rate,
            self._tickers,
            dividends_per_share.index,
            "growth rate",
            lambda: self._stable_growth(self._dividend_growth()),
        )
        exceeds = helpers.exceeds_growth_per_period(
            rates, growth_rates, "rate of return"
        )

        gordon_growth_model: dict[str, dict[str, float]] = {}

        for ticker in self._tickers:
            gordon_growth_model[ticker] = {}

            for period in dividends_per_share.index:
                if not exceeds.loc[ticker, period]:
                    continue
                gordon_growth_model[ticker][period] = (
                    intrinsic_model.get_gordon_growth_model(
                        dividends_per_share=dividends_per_share.loc[period, ticker],
                        rate_of_return=rates.loc[ticker, period],
                        growth_rate=growth_rates.loc[ticker, period],
                    )
                )

            rate = rates.loc[ticker, last_known_period]
            growth = growth_rates.loc[ticker, last_known_period]
            if not exceeds.loc[ticker, last_known_period]:
                continue

            for distance, period in enumerate(projected_periods, start=1):
                gordon_growth_model[ticker][period] = (
                    intrinsic_model.get_gordon_growth_model(
                        dividends_per_share=dividends_per_share.loc[
                            last_known_period, ticker
                        ]
                        * (1 + growth) ** distance,
                        rate_of_return=rate,
                        growth_rate=growth,
                    )
                )

        gordon_growth_model_df = pd.DataFrame(gordon_growth_model).dropna(how="all")

        gordon_growth_model_df = apply_rounding(
            gordon_growth_model_df, rounding if rounding is not None else self._rounding
        )

        return gordon_growth_model_df.loc[self._start_date :]

    @handle_errors
    def get_two_stage_dividend_discount_model(
        self,
        rate_of_return: float | list | dict[str, float] | None = None,
        high_growth_rate: float | list | dict[str, float] | None = None,
        stable_growth_rate: float | list | dict[str, float] | None = None,
        high_growth_periods: int = 5,
        transition_periods: int = 0,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        The Two-Stage Dividend Discount Model extends the (single-stage) Gordon Growth Model to
        companies that are not expected to grow at a constant rate forever.

        The Two-Stage Dividend Discount Model extends the (single-stage) Gordon Growth Model to companies that
        are not expected to grow at a constant rate forever. It explicitly projects and discounts dividends over
        an initial high-growth phase, and then values everything from the end of that phase onward as a
        perpetuity growing at a lower, more sustainable stable rate (a Gordon Growth terminal value).

        The formula for the Two-Stage Dividend Discount Model is as follows:

            - Dividend Projection_t = Dividends Per Share * (1 + High Growth Rate)^t
            - High Growth Phase Present Value = sum(t=1..N, Dividend Projection_t / (1 + Rate of
              Return)^t)
            - Terminal Value = Dividend Projection_N * (1 + Stable Growth Rate) /
              (Rate of Return - Stable Growth Rate)
            - Intrinsic Value = High Growth Phase Present Value +
              Terminal Value / (1 + Rate of Return)^N

        Where N is the number of high-growth periods and t runs from 1 to N.

        With transition periods it becomes the Three-Stage Dividend Discount Model: between
        the high-growth and the stable phase, the growth rate declines in equal steps from the
        high to the stable rate, and those dividends are discounted explicitly as well. In
        transition period k (of n), dividends grow at High Growth Rate - (High Growth Rate -
        Stable Growth Rate) * k / (n + 1), and the Terminal Value is taken at the end of the
        transition phase.

        The intrinsic value is the present value of the dividends of the high-growth phase plus the terminal value, so
        the terminal value carries most of the result when the stable growth is close to the rate of return: a small
        change in the gap between the two moves the value a lot. Read the result as a range over the rate of return
        and the stable growth, and compare it with the share price. The model values dividends, so a company that pays
        none gets a value that says little about its cash flows.

        Also known as: two-stage DDM, two-stage dividend discount model, three-stage DDM,
        three-stage dividend discount model.

        For more information, see the following sources:

        - Gordon, M. J. (1959). "Dividends, Earnings, and Stock Prices." The Review of Economics and
          Statistics, 41(2), 99-105.
        - Damodaran, A. (2012). "Investment Valuation." Wiley, 3rd edition, chapter 13.

        Args:
            rate_of_return (float, list or dict, optional): The required rate of return
            (discount rate) used to discount both phases. Can be one number to use for all
            tickers, or a list or dict that contains a rate of return for each ticker. Defaults
            to None, which uses the latest Cost of Equity of each company: the CAPM with the
            equity risk premium of its country, as in the weighted average cost of capital.
            Where the latest period has none, it is that of the latest period with one, and a
            warning names that period and rate.
            high_growth_rate (float, list or dict, optional): The constant growth rate applied
            to dividends during the explicit high-growth phase. Can be one number to use for all
            tickers, or a list or dict that contains a high growth rate for each ticker.
            Defaults to None, which uses the compound annual growth of the company's Dividends
            per Share up to the latest period.
            stable_growth_rate (float, list or dict, optional): The perpetual (terminal) growth
            rate applied to dividends from the end of the high-growth phase onward. Can be one
            number to use for all tickers, or a list or dict that contains a stable growth rate
            for each ticker. Defaults to None, which uses the company's dividend growth kept
            within 0 and the long-run growth rate of 2.5% (2.5% where it has none).
            high_growth_periods (int, optional): The number of years in the explicit
            high-growth phase. Defaults to 5.
            transition_periods (int, optional): The number of years in which the growth rate
            declines linearly from the high to the stable growth rate (the Three-Stage Dividend
            Discount Model). Defaults to 0, no transition phase.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: DataFrame containing the intrinsic value and its components for
            each ticker, including the present value of the transition phase when there is
            one.

        Notes:
        - N is the `high_growth_periods` argument and n the `transition_periods` argument.
        - The results are highly dependent on the input. Therefore, think carefully about
        each input parameter to ensure the results are accurate (given your beliefs).
        - The Rate of Return must be greater than the Stable Growth Rate, otherwise the
        Terminal Value formula divides by a non-positive number. Within 2 percentage points of
        it the value is calculated with a warning, as a tenth of a percentage point on either
        rate then moves it by about 5%.
        - The base dividend used for the projection is the annual Dividends Per Share of the last complete
        period for each ticker: the last complete year, or with quarterly data the sum of the last four
        complete quarters, since the rates are annual and each projection period is a year. The current,
        unfinished period is left out since its dividends so far cover only part of it. For companies that
        do not pay a dividend, this model is not meaningful (the projections and resulting intrinsic value
        will be zero).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["JNJ", "PG", "PEP"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_two_stage_dividend_discount_model().xs(
            "Intrinsic Value", level=1
        )
        ```

        Which returns:

        |     |   High-Growth Periods = 5 |
        |:----|--------------------------:|
        | JNJ |                   296.488 |
        | PEP |                   290.167 |
        | PG  |                   208.159 |
        """
        dividends_per_share = self._annual_dividends_per_share()

        dividend_growth = cache(lambda: self._latest(self._dividend_growth()))
        rate_of_return_dict = helpers.rates_per_ticker(
            rate_of_return, self._tickers, "rate of return", self._latest_cost_of_equity
        )
        high_growth_rate_dict = helpers.rates_per_ticker(
            high_growth_rate, self._tickers, "high growth rate", dividend_growth
        )
        stable_growth_rate_dict = helpers.rates_per_ticker(
            stable_growth_rate,
            self._tickers,
            "stable growth rate",
            lambda: self._stable_growth(dividend_growth()),
        )

        two_stage_ddm_dict = {}
        if missing := [
            ticker for ticker, rate in high_growth_rate_dict.items() if pd.isna(rate)
        ]:
            logger.warning(DIVIDEND_GROWTH_MISSING, ", ".join(missing))
        for ticker in self._tickers:
            rate_of_return_float = rate_of_return_dict[ticker]
            high_growth_rate_float = high_growth_rate_dict[ticker]
            stable_growth_rate_float = stable_growth_rate_dict[ticker]
            if not helpers.exceeds_growth(
                ticker,
                rate_of_return_float,
                stable_growth_rate_float,
                "rate of return",
            ):
                continue
            dividends_per_share_series = dividends_per_share[ticker].dropna()
            base_dividend = (
                dividends_per_share_series.iloc[-1]
                if not dividends_per_share_series.empty
                else 0.0
            )

            two_stage_ddm_dict[ticker] = (
                intrinsic_model.get_two_stage_dividend_discount_model(
                    dividends_per_share=base_dividend,
                    rate_of_return=rate_of_return_float,
                    high_growth_rate=high_growth_rate_float,
                    stable_growth_rate=stable_growth_rate_float,
                    high_growth_periods=high_growth_periods,
                    transition_periods=transition_periods,
                )
            )
            two_stage_ddm_dict[ticker] = two_stage_ddm_dict[ticker].pipe(
                apply_rounding, rounding if rounding is not None else self._rounding
            )

        two_stage_ddm_results = pd.concat(two_stage_ddm_dict)

        return two_stage_ddm_results.loc[:, self._start_date :]

    @handle_errors
    @transform_result
    def get_h_model(
        self,
        rate_of_return: float | list | dict[str, float] | None = None,
        high_growth_rate: float | list | dict[str, float] | None = None,
        stable_growth_rate: float | list | dict[str, float] | None = None,
        high_growth_periods: int = 10,
        rounding: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        The H-Model of Fuller and Hsia (1984) shows the value of a stock whose dividend growth
        declines linearly to a stable rate.

        The H-Model of Fuller and Hsia (1984) values a stock whose dividend growth starts at a high rate and
        declines linearly over a number of years, after which the dividends grow at the stable rate forever.
        It is a closed-form approximation of the three-stage dividend discount model: the Gordon Growth Model
        at the stable rate plus the value of the extra growth during the decline, which is about half the
        high-growth period (H) times the extra growth. It answers what a dividend payer is worth when its
        current fast dividend growth is expected to fade towards that of the economy, without the year-by-year
        projection a multi-stage model needs.

        The formula for the H-Model is as follows:

        - H = High Growth Periods / 2
        - Intrinsic Value = Dividends Per Share * (1 + Stable Growth Rate) / (Rate of Return - Stable Growth Rate)
          + Dividends Per Share * H * (High Growth Rate - Stable Growth Rate) /
          (Rate of Return - Stable Growth Rate)

        Where Dividends Per Share is the dividend per share of the year valued (the dividends of the complete
        year, or of the trailing four quarters on quarterly data), High Growth Rate the growth at the start of
        the decline (by default the compound annual growth of the dividends per share so far), Stable Growth Rate
        the growth the decline ends at and holds forever after it (by default the dividend growth kept between 0
        and a long-run growth rate of 0.025), High Growth Periods the number of years of the decline, H its half
        and Rate of Return the required return on equity (by default the CAPM cost of equity of each period). The
        rates are yearly decimals, and the value is per share in the currency of the dividends.

        The first term is the value of the dividends if they grew at the stable rate from today; the second adds
        the value of the extra growth while it fades, which grows in proportion with the length of the decline
        and the gap between the two growth rates. A value above the share price says that the market expects
        less growth or demands a higher return than the inputs assume; the gap is best read by asking which
        high growth rate or rate of return would bring the value to the price. Compare it with the Gordon Growth
        Model, which leaves out the fading growth, and the two-stage dividend discount model, which projects
        the high growth year by year.

        The model values dividends only, so it says little about a company that pays out a small part of its
        earnings or returns its cash through buybacks, and nothing about one that pays no dividend. The default
        high growth rate is the growth of the dividends in the past, which for a company that raised its dividend
        from a low base is far higher than any growth it can keep, and a cut or a special dividend in the history
        moves it a lot. Both terms divide by the spread between the rate of return and the stable growth rate, so
        a small change in either rate moves the value strongly.

        Also known as: H-Model, Fuller-Hsia model, H model dividend discount model.

        For more information, see the following sources:

        - Fuller, R.J. and Hsia, C.-C. (1984). "A Simplified Common Stock Valuation Model." Financial
          Analysts Journal, 40(5), 49-56. https://doi.org/10.2469/faj.v40.n5.49
        - Damodaran, A. (2012). "Investment Valuation." Wiley, 3rd edition, chapter 13.

        Args:
            rate_of_return (float, list or dict, optional): The required rate of return, which
                must be greater than the stable growth rate; one number, or a list or dict with a
                rate per ticker. Defaults to None, which uses each company's Cost of Equity of
                the period valued: the CAPM with the equity risk premium of its country, as in
                the weighted average cost of capital.
            high_growth_rate (float, list or dict, optional): The growth rate of the dividends
                at the start of the decline. Defaults to None, which uses the compound annual
                growth of the company's Dividends per Share up to the period valued.
            stable_growth_rate (float, list or dict, optional): The growth rate the decline ends
                at, which holds forever after it. Defaults to None, which uses the company's
                dividend growth up to the period valued, kept within 0 and the long-run growth
                rate of 2.5% (2.5% where it has none).
            high_growth_periods (int, optional): The number of years over which the growth
                rate declines from the high to the stable rate. Defaults to 10.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the Toolkit (4 unless set
                otherwise).
            transform (str | list[str] | None, optional): Time series steps applied to the result in order,
                such as "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), along the dates of each series. A window needs that many
                periods of the result, so its first periods are empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The intrinsic value per share for each period (rows) and ticker
            (columns).

        Notes:
        - The three-stage dividend discount model is the two stage dividend discount model with
          `transition_periods`.
        - Like the Gordon Growth Model, each period is valued off that period's actual annual
          Dividends per Share, which gives the intrinsic value over time.
        - The results depend heavily on the inputs, in particular the high growth rate and
        how long it lasts. A rate of return within 2 percentage points of the stable growth
        rate is valued with a warning, as a tenth of a percentage point on either rate then
        moves the value by about 5%.
        - The H-Model is close to the exact value of a linearly declining growth rate when
        the high-growth period is short or the gap between the growth rates is small, and
        overstates it as either grows.
        - The rates are annual, so the model values an annual dividend: the Dividends per
        Share of each year, or with quarterly data the sum of the trailing four complete
        quarters. The first year of the window often covers only part of the year's
        dividends, so start the window a year before the first period you intend to read.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["KO", "PEP"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_h_model()
        ```

        Which returns:

        |      |       KO |     PEP |
        |:-----|---------:|--------:|
        | 2021 | 116.299  | 386.963 |
        | 2022 |  72.1123 | 207.075 |
        | 2023 |  63.4256 | 197.859 |
        | 2024 | 111.802  | 373.575 |
        | 2025 | 114.789  | 288.183 |
        """
        dividends_per_share = self._annual_dividends_per_share()

        # Every period is valued with the rates and growth known at its end.
        periods = dividends_per_share.index
        dividend_growth = cache(self._dividend_growth)
        rates = helpers.rates_per_period(
            rate_of_return,
            self._tickers,
            periods,
            "rate of return",
            self._cost_of_equity,
        )
        high_growth_rates = helpers.rates_per_period(
            high_growth_rate,
            self._tickers,
            periods,
            "high growth rate",
            dividend_growth,
        )
        stable_growth_rates = helpers.rates_per_period(
            stable_growth_rate,
            self._tickers,
            periods,
            "stable growth rate",
            lambda: self._stable_growth(dividend_growth()),
        )
        exceeds = helpers.exceeds_growth_per_period(
            rates, stable_growth_rates, "rate of return"
        )
        if missing := list(
            high_growth_rates.index[high_growth_rates.isna().all(axis=1)]
        ):
            logger.warning(DIVIDEND_GROWTH_MISSING, ", ".join(map(str, missing)))

        dividends_per_share = dividends_per_share.reindex(columns=self._tickers)
        h_model = pd.DataFrame(
            {
                ticker: {
                    period: (
                        intrinsic_model.get_h_model(
                            dividends_per_share=dividends_per_share.loc[period, ticker],
                            rate_of_return=rates.loc[ticker, period],
                            high_growth_rate=high_growth_rates.loc[ticker, period],
                            stable_growth_rate=stable_growth_rates.loc[ticker, period],
                            high_growth_periods=high_growth_periods,
                        )
                        if exceeds.loc[ticker, period]
                        else float("nan")
                    )
                    for period in periods
                }
                for ticker in self._tickers
            },
            index=periods,
        ).dropna(how="all")
        h_model.index.name = None

        h_model = apply_rounding(
            h_model, rounding if rounding is not None else self._rounding
        )

        return h_model.loc[self._start_date :]

    @handle_errors
    @transform_result
    def get_justified_multiples(
        self,
        rate_of_return: float | list | dict[str, float] | None = None,
        growth_rate: float | None = None,
        diluted: bool = True,
        trailing: int | None = None,
        rounding: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        The justified multiples are the Price-to-Earnings, Price-to-Book and Price-to-Sales ratios
        that a company's fundamentals justify.

        A justified multiple is the Price-to-Earnings, Price-to-Book or Price-to-Sales ratio that follows from a
        company's own fundamentals: the multiple the dividend discount and residual income models imply
        for a constant payout ratio, Return on Equity and growth rate. Comparing them with the actual multiples
        shows whether the market prices a company above or below what its profitability, payout and growth
        justify at a given required rate of return. They turn the constant growth dividend discount model of
        Gordon (1959) into the multiples investors quote, so that a multiple can be judged by the fundamentals
        that drive it rather than only by those of peers (Damodaran, 2012).

        All of them share the same inputs. The Growth Rate is the sustainable growth rate, the return on equity
        times the share of the earnings that is retained, unless a growth rate is given:

        - Growth Rate = Return on Equity * (1 - Payout Ratio)

        Where Return on Equity is the Net Income over the Total Shareholder Equity at the beginning of the
        period, Payout Ratio the dividends paid of the cash flow statement over the Net Income, and the flows
        those of a year (the trailing four quarters on quarterly data). The growth rate holds forever, so by
        default it is kept between 0 and a long-run growth rate of 0.025, as no company can outgrow the economy
        forever, and the Rate of Return is the required return on equity, by default the CAPM cost of equity of
        each period.

        The Justified Trailing P/E is the price-to-earnings ratio on the earnings of the past year that the
        dividend discount model supports: the dividend of next year, the current one grown once, over the spread
        of the rate of return over the growth rate, per unit of the current earnings.

        The formula for the Justified Trailing P/E is as follows:

        - Justified Trailing PE = Payout Ratio * (1 + Growth Rate) / (Rate of Return - Growth Rate)

        Where Justified Trailing PE is the Justified Trailing P/E. It compares with the actual price-to-earnings
        ratio, the share price at the end of the period over the Net Income per weighted average share. A higher
        payout or growth and a lower rate of return raise it, but growth and payout pull against each other, as
        a company that pays out more retains less and grows slower at the same return on equity.

        The Justified Leading P/E is the same multiple on next year's earnings, so the growth of the current
        earnings into next year drops out.

        The formula for the Justified Leading P/E is as follows:

        - Justified Leading PE = Payout Ratio / (Rate of Return - Growth Rate)

        Where Justified Leading PE is the Justified Leading P/E. It is the trailing one divided by one plus the
        growth rate, and suits a comparison with a price-to-earnings ratio on forecast earnings.

        The Justified P/B is the price-to-book ratio the residual income model supports: the book value is worth
        more than its accounting value only to the extent that the return on equity exceeds the rate of return.

        The formula for the Justified P/B is as follows:

        - Justified PB = (Return on Equity - Growth Rate) / (Rate of Return - Growth Rate)

        Where Justified PB is the Justified P/B. A return on equity equal to the rate of return justifies a
        price-to-book ratio of exactly one, whatever the growth, as growth at a return equal to the cost of
        equity adds no value; a return above it justifies a premium to the book value and one below it a
        discount. It compares with the actual price-to-book ratio, the share price over the Total Shareholder
        Equity per weighted average share.

        The Justified P/S is the justified trailing price-to-earnings ratio scaled by the net profit margin, the
        price-to-sales ratio a company's profitability supports.

        The formula for the Justified P/S starts from the net profit margin over the same year:

        - Net Profit Margin = Net Income / Revenue
        - Justified PS = Net Profit Margin * Payout Ratio * (1 + Growth Rate) / (Rate of Return - Growth Rate)

        Where Justified PS is the Justified P/S and Revenue the revenue of the income statement. A margin twice as
        high justifies a price-to-sales ratio twice as high, which is why a price-to-sales ratio means little
        without the margin behind it. It compares with the actual price-to-sales ratio, the share price over the
        Revenue per weighted average share.

        The justified multiples are only as good as the assumption that the payout, the return on equity and the
        growth stay as they are forever, and they react strongly to the spread between the rate of return and
        the growth rate: halving that spread doubles every multiple. A company that returns its cash through
        buybacks rather than dividends has a low payout ratio and a low justified price-to-earnings ratio that
        understates its value. A company that pays no dividend or makes a loss has no meaningful justified
        price-to-earnings or price-to-sales ratio, and one-off items in the net income move the return on equity
        and the margin. Book values lowered by buybacks, goodwill impairments under IAS 36 or research expensed
        under IAS 38 lift the return on equity and with it the justified price-to-book ratio.

        Also known as: justified P/E, justified P/B, justified P/S, fundamental P/E, warranted
        multiples, justified price-to-sales.

        For more information, see the following sources:

        - Damodaran, A. (2012). "Investment Valuation." Wiley, 3rd edition, chapters 18 to 20.
        - Gordon, M. J. (1959). "Dividends, Earnings, and Stock Prices." The Review of Economics and
          Statistics, 41(2), 99-105. https://doi.org/10.2307/1927792
        - IFRS Foundation, IAS 36 Impairment of Assets:
          https://www.ifrs.org/issued-standards/list-of-standards/ias-36-impairment-of-assets/
        - IFRS Foundation, IAS 38 Intangible Assets:
          https://www.ifrs.org/issued-standards/list-of-standards/ias-38-intangible-assets/

        Args:
            rate_of_return (float, list or dict, optional): The required rate of return on
                equity, one number, or a list or dict with a rate per ticker. Defaults to None,
                which uses each company's Cost of Equity of each period: the CAPM with the equity
                risk premium of its country, as in the weighted average cost of capital.
            growth_rate (float | None, optional): The constant growth rate of the earnings,
                dividends and book value. Defaults to None, which uses the sustainable growth
                rate of each period kept within 0 and the long-run growth rate of 2.5%, as a
                growth rate that holds forever can't exceed the growth of the economy.
            diluted (bool, optional): Whether to use the diluted share count for the actual
                multiples. Defaults to True.
            trailing (int | None, optional): Sum the flows over this many periods and measure
                the Return on Equity on the equity that many periods back. The window counts
                calendar periods, so a period without a report makes it NaN. Defaults to
                None, which is 4 for quarterly data (a trailing twelve months) and 1
                otherwise.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the Toolkit (4 unless set
                otherwise).
            transform (str | list[str] | None, optional): Time series steps applied to the result in order,
                such as "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), along the dates of each series. A window needs that many
                periods of the result, so its first periods are empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per ticker and period the Payout Ratio, Return on Equity, Growth
            Rate, Net Profit Margin, Justified Trailing P/E, Justified Leading P/E, Justified
            P/B, Justified P/S and the actual Price-to-Earnings, Price-to-Book and
            Price-to-Sales Ratios.

        Notes:
        - The justified multiples are NaN where the growth rate is at or above the rate of
        return, since the models then have no finite value, and they mean little for a
        company that pays no dividend or makes a loss.
        - The Return on Equity is measured on the equity at the beginning of the period, as
        in the sustainable growth rate (Higgins), so the first period has none.
        - The actual multiples use the share price at the period end and the reported Net
        Income and equity per share, without the adjustment for preferred dividends that
        `toolkit.ratios.get_price_to_earnings_ratio` makes.
        - CFA Institute, "Equity Valuation: Applications and Processes" and "Market-Based
        Valuation: Price and Enterprise Value Multiples," CFA Program Curriculum Level II.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["KO", "PEP", "PG"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_justified_multiples().loc["KO"]
        ```

        Which returns:

        |                         |    2021 |    2022 |    2023 |    2024 |    2025 |
        |:------------------------|--------:|--------:|--------:|--------:|--------:|
        | Payout Ratio            |  0.7422 |  0.7982 |  0.7422 |  0.7863 |  0.6698 |
        | Return on Equity        |  0.5063 |  0.4149 |  0.4445 |  0.4098 |  0.5273 |
        | Growth Rate             |  0.025  |  0.025  |  0.025  |  0.025  |  0.025  |
        | Net Profit Margin       |  0.2528 |  0.2219 |  0.2342 |  0.2259 |  0.2734 |
        | Justified Trailing P/E  | 58.5587 | 31.046  | 23.9376 | 41.6761 | 34.3972 |
        | Justified Leading P/E   | 57.1304 | 30.2888 | 23.3537 | 40.6597 | 33.5583 |
        | Justified P/B           | 37.0476 | 14.7956 | 13.1988 | 19.8992 | 25.1673 |
        | Justified P/S           | 14.8021 |  6.8887 |  5.6053 |  9.4146 |  9.4041 |
        | Price-to-Earnings Ratio | 26.2994 | 28.9985 | 23.8657 | 25.2999 | 23.0046 |
        | Price-to-Book Ratio     | 11.1732 | 11.4791 |  9.8569 | 10.8209 |  9.3731 |
        | Price-to-Sales Ratio    |  6.6478 |  6.4344 |  5.5885 |  5.7152 |  6.2894 |
        """
        if trailing is None and self._quarterly:
            trailing = 4

        return_on_equity, payout_ratio = self._return_on_equity_and_payout(trailing)
        return_on_equity = return_on_equity.reindex(self._tickers)
        payout_ratio = payout_ratio.reindex(self._tickers)
        # Every period uses the rate of return of that period.
        rate_of_return = helpers.rates_per_period(
            rate_of_return,
            self._tickers,
            payout_ratio.columns,
            "rate of return",
            self._cost_of_equity,
        )

        if growth_rate is None:
            # A growth rate kept forever: the sustainable growth rate of the period, kept
            # within 0 and the long-run growth rate like every stable growth rate of the
            # valuations.
            growth = growth_model.get_sustainable_growth_rate(
                return_on_equity=return_on_equity,
                retention_ratio=valuation_model.get_retention_ratio(
                    dividend_payout_ratio=payout_ratio
                ),
            ).clip(lower=0, upper=LONG_RUN_GROWTH_RATE)
        else:
            growth = pd.DataFrame(
                growth_rate,
                index=return_on_equity.index,
                columns=return_on_equity.columns,
            )

        # The return on equity starts a period later than the payout ratio where the statements
        # cover different periods, so the growth is put on the periods of the payout ratio.
        growth = pd.DataFrame(growth).reindex(
            index=payout_ratio.index, columns=payout_ratio.columns
        )

        net_income = self._rows(self._income_statement, "Net Income")
        net_income = trailing_sum(net_income, trailing)
        revenue = trailing_sum(self._rows(self._income_statement, "Revenue"), trailing)
        net_profit_margin = net_income / revenue.where(revenue > 0)
        justified_trailing = intrinsic_model.get_justified_price_to_earnings(
            payout_ratio, rate_of_return, growth
        )
        shares = self._rows(
            self._income_statement,
            "Weighted Average Shares Diluted" if diluted else "Weighted Average Shares",
        )
        equity = self._rows(self._balance_sheet_statement, "Total Shareholder Equity")
        prices = self._period_prices().reindex(self._tickers)

        results = {
            "Payout Ratio": payout_ratio,
            "Return on Equity": return_on_equity,
            "Growth Rate": growth,
            "Net Profit Margin": net_profit_margin,
            "Justified Trailing P/E": justified_trailing,
            "Justified Leading P/E": intrinsic_model.get_justified_price_to_earnings(
                payout_ratio, rate_of_return, growth, leading=True
            ),
            "Justified P/B": intrinsic_model.get_justified_price_to_book(
                return_on_equity, rate_of_return, growth
            ),
            "Justified P/S": net_profit_margin * justified_trailing,
            "Price-to-Earnings Ratio": prices / (net_income / shares),
            "Price-to-Book Ratio": prices / (equity / shares),
            "Price-to-Sales Ratio": prices / (revenue / shares),
        }

        return self._finish_score(results, rounding, first_columns=trailing or 1)

    @handle_errors
    def get_residual_income(
        self,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        trailing: int | None = None,
        market_risk_premium: float | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Residual Income is a measure of the profit a company generates in excess of the return
        required by its equity holders.

        Residual income is the profit a company generates in excess of the return required by its equity
        holders: the net income minus a charge for the equity capital the shareholders have tied up in the
        company. It answers whether the company earned enough on the shareholders' money to justify keeping it
        invested, which net income alone does not, as net income charges the cost of debt but not the cost of
        equity. It is the equity-side counterpart to the economic value added, which charges the cost of all
        capital against the operating profit, and it underpins the residual income model of Ohlson (1995): with
        clean surplus accounting the value of the equity equals its book value plus the present value of all
        future residual income. That model also applies when the free cash flows are negative or unpredictable
        while the accounting earnings are more stable.

        The formula for the residual income is as follows:

        - Residual Income_t = Net Income_t - (Cost of Equity * Book Value of Equity(t-1))

        Where Net Income is the bottom line of the income statement over the period, Book Value of Equity(t-1) the
        Total Shareholder Equity minus the Preferred Stock at the beginning of the period (the end of the
        previous one) and Cost of Equity the required return of the CAPM over the same period: the risk free rate
        plus the beta times the market risk premium. On quarterly data both the net income and the cost of
        equity cover a quarter, or the trailing periods when a trailing window is given, so the residual income
        is in the reporting currency per period of the flows.

        A positive residual income means the company earned more than its shareholders required on the capital
        they had invested, and a negative one that it fell short of it, even while it reported a profit. Dividing
        it by the beginning book value gives the spread of the return on equity over the cost of equity, which
        compares companies of different sizes; its level and its trend over the years show whether the company
        keeps earning that spread or competition wears it down. Compare it with the economic value added, which
        measures the same excess return on all the capital, and with the market value added, the market's
        verdict on the excess returns it expects.

        The residual income rests on the book value, so whatever distorts the equity distorts the charge. Share
        buybacks shrink the book value and with it the charge, which lifts the residual income without any
        change in the business. Research, brands and other intangibles that IAS 38 requires to be expensed keep
        the equity of many technology and consumer companies low, so their residual income is high on a capital
        base that understates what was invested, and a company with negative equity gets a capital charge with
        the wrong sign. Items that bypass the income statement and go straight to equity as other comprehensive
        income under IAS 1, such as currency translation differences and pension remeasurements, break the clean
        surplus relation the model rests on. The cost of equity is an estimate of a beta and a risk premium, so
        the residual income is only as reliable as those estimates.

        Also known as: RI, economic profit (equity variant), abnormal earnings.

        Args:
            rounding (int, optional): The number of decimals to round the results to. Defaults to None.
            growth (bool, optional): Whether to calculate the growth of the values. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            trailing (int | None, optional): The trailing period to use for the calculation. The window counts
                calendar periods, so a period without a report makes it NaN. Defaults to None.
            market_risk_premium (float | None, optional): The annual equity risk premium the Cost of Equity
                uses. Defaults to None, which takes the equity risk premium of each company's country
                (Damodaran's Total Equity Risk Premium, see the market risk premium) and, where that is
                not available, the benchmark's average return above the risk-free rate over the company's periods.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: DataFrame containing the Residual Income and its components.

        Notes:
        - The Cost of Equity follows from the Capital Asset Pricing Model (CAPM), as in
          the weighted average cost of capital: the risk-free rate of the period plus Beta
          times the market risk premium, by default the equity risk premium of the company's
          country (see `market_risk_premium`). It covers the span of the Net Income: a quarter
          with quarterly data, and the per-period rate times `trailing` when the Net Income is a
          trailing sum (an annual rate for the trailing twelve months of quarterly data), with
          the Beta estimated from the daily returns of the same trailing periods.
        - The Book Value of Equity is the Total Shareholder Equity minus Preferred Stock at the
        beginning of the period (the previous period's closing balance, or that of `trailing` periods
        back with `trailing` set), the capital the shareholders had invested while the Net Income was
        earned. Preferred equity is excluded since Residual Income (like Net Income) belongs to common
        equity holders only.

        References:
        - Ohlson, James A. "Earnings, Book Values, and Dividends in Equity Valuation."
        Contemporary Accounting Research, Vol. 11, No. 2, 1995, pp. 661-687.
        https://doi.org/10.1111/j.1911-3846.1995.tb00461.x
        - IFRS Foundation, IAS 1 Presentation of Financial Statements:
        https://www.ifrs.org/issued-standards/list-of-standards/ias-1-presentation-of-financial-statements/
        - IFRS Foundation, IAS 38 Intangible Assets:
        https://www.ifrs.org/issued-standards/list-of-standards/ias-38-intangible-assets/

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["V", "MA", "AXP"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2022-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_residual_income().xs("Residual Income", level=1)
        ```

        Which returns:

        |     |        2022 |        2023 |        2024 |        2025 |
        |:----|------------:|------------:|------------:|------------:|
        | AXP | 5.62881e+09 | 5.94452e+09 | 7.56109e+09 | 7.62666e+09 |
        | MA  | 9.35653e+09 | 1.06972e+10 | 1.23826e+10 | 1.44721e+10 |
        | V   | 1.24393e+10 | 1.48221e+10 | 1.71906e+10 | 1.69441e+10 |
        """
        residual_income = {}

        net_income = trailing_sum(
            self._income_statement.loc[:, "Net Income", :], trailing
        )
        # The capital charge applies to the book value the shareholders had invested at the start of the period (Ohlson, 1995): the closing balance of the previous period, or of `trailing` periods back for a trailing sum of Net Income.  # noqa: E501
        beginning_book_value_of_equity = shift_periods(
            self._balance_sheet_statement.loc[:, "Total Shareholder Equity", :]
            - self._balance_sheet_statement.loc[:, "Preferred Stock", :],
            trailing or 1,
        )

        years = self._balance_sheet_statement.columns
        begin, end = str(years[0]), str(years[-1])

        risk_free_rate = self._risk_free_rate_data[
            "quarterly" if self._quarterly else "yearly"
        ].loc[begin:end, "Adj Close"]

        beta = self._beta_per_period(begin, end, trailing)

        benchmark_returns = self._historical_data[
            "quarterly" if self._quarterly else "yearly"
        ].loc[begin:end, "Return"][self._benchmark_name]
        # The Cost of Equity covers the span of the trailing Net Income it is charged against.
        risk_free_rate, benchmark_returns = self._capital_asset_pricing_inputs(
            risk_free_rate, benchmark_returns, market_risk_premium, trailing
        )

        cost_of_equity = wacc_model.get_cost_of_equity(
            risk_free_rate=risk_free_rate,
            beta=beta,
            benchmark_returns=benchmark_returns,
        ).T

        residual_income["Net Income"] = net_income
        residual_income["Cost of Equity"] = cost_of_equity
        residual_income["Book Value of Equity"] = beginning_book_value_of_equity

        residual_income["Residual Income"] = intrinsic_model.get_residual_income(
            net_income=residual_income["Net Income"],
            cost_of_equity=residual_income["Cost of Equity"],
            book_value_of_equity=residual_income["Book Value of Equity"],
        )

        return self._finalize_components(
            residual_income,
            rounding,
            growth,
            lag,
            standardize,
            transform=transform,
        )

    @handle_errors
    def get_present_value_of_growth_opportunities(
        self,
        calculate_daily: bool = False,
        diluted: bool = True,
        include_dividends: bool = False,
        trailing: int | None = None,
        market_risk_premium: float | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        The Present Value of Growth Opportunities (PVGO) is a financial metric that represents
        the present value of a company's future growth opportunities.

        The Present Value of Growth Opportunities (PVGO) is the part of a share price that pays for a company's
        future growth. It is the difference between the share price and the value of the company's current
        earnings as a perpetuity without growth, the Earnings per Share divided by the Cost of Equity. It
        answers how much of what an investor pays rests on growth that has yet to happen, and how much on the
        earnings the company already makes. Miller and Modigliani (1961) split the value of a share this way, and
        showed that growth adds value only when the new investments earn more than the cost of capital: a
        company that reinvests at exactly its cost of capital grows its earnings without adding to its value.

        The formula for the Present Value of Growth Opportunities is as follows:

        - PVGO = Close Price - Earnings per Share / Cost of Equity

        Where Close Price is the share price at the end of the fiscal period (or of every day, applying each
        period's earnings from its end on), Earnings per Share the Net Income (optionally less the preferred
        dividends) over the weighted average diluted shares of the same period, and Cost of Equity the CAPM
        required return over the span of those earnings, a decimal. On quarterly data both cover a quarter, or a
        year with four trailing quarters, and the PVGO is in the currency of the share price.

        A high PVGO, especially as a share of the price, means the market pays mostly for growth to come, which
        is the case for young and fast-growing companies; a PVGO near zero means the price is about what the
        current earnings are worth if they never grow, as for a mature company. A negative PVGO means the market
        values the company below its no-growth value, because it expects the earnings to fall or doubts they
        will last, or because the cost of equity is set too high. Compare it with the company's own history and
        with peers, and read it next to the earnings yield, as the share of the price that pays for growth is one
        minus the earnings yield over the cost of equity, and next to the earnings power value, which asks the same
        question with normalized operating earnings.

        The result depends on the earnings of a single period. A cyclical peak, a one-off gain or a write-down
        changes the no-growth value and so moves the PVGO the other way without any change in the growth outlook,
        and a loss makes the no-growth value negative and the PVGO larger than the price, which then means
        nothing. Diluted earnings per share under IAS 33 count the shares from options and convertibles, which
        lowers the no-growth value compared with basic earnings. The no-growth value is the earnings divided by
        the cost of equity, so a cost of equity of 0.08 instead of 0.10 raises it by a quarter and lowers the PVGO
        by as much; the estimate of the beta and the risk premium matters as much as the earnings.

        Also known as: PVGO, growth value.

        For more information, see the following sources:

        - Brealey, R.A., Myers, S.C. and Allen, F. (2020). "Principles of Corporate Finance." McGraw-Hill,
          13th edition, chapter 4 (The Value of Common Stocks).
        - Miller, M.H. and Modigliani, F. (1961). "Dividend Policy, Growth, and the Valuation of Shares." The
          Journal of Business, 34(4), 411-433. https://doi.org/10.1086/294442
        - IFRS Foundation, IAS 33 Earnings per Share:
          https://www.ifrs.org/issued-standards/list-of-standards/ias-33-earnings-per-share/

        Args:
            calculate_daily (bool, optional): Whether to calculate the PVGO using daily historical data.
            Defaults to False.
            diluted (bool, optional): Whether to use diluted shares in the calculation. Defaults to True.
            include_dividends (bool, optional): Whether to deduct Preferred Dividends Paid from Net
            Income when calculating the Earnings per Share, so that the earnings figure reflects what is
            attributable to common shareholders only. Defaults to False.
            trailing (int | None, optional): The trailing period to use for the calculation. The window counts
                calendar periods, so a period without a report makes it NaN. Defaults to None.
            market_risk_premium (float | None, optional): The annual equity risk premium the Cost of Equity
                uses. Defaults to None, which takes the equity risk premium of each company's country
                (Damodaran's Total Equity Risk Premium, see the market risk premium) and, where that is
                not available, the benchmark's average return above the risk-free rate over the company's periods.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the values. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: DataFrame containing the PVGO values.

        Notes:
        - The no-growth value (Earnings per Share / r) is discounted at the Cost of Equity, since both
        the share price and the Earnings per Share are equity-only, per-share quantities (Brealey, Myers
        and Allen, "Principles of Corporate Finance"; Bodie, Kane and Marcus, "Investments"). The Cost of
        Equity is the CAPM Cost of Equity of the weighted average cost of capital.
        - The Cost of Equity uses the same `trailing` as the Earnings per Share, so both cover
          the same span (with quarterly data, a quarter without `trailing` and a year with four
          trailing quarters).
        - When the Earnings per Share is negative, the no-growth value is negative and the PVGO
        exceeds the share price, which has no meaningful interpretation.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["NVDA", "TXN", "ADI"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2022-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_present_value_of_growth_opportunities()
        ```

        Which returns:

        | Date   |      ADI |     NVDA |      TXN |
        |:-------|---------:|---------:|---------:|
        | 2022   |  84.5011 |  18.9955 |  44.4789 |
        | 2023   |  91.829  |  51.8345 |  96.3404 |
        | 2024   | 196.881  | 124.329  | 136.656  |
        | 2025   | 193.895  |          | 119.909  |
        """
        # Full precision, so that the rounding of the display does not move the no-growth value.
        cost_of_equity = self._weighted_average_cost_of_capital(
            trailing=trailing, market_risk_premium=market_risk_premium
        ).xs("Cost of Equity", level=1)

        average_shares = self._income_statement.loc[
            :,
            "Weighted Average Shares Diluted" if diluted else "Weighted Average Shares",
            :,
        ]

        # Preferred Dividends Paid is reported on the cash flow statement using the cash-flow-impact convention (an outflow is negative), while the Earnings per Share formula subtracts a positive-magnitude figure — without the absolute value the preferred dividends would be added back to Net Income instead of deducted from it  # noqa: E501
        net_income = trailing_sum(
            self._income_statement.loc[:, "Net Income", :], trailing
        )

        if include_dividends:
            dividends = self._cash_flow_statement.loc[
                :, "Preferred Dividends Paid", :
            ].abs()
            preferred_dividends = trailing_sum(dividends, trailing)
        else:
            preferred_dividends = 0
        # Without shares (0 reported) there are no earnings per share, rather than infinite
        # ones that would make the growth opportunities infinite.
        avg_shares = trailing_mean(average_shares, trailing)
        avg_shares = avg_shares.where(avg_shares > 0)

        earnings_per_share = valuation_model.get_earnings_per_share(
            net_income=net_income,
            preferred_dividends=preferred_dividends,
            average_outstanding_shares=avg_shares,
        )

        # The period values compare the earnings with the close at the end of the fiscal
        # period, and the daily values apply each period's earnings from that day on.
        pvgo = growth_model.get_present_value_of_growth_opportunities(
            cost_of_equity=cost_of_equity,
            earnings_per_share=earnings_per_share,
            close_prices=(
                self._historical_data["daily"]["Close"][self._tickers]
                if calculate_daily
                else self._period_prices().T.rename_axis("Date")
            ),
            calculate_daily=calculate_daily,
            period_end_dates=self._market_dates(),
        )

        # The steps run before the growth, as in every other method.
        if transform:
            pvgo = transform_time_series(pvgo, transform).round(
                rounding if rounding is not None else self._rounding
            )

        if growth:
            pvgo = calculate_growth(
                dataset=pvgo,
                lag=lag,
                rounding=rounding if rounding is not None else self._rounding,
                axis="index",
            )
            if standardize:
                pvgo = calculate_standardization(
                    dataset=pvgo.loc[self._start_date :],
                    rounding=rounding if rounding is not None else self._rounding,
                    axis="rows",
                )
            return pvgo.loc[self._start_date :]

        pvgo = apply_rounding(
            pvgo, rounding if rounding is not None else self._rounding
        )

        if standardize:
            pvgo = calculate_standardization(
                dataset=pvgo.loc[self._start_date :],
                rounding=rounding if rounding is not None else self._rounding,
                axis="rows",
            )

        # When there is no data found for any ticker, drop the row
        pvgo = pvgo.dropna(how="all", axis=0)

        return pvgo.loc[self._start_date :]

    @handle_errors
    def get_graham_number(
        self,
        diluted: bool = True,
        trailing: int | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the Graham Number, a conservative estimate of a stock's fair value
        based on its earnings and book value, as devised by Benjamin Graham.

        The Graham Number, devised by Benjamin Graham, is a conservative estimate of a stock's fair value based
        on its earnings and book value. It is intended as an upper bound on the price a defensive investor
        should pay for a stock, and is most meaningful for stable, profitable companies with positive book
        value; for companies with negative earnings or negative book value the result is not meaningful.

        The formula for the Graham Number is as follows:

            - Graham Number = sqrt(22.5 * Earnings per Share * Book Value per Share)

        The constant 22.5 is Graham's limit of a price-to-earnings ratio of 15 times a
        price-to-book ratio of 1.5, so the Graham Number is the price at which the product of
        the two ratios reaches that limit. For companies whose value lies mostly in
        intangibles, or that buy back many shares, book value is small and the Graham Number
        sits far below the market price.

        Also known as: Graham fair value.

        For more information, see the following book:

        - Graham, B. (1973). "The Intelligent Investor." Harper & Row, 4th revised edition,
          chapter 14 (Stock Selection for the Defensive Investor).

        Args:
            diluted (bool, optional): Whether to use diluted shares in the calculation. Defaults to True.
            trailing (int | None, optional): The trailing period to use for the calculation. The window counts
                calendar periods, so a period without a report makes it NaN. Defaults to None, which uses 4
                (the trailing twelve months of earnings) with quarterly data and a single period with yearly
                data.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the values. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: DataFrame containing the Graham Number values.

        Notes:
        - With negative earnings or a negative book value the square root of a negative number is
          undefined and shows up as NaN.
        - Graham's limits of 15 times earnings and 1.5 times book value refer to annual earnings, so
        with quarterly data the Earnings per Share are the sum of the last four quarters by default.
        - Earnings and Book Value per Share use the Weighted Average Shares Diluted (or the
          Weighted Average Shares without dilution).
        - Only the Earnings per Share are trailing: the earnings are a flow over the trailing periods,
        divided by the average shares over those periods. The Book Value per Share is a stock, the Total
        Shareholder Equity minus the Preferred Stock at the end of the period divided by the shares of
        that period.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["BAC", "C", "WFC"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_graham_number()
        ```

        Which returns:

        |     |     2021 |     2022 |    2023 |     2024 |     2025 |
        |:----|---------:|---------:|--------:|---------:|---------:|
        | BAC |  47.9904 |  46.3468 | 47.4941 |  50.4045 |  56.4118 |
        | C   | 142.751  | 120.826  | 93.472  | 117.004  | 127.785  |
        | WFC |  68.3912 |  55.5576 | 69.7188 |  74.7554 |  85.6834 |
        """
        # Graham's multiples apply to annual earnings, so a quarterly Earnings per Share is the trailing twelve months.  # noqa: E501
        if trailing is None and self._quarterly:
            trailing = 4

        average_shares = self._income_statement.loc[
            :,
            "Weighted Average Shares Diluted" if diluted else "Weighted Average Shares",
            :,
        ]
        earnings_per_share = self._trailing_earnings_per_share(diluted, trailing)

        # Book value is a stock at the balance sheet date, so equity and preferred stock stay point in time and are divided by the latest shares; only the earnings, a flow, cover the trailing year.  # noqa: E501
        book_value_per_share = valuation_model.get_book_value_per_share(
            total_shareholder_equity=self._balance_sheet_statement.loc[
                :, "Total Shareholder Equity", :
            ],
            preferred_equity=self._balance_sheet_statement.loc[:, "Preferred Stock", :],
            common_shares_outstanding=average_shares,
        )

        graham_number = intrinsic_model.get_graham_number(
            earnings_per_share=earnings_per_share,
            book_value_per_share=book_value_per_share,
        )

        return finalize_dataset(
            dataset=graham_number,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="columns",
            transform=transform,
        )

    @handle_errors
    def get_graham_intrinsic_value(
        self,
        growth_rate: float | list | dict[str, float] | None = None,
        bond_yield: float | list | dict[str, float] | None = None,
        diluted: bool = True,
        trailing: int | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the intrinsic value of a share with Benjamin Graham's growth formula.

        Benjamin Graham's growth formula values a growth stock from its earnings, their expected growth and the
        yield of high grade corporate bonds. Graham gave the formula in The Intelligent Investor (fourth revised
        edition, 1973, chapter 11) as Earnings per Share x (8.5 + 2g), with 8.5 the price-to-earnings ratio of a
        company without growth and g the growth rate of its earnings expected over the next 7 to 10 years, in
        percent. In 1974 he scaled it by $$4.4 / Y$$, with 4.4 the average yield of AAA corporate bonds in 1962 and
        Y their current yield, so that the value falls when interest rates rise.

        The formula for Graham's intrinsic value is as follows:

            - Intrinsic Value = Earnings per Share * (8.5 + 2 * g * 100) * 4.4 / (Y * 100)

        Where g and Y are decimals (0.05 for 5%) multiplied by 100 to the percentages Graham wrote them in, so
        that his constants apply and the value is Graham's.

        Graham meant the formula as a way to compare growth stocks and warned that growth
        projections are unreliable: a higher g raises the value without limit, so the value
        of a fast grower rests mostly on the growth assumed. A company with a loss has no
        value by the formula.

        Also known as: Graham formula, Graham growth formula, Benjamin Graham intrinsic value,
        revised Graham formula.

        For more information, see the following sources:

        - Graham, B. (1973). "The Intelligent Investor." Harper & Row, 4th revised edition,
          chapter 11 (Security Analysis for the Lay Investor: General Approach).
        - Graham, B. (1974). "The Decade 1965-1974: Its Significance for Financial Analysts." In
          "The Renaissance of Value." Financial Analysts Research Foundation (the $$4.4 / Y$$ adjustment).

        Args:
            growth_rate (float, list or dict, optional): The expected annual growth rate of the
                earnings per share over the next 7 to 10 years, as a decimal: one number, or a
                list or dict with a rate per ticker. Defaults to None, which uses the compound
                annual growth of the company's Earnings per Share over the 10 years up to each
                period (or all the years before it when there are fewer, at least three, NaN
                with less history), kept within 0 and 0.20, the range of Graham's own table of
                growth rates, and NaN where the earnings at either end are not positive.
            bond_yield (float, list or dict, optional): The yield of AAA corporate bonds, as a
                decimal: one number, or a list or dict with a yield per ticker. Defaults to None,
                which uses Moody's seasoned Aaa corporate bond yield (FRED series DAAA) on the
                last day up to the end of each fiscal period, which needs a FRED API key.
            diluted (bool, optional): Whether to use diluted shares in the calculation. Defaults to True.
            trailing (int | None, optional): The trailing period to use for the calculation. The window counts
                calendar periods, so a period without a report makes it NaN. Defaults to None, which uses 4
                (the trailing twelve months of earnings) with quarterly data and a single period with yearly
                data.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the values. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: DataFrame containing the intrinsic value per share.

        Notes:
        - The growth rate and the bond yield are decimals like every rate in the Finance Toolkit.
        - The bond yield is Moody's seasoned Aaa corporate bond yield, the yield to maturity of bonds
          with 20 years or more to maturity that Moody's publishes on their semi-annual coupon basis,
          used as published, as Graham's 4.4 was.
        - A company with a loss is NaN.
        - Graham's formula takes the earnings of the last twelve months, so with quarterly data
          the Earnings per Share are the sum of the last four quarters by default; it is the Net
          Income divided by the Weighted Average Shares Diluted (or the Weighted Average Shares
          without dilution), as in the Graham number.
        - The default growth rate looks back, while Graham's g is the growth expected ahead: pass a
        `growth_rate` (e.g. from analyst estimates, see `toolkit.get_analyst_estimates`) to value on a
        forecast. Each period only uses the earnings up to it, and the bond yield of the end of that
        period, so no period is valued with figures that were only known later. The growth reaches back
        as far as the statements the Toolkit holds (a year before the start date) and needs three
        years of them, so the first periods are NaN and an earlier `start_date` gives a longer growth
        window.
        - Compare the value with the share price (`toolkit.get_historical_data`) for Graham's margin of
        safety.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["KO", "PEP", "JNJ"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            fred_api_key="FRED_API_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_graham_intrinsic_value()
        ```

        Which returns:

        |     |   2021 |   2022 |    2023 |     2024 |     2025 |
        |:----|-------:|-------:|--------:|---------:|---------:|
        | JNJ |        |        | 630.081 |  51.9832 | 349.49   |
        | KO  |        |        |  72.556 |  50.1366 |  76.9353 |
        | PEP |        |        | 160.224 | 138.396  |  74.4379 |
        """
        # Graham's formula values the earnings of the last twelve months, so a quarterly Earnings per Share is the trailing twelve months.  # noqa: E501
        if trailing is None and self._quarterly:
            trailing = 4

        earnings_per_share = self._trailing_earnings_per_share(diluted, trailing)

        growth_rates = helpers.rates_per_period(
            growth_rate,
            self._tickers,
            earnings_per_share.columns,
            "growth rate",
            lambda: self._earnings_per_share_growth(earnings_per_share),
        )
        bond_yields = helpers.rates_per_period(
            bond_yield,
            self._tickers,
            earnings_per_share.columns,
            "bond yield",
            self._aaa_corporate_bond_yields,
        )

        graham_intrinsic_value = intrinsic_model.get_graham_intrinsic_value(
            earnings_per_share=earnings_per_share.reindex(self._tickers),
            growth_rate=growth_rates,
            bond_yield=bond_yields,
        )

        return finalize_dataset(
            dataset=graham_intrinsic_value,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="columns",
            transform=transform,
        )

    def _trailing_earnings_per_share(
        self, diluted: bool, trailing: int | None
    ) -> pd.DataFrame:
        """
        The Earnings per Share of Graham's formulas per ticker (rows) and period (columns): the
        Net Income summed over `trailing` periods divided by the average (diluted) shares over
        those periods.
        """
        average_shares = self._income_statement.loc[
            :,
            "Weighted Average Shares Diluted" if diluted else "Weighted Average Shares",
            :,
        ]

        return valuation_model.get_earnings_per_share(
            net_income=trailing_sum(
                self._income_statement.loc[:, "Net Income", :], trailing
            ),
            preferred_dividends=0,
            average_outstanding_shares=trailing_mean(average_shares, trailing),
        )

    def _earnings_per_share_growth(
        self, earnings_per_share: pd.DataFrame
    ) -> pd.DataFrame:
        """
        The growth rate of Graham's intrinsic value when none is given: the compound annual
        growth of the Earnings per Share over the 10 years up to each period (columns), or
        from the first period with earnings when that is later, from at least three years
        back, as a shorter span says little about the 7 to 10 years Graham's g looks ahead
        (NaN with less history). Each period only uses the earnings up to it. A compound rate needs positive earnings
        at both ends, so it is NaN otherwise, and it is kept within 0 and 0.20, the growth
        rates Graham tabulated in The Intelligent Investor (chapter 11).
        """
        periods_per_year = 4 if self._quarterly else 1
        window = 10 * periods_per_year
        growth = pd.DataFrame(
            float("nan"),
            index=earnings_per_share.index,
            columns=earnings_per_share.columns,
        )

        for ticker in earnings_per_share.index:
            history = earnings_per_share.loc[ticker]
            first = history.first_valid_index()
            if first is None:
                continue
            first_position = history.index.get_loc(first)

            for position in range(first_position + 3 * periods_per_year, len(history)):
                base_position = max(first_position, position - window)
                base, latest = history.iloc[base_position], history.iloc[position]
                if base > 0 and latest > 0:
                    years = (position - base_position) / periods_per_year
                    growth.iloc[growth.index.get_loc(ticker), position] = (
                        latest / base
                    ) ** (1 / years) - 1

        return growth.clip(lower=0, upper=GRAHAM_MAXIMUM_GROWTH_RATE)

    def _aaa_corporate_bond_yields(self) -> pd.DataFrame:
        """
        Moody's seasoned Aaa corporate bond yield per ticker (rows) and period (columns), on
        the last day with a yield up to each ticker's fiscal period end (see _market_dates),
        so that no period is valued with a yield that was only known later.
        """
        if self._corporate_bond_yield_function is None:
            raise InvalidArgumentError(
                "No source for the AAA corporate bond yield was given, so pass a bond_yield."
            )

        market_dates = self._market_dates()
        # The yield up to 10 days before a date counts (a holiday or weekend before it).
        start = (market_dates.min().min() - pd.Timedelta(days=15)).strftime("%Y-%m-%d")
        end = market_dates.max().max().strftime("%Y-%m-%d")

        return self._values_at_market_dates(
            self._corporate_bond_yield_function(start, end)
        )

    def _latest_value(self, statement: pd.DataFrame, ticker: str, row: str) -> float:
        """The latest reported value of a statement row for a ticker, or NaN."""
        values = self._rows(statement, row).loc[ticker].dropna()
        return float(values.iloc[-1]) if not values.empty else float("nan")

    def _latest_price(self, ticker: str) -> float:
        """The latest daily share price of a ticker, as traded."""
        prices = self._historical_data["daily"]["Close"][ticker].dropna()
        return float(prices.iloc[-1]) if not prices.empty else float("nan")

    def _latest(self, frame: pd.DataFrame) -> pd.Series:
        """The latest value of each ticker (rows) of a ticker by period frame."""
        return frame.T.ffill().iloc[-1] if not frame.empty else pd.Series(dtype=float)

    def _beta_per_period(
        self, begin: str, end: str, trailing: int | None
    ) -> pd.DataFrame:
        """
        The Beta of each period (rows) and ticker (columns) from the daily returns within it,
        for the Cost of Equity. With `trailing` set, a period's Beta covers the daily returns
        of the trailing periods, the span of the rest of the Cost of Equity: a quarter's 63
        days give an unstable Beta, a year a usable one. Where the first period (or its trailing
        periods) begins before the start date, its Beta takes the daily returns of a year before
        the start date where available, so it covers the full period as its market value does.
        """
        period = "quarterly" if self._quarterly else "yearly"
        within = self._within_historical_data[period]
        first_period = pd.period_range(
            end=begin, periods=trailing or 1, freq="Q" if self._quarterly else "Y"
        )[0]
        if self._start_date and first_period.start_time < pd.Timestamp(
            self._start_date
        ):
            lookback = self._historical_data.get("lookback")
            if lookback is not None and not lookback.empty:
                within = helpers.determine_within_historical_data(period, lookback)
        returns_within = within["Return"][
            list(dict.fromkeys([*self._tickers, self._benchmark_name]))
        ]
        if trailing:
            returns_within = helpers.trailing_within_periods(returns_within, trailing)
        returns_within = returns_within.loc[begin:end]

        return get_beta(
            returns_within[self._tickers], returns_within[self._benchmark_name]
        )

    def _latest_rate(self, rates: pd.DataFrame, name: str) -> pd.Series:
        """
        The latest rate per ticker of a ticker (rows) by period (columns) frame, the default
        discount rate of the valuations of today. A period can have no rate, such as a WACC
        of a period with debt and no interest expense, which has no cost of debt. Where that
        is the latest period with a balance sheet, the rate is that of the latest period with
        one, and a warning names that period and rate, as it is of an earlier year.
        """
        latest = self._latest(rates)
        last_reported = self._rows(self._balance_sheet_statement, "Total Assets").apply(
            lambda values: values.last_valid_index(), axis=1
        )

        earlier = []
        for ticker in rates.index:
            values = rates.loc[ticker].dropna()
            reported = last_reported.get(ticker)
            # Compared as text, as the rates and the statements can label the same
            # period as a Period or a string ("2024", "2024Q4"), which sort alike.
            if (
                not values.empty
                and reported is not None
                and str(values.index[-1]) < str(reported)
            ):
                earlier.append(
                    f"{ticker} has none for {reported}, so its default is that of "
                    f"{values.index[-1]} ({values.iloc[-1]:.4f})"
                )
        if earlier:
            logger.warning(
                "The %s of the latest period is not available for every ticker: %s. Pass "
                "the rate to value with another.",
                name,
                "; ".join(earlier),
                extra=QUALIFIES_ANSWER,
            )

        return latest

    def _latest_weighted_average_cost_of_capital(self) -> pd.Series:
        """The latest WACC per ticker, for the valuations of today."""
        return self._latest_rate(
            self._weighted_average_cost_of_capital_rates(),
            "weighted average cost of capital",
        )

    def _latest_cost_of_equity(self) -> pd.Series:
        """The latest Cost of Equity per ticker, for the valuations of today."""
        return self._latest_rate(self._cost_of_equity(), "cost of equity")

    def _weighted_average_cost_of_capital_rates(self) -> pd.DataFrame:
        """
        The WACC per ticker (rows) and period (columns), the discount rate of the valuations
        when none is given. The WACC is a yearly rate, so on quarterly data it covers four
        quarters (interest expense and a beta of a year of daily returns), whatever the
        trailing of the valued cash flows.
        """
        return (
            self._weighted_average_cost_of_capital(
                trailing=4 if self._quarterly else None
            )
            .loc[:, "Weighted Average Cost of Capital", :]
            .reindex(self._tickers)
        )

    def _cost_of_equity(self) -> pd.DataFrame:
        """
        The Cost of Equity per ticker (rows) and period (columns), the required return of the
        dividend discount models and justified multiples when none is given: the CAPM with
        each company's country equity risk premium and a beta of a year of daily returns, as
        in the weighted average cost of capital.
        """
        return (
            self._weighted_average_cost_of_capital(
                trailing=4 if self._quarterly else None
            )
            .xs("Cost of Equity", level=1)
            .reindex(self._tickers)
        )

    def _dividend_growth(self) -> pd.DataFrame:
        """
        The compound annual growth of each company's Dividends per Share from its first year
        with a dividend up to each period (columns), the high growth rate of the dividend
        discount models when none is given. Each period only uses the dividends up to it. NaN
        until a company has paid dividends for more than a year.
        """
        dividends = self._annual_dividends_per_share().where(lambda frame: frame > 0)
        periods_per_year = 4 if self._quarterly else 1
        growth = {}
        for ticker in self._tickers:
            history = (
                dividends[ticker].dropna()
                if ticker in dividends
                else pd.Series(dtype=float)
            )
            if history.empty:
                continue
            years = pd.Series(
                [
                    (period.ordinal - history.index[0].ordinal) / periods_per_year
                    for period in history.index
                ],
                index=history.index,
            )
            growth[ticker] = ((history / history.iloc[0]) ** (1 / years) - 1).where(
                years >= 1
            )
        return pd.DataFrame(growth, index=dividends.index).T.reindex(self._tickers)

    def _operating_growth(self) -> pd.DataFrame:
        """
        The growth of each company's operating income that its reinvestment supports, the
        growth rate of the discounted cash flow valuations when none is given (Damodaran,
        Investment Valuation, chapter 11): Reinvestment Rate x Return on Invested Capital,
        which equals the reinvestment per year as a share of the invested capital. The
        Reinvestment is the capital expenditure above the depreciation and amortization, plus the
        increase in working capital, and the Invested Capital the Total Shareholder Equity plus the
        Total Debt, as in the Return on Invested Capital.

        The formula is as follows:

            - Reinvestment = NOPAT - Free Cash Flow to Firm
            - Growth = Sum of Reinvestment / Number of Years / Average Invested Capital

        Reinvestment is lumpy, so each period (column) takes it over all the periods up to
        and including it, from at least a year of data; it never uses later periods. A company
        that reinvests less than its depreciation has a negative growth.
        """
        components = self.get_free_cash_flow_to_firm(rounding=15)
        # Without the cash flow items (an empty result) no company has a growth of its own.
        if components.empty:
            return pd.DataFrame(index=self._tickers, dtype=float)
        nopat = components.xs("Net Operating Profit After Taxes", level=1)
        free_cash_flow = components.xs("Free Cash Flow to Firm", level=1)
        reinvestment = (nopat - free_cash_flow).reindex(self._tickers).T
        invested_capital = (
            (
                self._rows(self._balance_sheet_statement, "Total Shareholder Equity")
                + self._rows(self._balance_sheet_statement, "Total Debt")
            )
            .reindex(self._tickers)
            .T.reindex(reinvestment.index)
        )

        periods_per_year = 4 if self._quarterly else 1
        years = reinvestment.notna().cumsum() / periods_per_year
        total_reinvestment = reinvestment.fillna(0).cumsum()
        return (
            (total_reinvestment / years / invested_capital.expanding().mean())
            .where(years >= 1)
            .T
        )

    def _stable_growth(
        self, company_growth: pd.Series | pd.DataFrame
    ) -> pd.Series | pd.DataFrame:
        """
        The growth rate a company keeps forever when none is given: its own growth, kept
        within 0 and the long-run growth rate, and the long-run rate where it has none. A
        stable growth rate can't exceed the growth of the economy, for which the risk-free
        rate is the upper limit (Damodaran, Investment Valuation, chapter 12); the long-run
        rate stays well below it. A company that shrinks today is not assumed to shrink
        forever, so the stable rate is at least 0.
        """
        return (
            company_growth.reindex(self._tickers)
            .clip(lower=0, upper=LONG_RUN_GROWTH_RATE)
            .fillna(LONG_RUN_GROWTH_RATE)
        )

    def _calendar_sum(
        self, statement: pd.DataFrame, row: str, trailing: int | None
    ) -> pd.DataFrame:
        """
        A statement row on the calendar periods, summed over `trailing` periods where set.
        Without `min_periods` every window must be complete, so a missing period leaves the
        sums that include it NaN instead of letting them span more periods.
        """
        return trailing_sum(calendar_periods(self._rows(statement, row)), trailing)

    def _latest_capital(self, ticker: str) -> dict[str, float]:
        """
        The latest cash, short term investments, total debt, minority interest, preferred
        stock and diluted shares of a ticker, as a DCF takes them: the claims and assets
        the intrinsic valuation adds to and deducts from the Enterprise Value, so that every
        valuation on it arrives at the same Equity Value. A short term investment, minority
        interest or preferred stock that is not reported counts as zero.
        """
        balance = self._balance_sheet_statement

        def optional(row: str) -> float:
            value = self._latest_value(balance, ticker, row)
            return 0.0 if pd.isna(value) else value

        return {
            "cash_and_cash_equivalents": self._latest_value(
                balance, ticker, "Cash and Cash Equivalents"
            ),
            "short_term_investments": optional("Short Term Investments"),
            "total_debt": self._latest_value(balance, ticker, "Total Debt"),
            "minority_interest": optional("Minority Interest"),
            "preferred_stock": optional("Preferred Stock"),
            "shares_outstanding": self._latest_value(
                self._income_statement, ticker, "Weighted Average Shares Diluted"
            ),
        }

    def _competitive_advantage_periods(
        self,
        weighted_average_cost_of_capital: float | dict[str, float] | None,
        growth_rate: float | dict[str, float] | None,
        return_on_new_invested_capital: float | dict[str, float] | None,
        trailing: int | None,
        rounding: int | None,
    ) -> pd.DataFrame:
        """
        The market-implied competitive advantage period of every ticker, see
        the reverse discounted cash flow: from the NOPAT of the latest year, the growth, RONIC
        and WACC given or of each company, and the latest share price and capital.
        """
        trailing, _ = self._annual_trailing(trailing)
        nopat = self._net_operating_profit_after_taxes(trailing).reindex(self._tickers)
        invested_capital = self._rows(
            self._balance_sheet_statement, "Total Shareholder Equity"
        ) + self._rows(self._balance_sheet_statement, "Total Debt")
        return_on_invested_capital = nopat / invested_capital.where(
            invested_capital > 0
        )
        wacc = helpers.rates_per_ticker(
            weighted_average_cost_of_capital,
            self._tickers,
            "weighted average cost of capital",
            self._latest_weighted_average_cost_of_capital,
        )
        growth = helpers.rates_per_ticker(
            growth_rate,
            self._tickers,
            "growth rate",
            lambda: self._latest(self._operating_growth()),
        )
        ronic = helpers.rates_per_ticker(
            return_on_new_invested_capital,
            self._tickers,
            "return on new invested capital",
            lambda: self._latest(return_on_invested_capital),
        )

        rows = {}
        for ticker in self._tickers:
            history = nopat.loc[ticker].dropna()
            if history.empty:
                continue
            share_price = self._latest_price(ticker)
            steady_state, period = intrinsic_model.get_competitive_advantage_period(
                share_price=share_price,
                net_operating_profit_after_taxes=float(history.iloc[-1]),
                growth_rate=growth[ticker],
                return_on_new_invested_capital=ronic[ticker],
                weighted_average_cost_of_capital=wacc[ticker],
                **self._latest_capital(ticker),
            )
            rows[ticker] = {
                "Share Price": share_price,
                "Net Operating Profit After Taxes": float(history.iloc[-1]),
                "Weighted Average Cost of Capital": wacc[ticker],
                "Growth Rate": growth[ticker],
                "Return on New Invested Capital": ronic[ticker],
                "Steady-State Value": steady_state,
                "Competitive Advantage Period": period,
            }

        return apply_rounding(
            pd.DataFrame.from_dict(rows, orient="index"),
            rounding if rounding is not None else self._rounding,
        )

    def _valuation_cash_flows(
        self, cash_flow_type: str, trailing: int | None
    ) -> pd.DataFrame:
        """
        The cash flow a valuation projects, per ticker (rows) and calendar period
        (columns), summed over `trailing` periods where set. A missing period leaves the
        sums that include it NaN instead of letting them span more periods.

        The Free Cash Flow to Firm is built as in the free cash flow to firm of the
        Intrinsic module, NOPAT + Depreciation and Amortization - Capital Expenditure -
        Change in Net Working Capital, with the Operating Income as EBIT: the cash flow to
        all providers of capital, which the WACC discounts into an enterprise value. The
        reported Free Cash Flow and Operating Cash Flow are after interest.
        """
        valid = ["Free Cash Flow to Firm", "Free Cash Flow", "Operating Cash Flow"]
        check_option("cash_flow_type", cash_flow_type, valid)

        def summed(statement: pd.DataFrame, row: str) -> pd.DataFrame:
            return self._calendar_sum(statement, row, trailing)

        if cash_flow_type != "Free Cash Flow to Firm":
            return summed(self._cash_flow_statement, cash_flow_type)

        # The tax rate of the WACC and the EVA (the effective rate within 0 and 1, and 0 without
        # a pre-tax profit), so that a tax benefit or a loss does not raise the NOPAT above EBIT.
        effective_tax_rate = wacc_model.get_corporate_tax_rate(
            income_tax_expense=summed(self._income_statement, "Income Tax Expense"),
            income_before_tax=summed(self._income_statement, "Income Before Tax"),
        )
        nopat = eva_model.get_net_operating_profit_after_taxes(
            ebit=summed(self._income_statement, "Operating Income"),
            effective_tax_rate=effective_tax_rate,
        )
        # The cash flow statement shows a use of cash as negative; the FCFF formula takes
        # the capital expenditure and the increase in working capital as positive amounts.
        return intrinsic_model.get_free_cash_flow_to_firm(
            net_operating_profit_after_taxes=nopat,
            depreciation_and_amortization=summed(
                self._income_statement, "Depreciation and Amortization"
            ),
            capital_expenditure=-summed(
                self._cash_flow_statement, "Capital Expenditure"
            ),
            change_in_net_working_capital=-summed(
                self._cash_flow_statement, "Change in Working Capital"
            ),
        )  # type: ignore[return-value]

    def _unlevered_cost_of_capital(
        self, market_risk_premium: float | None = None
    ) -> pd.DataFrame:
        """
        The unlevered cost of capital per ticker (rows) and period (columns), the discount rate of
        the Adjusted Present Value when none is given: the Capital Asset Pricing Model with the
        unlevered beta (over a year, the last 4 quarters with quarterly
        data) and the risk-free rate and equity risk premium of the Cost of Equity.
        """
        trailing = 4 if self._quarterly else None
        period = "quarterly" if self._quarterly else "yearly"
        years = self._cash_flow_statement.columns
        begin, end = str(years[0]), str(years[-1])

        risk_free_rate, market_returns = self._capital_asset_pricing_inputs(
            self._risk_free_rate_data[period].loc[begin:end, "Adj Close"],
            self._historical_data[period].loc[begin:end, "Return"][
                self._benchmark_name
            ],
            market_risk_premium,
            trailing,
        )
        unlevered_beta = self.get_unlevered_beta(trailing=trailing, rounding=15).xs(
            "Unlevered Beta", level=1
        )

        return (
            wacc_model.get_cost_of_equity(
                risk_free_rate=risk_free_rate,
                beta=unlevered_beta.T,
                benchmark_returns=market_returns,
            )
            .T.reindex(self._tickers)
            .astype(float)
        )

    @handle_errors
    def get_adjusted_present_value(
        self,
        growth_rate: float | list | dict[str, float] | None = None,
        perpetual_growth_rate: float | list | dict[str, float] | None = None,
        unlevered_cost_of_capital: float | list | dict[str, float] | None = None,
        market_risk_premium: float | None = None,
        periods: int = 5,
        trailing: int | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the Adjusted Present Value (APV) of Myers (1974): what a share is worth as the
        value of the company without debt plus the value its debt adds through the interest
        tax shields.

        The Adjusted Present Value (APV) of Myers (1974) values a company as if it had no debt and then adds the
        value its debt brings through the interest tax shields. A DCF at the Weighted Average Cost of Capital
        folds the tax benefit of debt into the discount rate, which assumes the debt stays a constant share of
        the company's value. The APV values the operations and the financing apart: the Free Cash Flow to Firm
        is discounted at the unlevered cost of capital, the return required on the assets alone, and the tax
        savings on the interest at the cost of debt, as they are as risky as the debt. It suits companies whose
        leverage changes, such as leveraged buyouts.

        The formula for the Adjusted Present Value is as follows:

            - Cash Flow Projection_t = Cash Flow Projection(t-1) * (1 + Growth Rate)
            - Unlevered Firm Value = sum(t=1..N, Cash Flow Projection_t / (1 + Unlevered Cost of Capital)^t) +
              Cash Flow Projection_N * (1 + g) / (Unlevered Cost of Capital - g) / (1 + Unlevered Cost of
              Capital)^N
            - Tax Shield = Tax Rate * Cost of Debt * Total Debt
            - Present Value of Tax Shields = sum(t=1..N, Tax Shield / (1 + Cost of Debt)^t) + Tax
              Shield * (1 + g) / (Cost of Debt - g) / (1 + Cost of Debt)^N
            - Adjusted Present Value = Unlevered Firm Value + Present Value of Tax Shields
            - Equity Value = Adjusted Present Value + Cash and Cash Equivalents + Short Term Investments -
              Total Debt - Minority Interest - Preferred Stock
            - Intrinsic Value = Equity Value / Weighted Average Shares Diluted
            - Unlevered Cost of Capital = Risk Free Rate + Unlevered Beta * Equity Risk Premium

        Where $$Cash Flow Projection_0$$ is the Free Cash Flow to Firm, N the number of projection periods and g the
        Perpetual Growth Rate. The debt is kept at its current level over the projection periods and grows at
        the perpetual growth rate after them, with the company. The rates are yearly rates, annually
        compounded.

        The APV and the WACC valuation differ because the APV keeps the debt at its current level while the WACC keeps
        the debt ratio fixed. Compare them under the same assumptions and read the gap as the effect of that debt
        policy on the value, not as an error in either.

        For more information, see the following sources:

        - Myers, S. C. (1974). "Interactions of Corporate Financing and Investment Decisions:
          Implications for Capital Budgeting." The Journal of Finance, 29(1), 1-25.
        - Luehrman, T. A. (1997). "Using APV: A Better Tool for Valuing Operations." Harvard
          Business Review, 75(3), 145-154.
        - Damodaran, A. (2012). "Investment Valuation." Wiley, 3rd edition, chapter 15.

        Also known as: APV, adjusted present value, Myers APV, valuation with tax shields.

        Args:
            growth_rate (float, list or dict, optional): The yearly growth of the Free Cash Flow to
                Firm over the projection periods, one number or a list or dict with a rate per
                ticker. Defaults to None, which uses the growth the company's reinvestment supports,
                as in the intrinsic valuation.
            perpetual_growth_rate (float, list or dict, optional): The growth of the cash flow and the
                debt after the projection periods. Defaults to None, which uses the company's growth
                kept within 0 and the long-run growth rate of 2.5%, as in the intrinsic valuation.
            unlevered_cost_of_capital (float, list or dict, optional): The return required on the
                assets without debt, which discounts the cash flows. Defaults to None, which uses
                the risk-free rate plus the latest unlevered beta (over a
                year) times the equity risk premium of the Cost of Equity. Where the latest period
                has none, it is that of the latest period with one, and a warning names that period
                and rate, as it does for the cost of debt of the tax savings.
            market_risk_premium (float | None, optional): The annual equity risk premium of the
                unlevered cost of capital. Defaults to None, which takes the equity risk premium of
                each company's country, as the Cost of Equity of the weighted average cost of capital.
            periods (int, optional): The number of projection periods, at least 1. Defaults to 5.
            trailing (int | None, optional): The number of trailing periods to sum for the base cash
                flow. The window counts calendar periods, so a period without a report makes it NaN.
                Defaults to None, which uses 4 (the trailing twelve months) with quarterly data and
                the most recent year with yearly data.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults
                to None, which uses the rounding of the Toolkit (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per ticker the Unlevered Cost of Capital, Cost of Debt, Tax Rate, Unlevered
            Firm Value, Present Value of Tax Shields, Adjusted Present Value, Equity Value and
            Intrinsic Value.

        Notes:
        - N is the periods argument.
        - The Cost of Debt (Interest Expense over Total Debt) and the Tax Rate (the effective rate,
        within 0 and 1) are the latest of the weighted average cost of capital, over a year with
        quarterly data. The Total Debt, cash, short term investments, minority interest, preferred
        stock and diluted shares are the latest reported, as in the intrinsic valuation.
        - The expected cost of financial distress, which Damodaran subtracts as the probability of
        default times the cost of bankruptcy, is left out: it rests on assumptions the statements do
        not give. The APV therefore counts the full tax benefit of debt, which is an upper bound for
        highly levered companies.
        - The unlevered cost of capital must exceed the perpetual growth rate and the cost of debt
        must exceed it while there is debt; otherwise the value is not calculated (NaN for the tax
        shields).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["KO", "PEP", "T"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_adjusted_present_value()
        ```

        Which returns:

        |     |                              |   Periods = 5 |
        |:----|:-----------------------------|--------------:|
        | KO  | Unlevered Cost of Capital    |   0.0447      |
        | KO  | Cost of Debt                 |   0.035       |
        | KO  | Tax Rate                     |   0.1788      |
        | KO  | Unlevered Firm Value         |   1.74415e+11 |
        | KO  | Present Value of Tax Shields |   2.67777e+10 |
        | KO  | Adjusted Present Value       |   2.01193e+11 |
        | KO  | Equity Value                 |   1.65745e+11 |
        | KO  | Intrinsic Value              |  38.4291      |
        | PEP | Unlevered Cost of Capital    |   0.0482      |
        | PEP | Cost of Debt                 |   0.0225      |
        | PEP | Tax Rate                     |   0.1903      |
        | PEP | Unlevered Firm Value         |   3.43893e+11 |
        | PEP | Present Value of Tax Shields |               |
        | PEP | Adjusted Present Value       |               |
        | PEP | Equity Value                 |               |
        | PEP | Intrinsic Value              |               |
        | T   | Unlevered Cost of Capital    |   0.0457      |
        | T   | Cost of Debt                 |   0.0391      |
        | T   | Tax Rate                     |   0.1341      |
        | T   | Unlevered Firm Value         |   5.50618e+11 |
        | T   | Present Value of Tax Shields |   2.76518e+10 |
        | T   | Adjusted Present Value       |   5.7827e+11  |
        | T   | Equity Value                 |   4.04559e+11 |
        | T   | Intrinsic Value              |  56.3531      |
        """
        validate_window("periods", periods, 1)
        if trailing is None and self._quarterly:
            trailing = 4

        free_cash_flow_to_firm = self.get_free_cash_flow_to_firm(rounding=15)
        require_input(free_cash_flow_to_firm, "free cash flow to firm")
        cash_flows = free_cash_flow_to_firm.xs("Free Cash Flow to Firm", level=1)

        operating_growth = cache(self._operating_growth)
        growth_rates = helpers.rates_per_ticker(
            growth_rate,
            self._tickers,
            "growth rate",
            lambda: self._latest(operating_growth()),
        )
        perpetual_growth_rates = helpers.rates_per_ticker(
            perpetual_growth_rate,
            self._tickers,
            "perpetual growth rate",
            lambda: self._stable_growth(self._latest(operating_growth())),
        )
        unlevered_costs = helpers.rates_per_ticker(
            unlevered_cost_of_capital,
            self._tickers,
            "unlevered cost of capital",
            lambda: self._latest_rate(
                self._unlevered_cost_of_capital(market_risk_premium),
                "unlevered cost of capital",
            ),
        )
        wacc = self._weighted_average_cost_of_capital(
            trailing=4 if self._quarterly else None
        )
        costs_of_debt = self._latest_rate(
            wacc.xs("Cost of Debt", level=1).reindex(self._tickers), "cost of debt"
        )
        tax_rates = self._latest(
            wacc.xs("Corporate Tax Rate", level=1).reindex(self._tickers)
        )

        values = {}
        for ticker in self._tickers:
            if not helpers.exceeds_growth(
                ticker,
                unlevered_costs[ticker],
                perpetual_growth_rates[ticker],
                "unlevered cost of capital",
            ):
                continue
            capital = self._latest_capital(ticker)
            cash_flow_series = (
                trailing_sum(cash_flows.loc[[ticker]], trailing).loc[ticker].dropna()
            )
            if cash_flow_series.empty or not capital["shares_outstanding"] > 0:
                logger.warning(
                    "%s has no Free Cash Flow to Firm or shares, so its Adjusted Present Value is "
                    "not calculated.",
                    ticker,
                )
                continue

            components = intrinsic_model.get_adjusted_present_value(
                cash_flow=float(cash_flow_series.iloc[-1]),
                growth_rate=growth_rates[ticker],
                perpetual_growth_rate=perpetual_growth_rates[ticker],
                unlevered_cost_of_capital=unlevered_costs[ticker],
                cost_of_debt=float(costs_of_debt.get(ticker, np.nan)),
                tax_rate=float(tax_rates.get(ticker, np.nan)),
                periods=periods,
                **capital,
            )
            rates = pd.DataFrame(
                {
                    components.columns[0]: [
                        unlevered_costs[ticker],
                        float(costs_of_debt.get(ticker, np.nan)),
                        float(tax_rates.get(ticker, np.nan)),
                    ]
                },
                index=["Unlevered Cost of Capital", "Cost of Debt", "Tax Rate"],
            )
            values[ticker] = apply_rounding(
                pd.concat([rates, components]),
                rounding if rounding is not None else self._rounding,
            )

        if not values:
            return pd.DataFrame()

        return pd.concat(values)

    @handle_errors
    def get_reverse_discounted_cash_flow(
        self,
        perpetual_growth_rate: float | dict[str, float] = LONG_RUN_GROWTH_RATE,
        weighted_average_cost_of_capital: float | dict[str, float] | None = None,
        periods: int = 5,
        cash_flow_type: str = "Free Cash Flow to Firm",
        trailing: int | None = None,
        method: Literal["growth", "competitive_advantage_period"] = "growth",
        growth_rate: float | dict[str, float] | None = None,
        return_on_new_invested_capital: float | dict[str, float] | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the growth rate the share price implies, a reverse Discounted Cash Flow (DCF), or
        the number of years of value-creating growth it implies (the competitive advantage period).

        A reverse Discounted Cash Flow (DCF) turns the usual valuation around. Instead of estimating growth to
        arrive at a value, it takes the current share price as given and solves for the yearly cash flow growth
        over the projection periods at which the DCF value per share equals that price.

        The DCF is the same as that of the intrinsic valuation, by default on the Free Cash Flow to the Firm.

        The formula for the reverse Discounted Cash Flow is as follows:

        - Cash Flow Projection_t = Cash Flow Projection(t-1) * (1 + Implied Growth Rate)
        - Terminal Value = Cash Flow Projection_N * (1 + Perpetual Growth Rate) / (WACC - Perpetual Growth Rate)
        - Equity Value = sum(t=1..N, Cash Flow Projection_t / (1 + WACC)^t) + Terminal Value / (1 + WACC)^N +
          Cash + Short Term Investments - Total Debt - Minority Interest - Preferred Stock
        - Equity Value / Shares Outstanding = Share Price

        Where $$Cash Flow Projection_0$$ is the base cash flow, N the number of projection periods and the Implied
        Growth Rate the growth rate at which the Equity Value per share equals the Share Price.

        The market-implied competitive advantage period of Mauboussin and Johnson (1997) asks instead
        how long the company must keep investing at a return above its cost of capital for the share
        price to be right. The value of the current operations is the NOPAT as a perpetuity without
        growth (the steady-state value); every year of the period adds the value of that year's new
        investments, which earn the return on new invested capital (RONIC) forever. A company with a
        lasting moat earns a long period; Mauboussin and Johnson found most periods between 0 and 20
        years.

        The formula for the competitive advantage period is as follows:

        - Steady State Value = NOPAT / WACC
        - Investment_t = NOPAT * (1 + Growth Rate)^(t - 1) * Growth Rate / RONIC
        - Value Created_t = Investment_t * (RONIC - WACC) / (WACC * (1 + WACC)^t)
        - (Steady State Value + sum(t=1..T, Value Created_t) + Net Cash) / Shares Outstanding = Share Price
        - Net Cash = Cash + Short Term Investments - Total Debt - Minority Interest - Preferred Stock

        The Competitive Advantage Period is the T at which the value per share equals the Share Price, interpolated
        within the year in which the value reaches the share price.

        The implied growth is the market's expectation for the cash flows, so set it against the growth the company
        has achieved: an implied growth far above that history means the price assumes more than the company has
        delivered. The implied growth depends on the WACC and the perpetual growth rate as much as on the cash flows,
        so test it across a range of those inputs before comparing it with the company's record.

        The competitive advantage period is the number of years of returns above the cost of capital that the price
        already counts on. Read it beside the return on new invested capital that the formula uses: the value a year
        adds is proportional to the gap between that return and the WACC, so a small gap makes a long period matter
        little.

        For more information, see the following book:

        - Rappaport, A. and Mauboussin, M.J. (2001). "Expectations Investing: Reading Stock
          Prices for Better Returns." Harvard Business School Press.
        - Mauboussin, M. J. and Johnson, P. (1997). "Competitive Advantage Period: The Neglected
          Value Driver." Financial Management, 26(2), 67-74.

        Also known as: reverse DCF, market-implied growth, expectations investing, market-implied
        competitive advantage period (MICAP).

        Args:
            perpetual_growth_rate (float | dict[str, float], optional): The growth after the
                projection periods, one number or a number per ticker. Defaults to the
                long-run growth rate of 2.5%.
            weighted_average_cost_of_capital (float | dict[str, float] | None, optional):
                The discount rate, one number or a number per ticker. Defaults to None,
                which uses the latest Weighted Average Cost of Capital of each company,
                calculated over a year (the last 4 quarters with quarterly data) whatever
                `trailing` the cash flows use, as the rate is a yearly one. Where the latest
                period has none (a period with debt and no interest expense has no cost of
                debt), it is that of the latest period with one, and a warning names that
                period and rate.
            periods (int, optional): The number of projection periods, at least 1. Defaults to 5.
            cash_flow_type (str, optional): The cash flow to project. The reported cash flows are after interest
                (cash flows to equity), so that discounting them at the WACC and subtracting the debt counts the
                cost of debt twice. Options are: "Free Cash Flow to Firm" (see the free cash flow to firm, the cash
                flow to debt and equity holders that the WACC discounts into an enterprise value), "Free Cash Flow"
                (as reported), "Operating Cash Flow" (as reported). Defaults to "Free Cash Flow to Firm".
            trailing (int | None, optional): Sum the cash flow over this many periods (e.g.
                4 quarters) instead of taking the latest one. The window counts calendar
                periods, so a period without a report makes it NaN. Defaults to None, which
                sums the last 4 quarters (a trailing twelve months) for quarterly data and
                takes the latest year otherwise, as the projection periods are years.
            method (str, optional): What the share price is solved for. Options are: "growth" (the
                implied growth rate of the cash flow), "competitive_advantage_period" (the years of
                value-creating growth). Defaults to "growth".
            growth_rate (float | dict[str, float] | None, optional): The yearly growth of the NOPAT
                during the competitive advantage period, one number or a number per ticker. Defaults
                to None, which uses the growth the company's reinvestment supports, as in
                the intrinsic valuation.
            return_on_new_invested_capital (float | dict[str, float] | None, optional): The return on
                the investments of the competitive advantage period, one number or a number per
                ticker. Defaults to None, which uses the latest Return on Invested Capital (NOPAT over
                the Total Shareholder Equity plus the Total Debt).
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per ticker the Share Price, the Cash Flow used, the Weighted
            Average Cost of Capital, the Perpetual Growth Rate, the Implied Growth Rate and,
            for comparison, the Historical Growth Rate (the compound annual growth of the
            cash flow as used, so summed over `trailing` periods where set, from the first
            to the latest reported period) with the Historical Growth Period it covers, the
            first and latest period such as "2021-2025" (or "2024Q1-2025Q3" with quarterly
            data). With the competitive advantage period, per ticker the Share Price, the NOPAT, the
            Weighted Average Cost of Capital, the Growth Rate, the Return on New Invested Capital, the
            Steady-State Value per share and the Competitive Advantage Period in years.

        Notes:
        - The DCF is calculated as in the intrinsic valuation.
        - The column Steady-State Value is the value per share without the competitive advantage
          period, (Steady State Value + Net Cash) / Shares Outstanding.
        - A negative cash flow, or a discount rate at or below the perpetual growth rate,
          has no implied growth rate and gives NaN.
        - The Historical Growth Rate counts four quarters as a year with quarterly data and
          is NaN when the first or latest cash flow is not positive. The years are those
          between the first and the latest cash flow on the calendar, and a trailing sum
          that includes a missing period is NaN rather than one over more periods. The
          Historical Growth Period is empty (NaN) where the Historical Growth Rate is.
        - The competitive advantage period is 0 when the steady-state value already exceeds the
          share price, and NaN when the growth creates no value (a RONIC at or below the WACC, or a
          growth rate of 0 or less), or when the share price is not reached within 100 years. It is
          interpolated within the year in which the value reaches the share price. The NOPAT is
          that of the latest year (the trailing four quarters with quarterly data), and the
          `periods`, `perpetual_growth_rate` and `cash_flow_type` of the implied growth rate do not
          apply to it.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "NVDA"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_reverse_discounted_cash_flow(weighted_average_cost_of_capital=0.09)
        ```

        Which returns:

        |      |   Share Price |   Cash Flow |   Weighted Average Cost of Capital |   Perpetual Growth Rate |   Implied Growth Rate |   Historical Growth Rate | Historical Growth Period   |
        |:-----|--------------:|------------:|-----------------------------------:|------------------------:|----------------------:|-------------------------:|:---------------------------|
        | AAPL |        271.86 | 8.62639e+10 |                               0.09 |                   0.025 |                0.3068 |                   0.0545 | 2020-2025                  |
        | MSFT |        483.62 | 7.0121e+10  |                               0.09 |                   0.025 |                0.328  |                   0.1183 | 2020-2025                  |
        | NVDA |        186.5  | 5.98933e+10 |                               0.09 |                   0.025 |                0.4431 |                   1.0031 | 2020-2024                  |
        """
        check_option("method", method, ("growth", "competitive_advantage_period"))
        validate_window("periods", periods, 1)
        if method == "competitive_advantage_period":
            return self._competitive_advantage_periods(
                weighted_average_cost_of_capital,
                growth_rate,
                return_on_new_invested_capital,
                trailing,
                rounding,
            )

        perpetual = helpers.rates_per_ticker(
            perpetual_growth_rate, self._tickers, "perpetual growth rate"
        )
        # The projection periods and the growth rates are yearly, so a quarterly cash flow is
        # summed into a year rather than projected as if it were one.
        if trailing is None and self._quarterly:
            trailing = 4
        periods_per_year = 4 if self._quarterly else 1
        wacc = helpers.rates_per_ticker(
            weighted_average_cost_of_capital,
            self._tickers,
            "weighted average cost of capital",
            self._latest_weighted_average_cost_of_capital,
        )
        cash_flows = self._valuation_cash_flows(cash_flow_type, trailing)

        rows = {}
        without_price = []
        for ticker in self._tickers:
            # Summed on the calendar periods before the NaNs are dropped, so that a missing
            # period does not stretch a trailing sum over more periods than `trailing`.
            history = cash_flows.loc[ticker].dropna()
            if history.empty:
                continue
            cash_flow = float(history.iloc[-1])
            share_price = self._latest_price(ticker)
            if np.isnan(share_price):
                without_price.append(ticker)
            implied = intrinsic_model.get_implied_growth_rate(
                share_price=share_price,
                cash_flow=cash_flow,
                perpetual_growth_rate=perpetual[ticker],  # type: ignore[arg-type]
                weighted_average_cost_of_capital=wacc[ticker],
                **self._latest_capital(ticker),
                periods=periods,
            )
            # The years between the first and the latest cash flow, counted on the calendar so
            # that a missing period in between does not shorten them.
            years = (
                (history.index[-1] - history.index[0]).n / periods_per_year
                if isinstance(history.index, pd.PeriodIndex)
                else (len(history) - 1) / periods_per_year
            )
            first = float(history.iloc[0])
            historical = (
                (cash_flow / first) ** (1 / years) - 1
                if years > 0 and first > 0 and cash_flow > 0
                else float("nan")
            )
            rows[ticker] = {
                "Share Price": share_price,
                "Cash Flow": cash_flow,
                "Weighted Average Cost of Capital": wacc[ticker],
                "Perpetual Growth Rate": perpetual[ticker],
                "Implied Growth Rate": implied,
                "Historical Growth Rate": historical,
                # The first and latest period the Historical Growth Rate is measured over.
                "Historical Growth Period": (
                    f"{history.index[0]}-{history.index[-1]}"
                    if not np.isnan(historical)
                    else np.nan
                ),
            }

        # A date range after the prices (or without them) still has the statements of the
        # year before it, so the result would otherwise show cash flows without a reason for
        # the missing implied growth rate.
        if without_price:
            logger.warning(
                "%s has no share price between %s and %s, so the implied growth rate is NaN and the "
                "cash flow is the latest one before the end date. Please choose a date range with prices.",
                ", ".join(without_price),
                self._start_date,
                self._end_date,
            )

        # Built per row so that the numbers keep a float dtype next to the period labels.
        return apply_rounding(
            pd.DataFrame.from_dict(rows, orient="index"),
            rounding if rounding is not None else self._rounding,
        )

    @handle_errors
    def get_earnings_power_value(
        self,
        weighted_average_cost_of_capital: float | dict[str, float] | None = None,
        periods: int = 5,
        trailing: int | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the Earnings Power Value (EPV), the value of a company's current earnings if
        they never grew.

        The Earnings Power Value (EPV) is the value of a company's current earnings if they never grew.
        Greenwald, Kahn, Sonkin and van Biema (2001) use it to separate what is known (today's earnings power)
        from what is speculative (growth), and so answer how much of a share price the business as it stands
        supports: the operating margin is averaged over several years and applied to the latest yearly revenue,
        taxed, and capitalized at the cost of capital. Averaging the margin over a cycle keeps a peak or a
        trough year from setting the value, and leaving out growth avoids the least reliable input of a
        discounted cash flow valuation.

        The formula for the Earnings Power Value is as follows:

        - Normalized Operating Income = Average Operating Margin * Latest Revenue
        - NOPAT = Normalized Operating Income * (1 - Average Tax Rate)
        - Earnings Power Value = NOPAT / WACC
        - EPV per Share = (EPV + Cash + Short Term Investments - Total Debt - Minority Interest -
          Preferred Stock) / Shares Outstanding

        Where Average Operating Margin is the mean of the Operating Income over the Revenue of the last five
        years (by default), Latest Revenue the revenue of the latest year (the trailing four quarters on
        quarterly data), Average Tax Rate the mean of the Income Tax Expense over the Income Before Tax of the
        same years, kept within 0 and 1, NOPAT the normalized net operating profit after taxes, WACC the weighted
        average cost of capital (by default the company's latest one), EPV the Earnings Power Value, and Cash,
        Short Term Investments, Total Debt, Minority Interest, Preferred Stock and Shares Outstanding (the
        diluted weighted average shares) the latest figures of the statements. The Price to EPV is the share
        price over the EPV per share.

        A share price well above the EPV per share means the market pays for growth, which only adds value when
        the company earns more than its cost of capital on it, and so only for a company with a lasting
        competitive advantage; a price near or below it means the market expects little growth, or doubts that
        the current earnings will last. Greenwald et al. (2001) compare the EPV with the reproduction value of the
        assets: an EPV well above it points to a franchise that earns more than its capital costs, an EPV below
        it to a business that destroys value. Compare it with the discounted cash flow value of the intrinsic
        valuation, the gap between the two being what the growth assumptions add, and with the present value of
        growth opportunities, which asks the same question with the reported earnings.

        The value is a perpetuity, so it is very sensitive to the cost of capital: a WACC of 0.08 instead of
        0.10 raises it by a quarter. The calculation assumes that maintenance capital expenditure equals the
        depreciation, which overstates the earnings power of a company whose assets cost more to replace than
        they did to buy, as in times of inflation, and understates it for one whose depreciation includes the
        amortization of acquired intangibles that need no replacement. Greenwald et al. also add back the part of
        the research, advertising and other spending that builds the business rather than maintains it, which
        this calculation leaves in the operating income, so it understates the earnings power of companies that
        invest heavily through the income statement. Five years can still fall within one phase of the cycle,
        and a company whose margin changed for good over the period is valued at a margin it no longer earns.

        For more information, see the following book:

        - Greenwald, B.C.N., Kahn, J., Sonkin, P.D. and van Biema, M. (2001). "Value
          Investing: From Graham to Buffett and Beyond." Wiley.

        Also known as: EPV, no-growth value, Greenwald valuation.

        Args:
            weighted_average_cost_of_capital (float | dict[str, float] | None, optional):
                The discount rate, one number or a number per ticker. Defaults to None,
                which uses the latest Weighted Average Cost of Capital of each company,
                calculated over a year (the last 4 quarters with quarterly data) whatever
                `trailing` the cash flows use, as the rate is a yearly one. Where the latest
                period has none (a period with debt and no interest expense has no cost of
                debt), it is that of the latest period with one, and a warning names that
                period and rate.
            periods (int, optional): The number of periods the operating margin and tax rate
                are averaged over; with `trailing`, the number of trailing sums, `trailing`
                calendar periods apart so that they do not overlap, counted back from the
                latest reported one. A sum that includes a missing period is left out of
                the average. At least 1. Defaults to 5.
            trailing (int | None, optional): Sum the revenue, operating income, taxes and
                income before tax over this many periods (e.g. 4 quarters), so that the
                margin is applied to a year of revenue. The window counts calendar periods,
                so a period without a report makes it NaN. Defaults to None, which uses 4 (a
                trailing twelve months) for quarterly data and the yearly figures otherwise.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per ticker the Average Operating Margin, Normalized Operating
            Income, Tax Rate, Normalized NOPAT, Weighted Average Cost of Capital, Earnings
            Power Value, Equity Value, Earnings Power Value per Share, Share Price and the
            Price to EPV ratio.

        Notes:
        - Maintenance capital expenditure is assumed to equal depreciation, so operating
          income stands in for the cash the business could pay out without shrinking.
        - With quarterly data and the default trailing twelve months, the margins of the
          last five years are averaged and applied to the revenue of the last four quarters,
          as with yearly data.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "KO"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_earnings_power_value(weighted_average_cost_of_capital=0.08)
        ```

        Which returns:

        |      |   Average Operating Margin |   Normalized Operating Income |   Tax Rate |   Normalized NOPAT |   Weighted Average Cost of Capital |   Earnings Power Value |   Equity Value |   Earnings Power Value per Share |   Share Price |   Price to EPV |
        |:-----|---------------------------:|------------------------------:|-----------:|-------------------:|-----------------------------------:|-----------------------:|---------------:|---------------------------------:|--------------:|---------------:|
        | AAPL |                     0.3067 |                   1.27656e+11 |     0.1679 |        1.06229e+11 |                               0.08 |            1.32786e+12 |    1.27018e+12 |                          84.652  |        271.86 |         3.2115 |
        | KO   |                     0.2534 |                   1.21476e+10 |     0.1861 |        9.88662e+09 |                               0.08 |            1.23583e+11 |    8.81348e+10 |                          20.4347 |         69.91 |         3.4211 |
        | MSFT |                     0.4314 |                   1.2153e+11  |     0.1636 |        1.01652e+11 |                               0.08 |            1.27066e+12 |    1.25303e+12 |                         167.853  |        483.62 |         2.8812 |
        """
        validate_window("periods", periods, 1)

        # The NOPAT is capitalized as a yearly amount, so quarterly figures are summed into a
        # year (a trailing twelve months) before the margin is applied to the revenue.
        if trailing is None and self._quarterly:
            trailing = 4
        wacc = helpers.rates_per_ticker(
            weighted_average_cost_of_capital,
            self._tickers,
            "weighted average cost of capital",
            self._latest_weighted_average_cost_of_capital,
        )

        # On the calendar periods, so that the steps below count calendar periods.
        revenue, operating_income, taxes, income_before_tax = (
            self._calendar_sum(self._income_statement, row, trailing)
            for row in (
                "Revenue",
                "Operating Income",
                "Income Tax Expense",
                "Income Before Tax",
            )
        )

        rows = {}
        for ticker in self._tickers:
            reported = (
                revenue.loc[ticker].notna() & operating_income.loc[ticker].notna()
            )
            if not reported.any():
                continue
            # Every `trailing`-th calendar period counted back from the latest reported one,
            # so that the averaged margins cover separate years instead of overlapping
            # twelve-month windows, keeping those reported: a missing period drops its year
            # rather than shifting the steps onto overlapping windows.
            latest = int(reported.to_numpy().nonzero()[0][-1])
            positions = list(range(latest, -1, -(trailing or 1)))[:periods][::-1]
            columns = revenue.columns[positions][reported.iloc[positions].to_numpy()]
            if columns.empty:
                continue
            result = intrinsic_model.get_earnings_power_value(
                revenue=revenue.loc[ticker, columns],
                operating_income=operating_income.loc[ticker, columns],
                income_tax_expense=taxes.loc[ticker, columns],
                income_before_tax=income_before_tax.loc[ticker, columns],
                weighted_average_cost_of_capital=wacc[ticker],
                **self._latest_capital(ticker),
            )
            share_price = self._latest_price(ticker)
            result = pd.concat(
                [
                    result.iloc[:4],
                    pd.Series({"Weighted Average Cost of Capital": wacc[ticker]}),
                    result.iloc[4:],
                    pd.Series(
                        {
                            "Share Price": share_price,
                            # No ratio to an Earnings Power Value of 0 (or none per share).
                            "Price to EPV": (
                                share_price / result["Earnings Power Value per Share"]
                                if result["Earnings Power Value per Share"] != 0
                                else np.nan
                            ),
                        }
                    ),
                ]
            )
            rows[ticker] = result

        return apply_rounding(
            pd.DataFrame(rows).T, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_monte_carlo_intrinsic_valuation(
        self,
        growth_rate: float | dict[str, float] | None = None,
        growth_rate_volatility: float = 0.02,
        perpetual_growth_rate: float | dict[str, float] | None = None,
        perpetual_growth_rate_volatility: float = 0.005,
        weighted_average_cost_of_capital: float | dict[str, float] | None = None,
        weighted_average_cost_of_capital_volatility: float = 0.01,
        periods: int = 5,
        simulations: int = 10000,
        cash_flow_type: str = "Free Cash Flow to Firm",
        trailing: int | None = None,
        seed: int | None = 0,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the distribution of the intrinsic value per share when the inputs of the
        Discounted Cash Flow model are uncertain.

        A Monte Carlo valuation shows the distribution of the intrinsic value per share when the inputs of the
        Discounted Cash Flow (DCF) model are uncertain. A single DCF value hides how sensitive it is to its
        assumptions, so in every simulation the growth rate, the perpetual growth rate and the discount rate are
        drawn from normal distributions around their expected values, and the DCF of the intrinsic valuation is
        calculated for each draw. The spread of the outcomes, and the probability that the value exceeds the
        share price, show how robust the conclusion is: it answers not only what the company is worth on the
        central assumptions, but how likely the share price is to be below its value given how uncertain those
        assumptions are. Damodaran (2012) presents simulations as a way to use the whole distribution of an
        input instead of its expected value alone.

        The formula for the Monte Carlo valuation draws the three rates in every simulation:

        - g = Normal(Growth Rate, Growth Rate Volatility)
        - g_p = Normal(Perpetual Growth Rate, Perpetual Growth Rate Volatility)
        - WACC = Normal(Weighted Average Cost of Capital, Weighted Average Cost of Capital Volatility)

        Where Normal is a draw from the normal distribution with that mean and standard deviation, each drawn
        independently. Draws in which the discount rate does not exceed the perpetual growth rate by at least
        half a percentage point are redrawn, as the terminal value is undefined there. The DCF then projects the
        latest yearly cash flow over N years at the growth g, adds a terminal value that grows at $$g_p$$ forever,
        and discounts both at the WACC:

        - Terminal Value = Cash Flow * (1 + g)^N * (1 + g_p) / (WACC - g_p)
        - Enterprise Value = sum(t=1..N, Cash Flow * (1 + g)^t / (1 + WACC)^t) + Terminal Value / (1 + WACC)^N
        - Value per Share = (Enterprise Value + Net Cash) / Shares Outstanding

        Where Cash Flow is the latest yearly cash flow (by default the free cash flow to the firm, the trailing
        four quarters on quarterly data), N the number of projection years, the rates yearly and compounded
        once a year, Net Cash the latest Cash and Cash Equivalents plus Short Term Investments minus the Total
        Debt, Minority Interest and Preferred Stock, and Shares Outstanding the latest diluted weighted average
        shares. The result gives the mean, the standard deviation and the percentiles of the value per share over
        all simulations, and the Probability Undervalued, the share of simulations in which the value per share
        exceeds the latest share price.

        A narrow distribution well above the share price is a robust case for undervaluation, one that straddles
        the price says the conclusion hangs on the assumptions. The 5th and 95th percentiles show the range the
        assumptions allow; the median is less affected than the mean by the long right tail the terminal value
        produces when the discount rate comes close to the perpetual growth rate. Compare the result with the
        single value of the intrinsic valuation, with the reverse discounted cash flow, which asks what growth the
        share price implies, and with the earnings power value, which leaves growth out altogether.

        The distribution reflects the volatilities that are put in, not the uncertainty of the business: they are
        judgments, and doubling them widens the range without any new information. The rates are drawn independently,
        while they are linked in practice (higher inflation raises both the discount rate and the nominal growth), so the
        spread can be too narrow or too wide. Everything starts from a single year's cash flow, so a peak or a trough
        year, a large working capital swing or a year of heavy investment shifts the whole distribution. With a few
        projection years the terminal value makes up most of the value, so the perpetual growth rate and the discount rate
        then matter more than the growth over the projection years. A probability undervalued of 0.9 is a statement about
        the model, not the chance that the share price will rise.

        For more information, see the following book:

        - Damodaran, A. (2012). "Investment Valuation: Tools and Techniques for Determining
          the Value of Any Asset." Wiley, 3rd edition, chapter 33 (probabilistic approaches).

        Also known as: Monte Carlo DCF, probabilistic valuation, DCF simulation.

        Args:
            growth_rate (float | dict[str, float] | None, optional): The expected yearly
                growth over the projection periods, one number or a number per ticker. Defaults
                to None, which uses the growth the company's reinvestment supports, as in
                the intrinsic valuation.
            growth_rate_volatility (float, optional): The standard deviation of the growth
                rate, 0 or more. Defaults to 0.02.
            perpetual_growth_rate (float | dict[str, float] | None, optional): The expected
                growth after the projection periods. Defaults to None, which uses the company's
                growth kept within 0 and the long-run growth rate of 2.5% (2.5% where it has none).
            perpetual_growth_rate_volatility (float, optional): Its standard deviation, 0 or
                more. Defaults to 0.005.
            weighted_average_cost_of_capital (float | dict[str, float] | None, optional):
                The expected discount rate. Defaults to None, which uses the latest Weighted
                Average Cost of Capital of each company, calculated over a year (the last 4
                quarters with quarterly data) whatever `trailing` the cash flows use, as the
                rate is a yearly one. Where the latest period has none, it is that of the
                latest period with one, and a warning names that period and rate.
            weighted_average_cost_of_capital_volatility (float, optional): Its standard
                deviation, 0 or more. Defaults to 0.01.
            periods (int, optional): The number of projection periods, at least 1. Defaults to 5.
            simulations (int, optional): The number of simulations. Defaults to 10,000.
            cash_flow_type (str, optional): The cash flow to project. The reported cash flows are after interest
                (cash flows to equity), so that discounting them at the WACC and subtracting the debt counts the
                cost of debt twice. Options are: "Free Cash Flow to Firm" (see the free cash flow to firm, the cash
                flow to debt and equity holders that the WACC discounts into an enterprise value), "Free Cash Flow"
                (as reported), "Operating Cash Flow" (as reported). Defaults to "Free Cash Flow to Firm".
            trailing (int | None, optional): Sum the cash flow over this many periods (e.g.
                4 quarters) instead of taking the latest one. The window counts calendar
                periods, so a period without a report makes it NaN. Defaults to None, which
                sums the last 4 quarters (a trailing twelve months) for quarterly data and
                takes the latest year otherwise, as the projection periods are years.
            seed (int | None, optional): The seed of the random numbers, so that results
                can be reproduced. Defaults to 0; None gives different draws every time.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per ticker the Mean, Standard Deviation and the 5th, 25th, 50th,
            75th and 95th Percentile of the value per share, the Share Price and the
            Probability Undervalued (the share of simulations above the share price).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_monte_carlo_intrinsic_valuation()
        ```

        Which returns:

        |      |     Mean |   Standard Deviation |   5th Percentile |   25th Percentile |   50th Percentile |   75th Percentile |   95th Percentile |   Share Price |   Probability Undervalued |
        |:-----|---------:|---------------------:|-----------------:|------------------:|------------------:|------------------:|------------------:|--------------:|--------------------------:|
        | AAPL |  83.9988 |              16.3235 |          62.3819 |           72.7029 |           81.6781 |           92.6049 |           113.888 |        271.86 |                    0.0001 |
        | MSFT | 209.732  |              54.4736 |         146.029  |          174.188  |          199.786  |          233.56   |           305.64  |        483.62 |                    0.0026 |
        """
        validate_window("periods", periods, 1)
        for name, volatility in (
            ("growth_rate_volatility", growth_rate_volatility),
            ("perpetual_growth_rate_volatility", perpetual_growth_rate_volatility),
            (
                "weighted_average_cost_of_capital_volatility",
                weighted_average_cost_of_capital_volatility,
            ),
        ):
            if not volatility >= 0:
                raise InvalidArgumentError(
                    f"{name} is a standard deviation, which is 0 or more, not {volatility!r}. "
                    f"Please pass 0 or a positive number as {name}."
                )

        operating_growth = cache(lambda: self._latest(self._operating_growth()))
        growth = helpers.rates_per_ticker(
            growth_rate, self._tickers, "growth rate", operating_growth
        )
        perpetual = helpers.rates_per_ticker(
            perpetual_growth_rate,
            self._tickers,
            "perpetual growth rate",
            lambda: self._stable_growth(operating_growth()),
        )
        # The growth rates are yearly, so a quarterly cash flow is summed into a year.
        if trailing is None and self._quarterly:
            trailing = 4
        wacc = helpers.rates_per_ticker(
            weighted_average_cost_of_capital,
            self._tickers,
            "weighted average cost of capital",
            self._latest_weighted_average_cost_of_capital,
        )
        cash_flows = self._valuation_cash_flows(cash_flow_type, trailing)

        def simulate(ticker: str) -> dict[str, float]:
            # Summed on the calendar periods before the NaNs are dropped, so that a missing
            # period does not stretch a trailing sum over more periods than `trailing`.
            history = cash_flows.loc[ticker].dropna()
            if history.empty:
                raise ValueError("it has no cash flow.")
            try:
                values = intrinsic_model.get_monte_carlo_intrinsic_value(
                    cash_flow=float(history.iloc[-1]),
                    growth_rate=growth[ticker],  # type: ignore[arg-type]
                    growth_rate_volatility=growth_rate_volatility,
                    perpetual_growth_rate=perpetual[ticker],  # type: ignore[arg-type]
                    perpetual_growth_rate_volatility=perpetual_growth_rate_volatility,
                    weighted_average_cost_of_capital=wacc[ticker],
                    weighted_average_cost_of_capital_volatility=weighted_average_cost_of_capital_volatility,
                    **self._latest_capital(ticker),
                    periods=periods,
                    simulations=simulations,
                    seed=seed,
                )
            except ValueError as error:
                # One discount and one growth rate for every company fail for all of them, which
                # is a mistake in the call; a rate of its own only leaves out that company.
                if np.isscalar(weighted_average_cost_of_capital) and np.isscalar(
                    perpetual_growth_rate
                ):
                    raise InvalidArgumentError(str(error)) from error
                raise
            share_price = self._latest_price(ticker)
            percentiles = pd.Series(values).quantile([0.05, 0.25, 0.5, 0.75, 0.95])
            return {
                "Mean": float(values.mean()),
                "Standard Deviation": float(values.std()),
                "5th Percentile": percentiles[0.05],
                "25th Percentile": percentiles[0.25],
                "50th Percentile": percentiles[0.5],
                "75th Percentile": percentiles[0.75],
                "95th Percentile": percentiles[0.95],
                "Share Price": share_price,
                "Probability Undervalued": (
                    float((values > share_price).mean())
                    # Without a share price or a simulated value there is nothing to compare.
                    if pd.notna(share_price) and pd.notna(values).any()
                    else float("nan")
                ),
            }

        rows = calculate_each(self._tickers, simulate, "simulated intrinsic value")

        return apply_rounding(
            pd.DataFrame(rows).T, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_peer_comparison(
        self,
        peers: dict[str, list[str]] | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Compare every company with its peers on valuation, profitability, growth and leverage.

        A peer comparison sets a company's valuation, profitability, growth and leverage against those of
        comparable companies. For each metric it places the company's latest value next to the median and mean
        of its peers and gives the company's percentile among them (the share of peers with a lower value),
        which tells at a glance whether a company is expensive or cheap, and better or worse run, than its
        peers.

        The metrics are the Price-to-Earnings, EV-to-EBITDA, Price-to-Book and Price-to-Sales ratios, the Gross,
        Operating and Net Profit Margin, the Return on Equity and on Invested Capital, Revenue Growth, the
        Debt-to-Equity ratio and the Dividend Yield.

        The Peer Mean of the four valuation multiples is the harmonic mean of the positive
        values, the average of multiples Baker and Ruback (1999) favour: the arithmetic mean is dominated by
        peers with earnings (or book value, or sales) close to zero, and a negative multiple
        says nothing about the price paid. The other metrics use the arithmetic mean.

        A percentile above 50 means the company is above the median of its peers on that metric. For a valuation
        multiple a higher percentile means it is more expensive than most of them, while for a margin or a return a
        higher one means it is better run. Read the company against the median rather than the mean, since a single
        extreme peer moves the mean, and keep in mind that a small peer group makes every percentile coarse.

        For more information, see the following papers:

        - Baker, M. and Ruback, R.S. (1999). "Estimating Industry Multiples." Working paper,
          Harvard University.
        - Liu, J., Nissim, D. and Thomas, J. (2002). "Equity Valuation Using Multiples."
          Journal of Accounting Research, 40(1), 135-172.

        Also known as: comparable companies analysis, comps, relative valuation, peer
        group analysis.

        Args:
            peers (dict[str, list[str]] | None, optional): The peers per ticker, e.g.
                {"AAPL": ["MSFT", "GOOGL"]}. Defaults to None, which uses the peers
                Financial Modeling Prep lists for each company (same sector and exchange,
                similar size).
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per ticker and metric the Company value, the Peer Median and Peer
            Mean (harmonic for the valuation multiples), the Percentile (0 to 1) and the
            number of Peers with a value.

        Notes:
        - Every metric is that of the latest period up to the Toolkit's end date: the fiscal year,
          or with quarterly data the quarter, with the ratios over the trailing year and the
          Revenue Growth over the same quarter a year earlier. The peers are retrieved with the
          Toolkit's settings (quarterly, `point_in_time` and `convert_currency`), so the Company
          column equals the Toolkit's own ratios of that period.
        - A high percentile is not always good: for valuation ratios it means expensive,
          for margins and returns it means strong.
        - Retrieving the peers' financial statements takes a few seconds per peer.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_peer_comparison()
        ```

        Which returns:

        |      |                            |   Company |   Peer Median |   Peer Mean |   Percentile |   Peers |
        |:-----|:---------------------------|----------:|--------------:|------------:|-------------:|--------:|
        | MSFT | Price-to-Earnings          |   36.4636 |       30.6062 |     29.3028 |          0.7 |      10 |
        | MSFT | EV-to-EBITDA               |   22.9332 |       20.9841 |     19.0334 |          0.6 |      10 |
        | MSFT | Price-to-Book              |   10.8105 |        7.3435 |      6.5553 |          0.7 |      10 |
        | MSFT | Price-to-Sales             |   13.1802 |        6.2949 |      4.5172 |          1   |      10 |
        | MSFT | Gross Margin               |    0.6882 |        0.6508 |      0.6211 |          0.5 |      10 |
        | MSFT | Operating Margin           |    0.4562 |        0.1875 |      0.2187 |          1   |      10 |
        | MSFT | Net Profit Margin          |    0.3615 |        0.1602 |      0.1816 |          1   |      10 |
        | MSFT | Return on Equity           |    0.3328 |        0.2406 |      0.3172 |          0.6 |      10 |
        | MSFT | Return on Invested Capital |    0.2576 |        0.1339 |      0.1691 |          0.8 |      10 |
        | MSFT | Revenue Growth             |    0.1493 |        0.0962 |      0.1108 |          0.8 |      10 |
        | MSFT | Debt-to-Equity             |    0.3266 |        0.22   |      0.9011 |          0.6 |      10 |
        | MSFT | Dividend Yield             |    0.0065 |        0.008  |      0.009  |          0.5 |      10 |
        """
        if self._peer_function is None:
            raise InvalidArgumentError(
                "The peer data comes from the Toolkit. Please use this method from a Toolkit "
                "(toolkit.models), or pass peer_function when creating the Models class."
            )

        result = self._peer_function(peers)
        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )
