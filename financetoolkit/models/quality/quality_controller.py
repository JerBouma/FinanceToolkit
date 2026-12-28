"""Quality Models Module"""

__docformat__ = "google"

from typing import Literal

import numpy as np
import pandas as pd

from financetoolkit.helpers import (
    calendar_periods,
    check_trailing,
    slice_periods,
    trailing_sum,
)
from financetoolkit.models.quality import beneish_model, piotroski_model, quality_model
from financetoolkit.performance.performance_model import get_beta
from financetoolkit.utilities.dataframe_model import concat_frames, filter_shown_columns
from financetoolkit.utilities.error_model import (
    check_option,
    handle_errors,
    validate_window,
)
from financetoolkit.utilities.logger_model import get_logger
from financetoolkit.utilities.sources_model import track_sources
from financetoolkit.utilities.statistics_model import shift_periods
from financetoolkit.utilities.transform_model import transform_result

# ruff: noqa: E501

logger = get_logger()


@check_trailing
@filter_shown_columns
@track_sources
class QualityModels:
    """
    Quality and earnings manipulation scores.

    Piotroski, Beneish, Mohanram, Dechow, Montier, the magic formula, the quality score, the
    accruals ratio and the modified Jones discretionary accruals.
    """

    @handle_errors
    @transform_result
    def get_piotroski_score(
        self,
        trailing: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the Piotroski Score, a comprehensive financial assessment tool that helps investors and analysts
        evaluate a company's financial health and fundamental strength.

        The Piotroski Score, developed by Joseph Piotroski, rates a company's financial strength on nine
        fundamental criteria. Each criterion scores 0 or 1 and the score is their sum, so the maximum of 9
        indicates the highest financial strength and the minimum of 0 suggests potential financial weaknesses.

        Piotroski designed the F-Score to separate winners from losers among value stocks (high
        book-to-market), where scores of 8 or 9 marked the strongest companies and scores of 0 or 1 the
        weakest. Because most criteria compare this year with last year, the score measures the direction
        of change rather than the level of financial strength, and a single strong year after a weak one can
        score highly.

        The nine criteria fall into three groups, each earning a point when the condition holds:

        1. Profitability:
            - Return on Assets (ROA) Criteria: a positive net income on the assets at the start of the year.
            - Operating Cash Flow Criteria: a positive cash flow from operations.
            - Change in ROA Criteria: a higher return on assets than a year earlier.
            - Accruals Criteria: an operating cash flow above the net income, so the earnings are backed by cash.

        2. Leverage, Liquidity and Source of Funds:
            - Change in Leverage Criteria: a lower ratio of long-term debt to assets than a year earlier.
            - Change in Current Ratio Criteria: a higher current ratio than a year earlier.
            - Number of Shares Criteria: no new common shares issued in the year.

        3. Operating Efficiency:
            - Gross Margin Criteria: a higher gross margin than a year earlier.
            - Asset Turnover Ratio Criteria: a higher asset turnover than a year earlier.

        Following Piotroski (2000), the Return on Assets (ROA) and the Asset Turnover divide the Net Income and the
        Revenue by the total assets at the beginning of the period, as does the accruals signal with the Operating Cash
        Flow, while the Leverage divides the Long Term Debt by the average of the beginning and ending total assets. The
        Current Ratio is the Total Current Assets over the Total Current Liabilities and the Gross Margin the Revenue less
        the Cost of Goods Sold, as a share of the Revenue.

        The formula for the Piotroski Score is as follows:

        - Piotroski Score = Profitability + Leverage and Liquidity + Operating Efficiency
        - Return on Assets Criteria = 1 if ROA > 0
        - Operating Cashflow Criteria = 1 if Operating Cash Flow > 0
        - Change in Return on Assets Criteria = 1 if ROA > ROA(t-1)
        - Accruals Criteria = 1 if Operating Cash Flow / Beginning Total Assets > ROA
        - Change in Leverage Criteria = 1 if Leverage < Leverage(t-1)
        - Change in Current Ratio Criteria = 1 if Current Ratio > Current Ratio(t-1)
        - Number of Shares Criteria = 1 if Common Stock Issued <= 0
        - Gross Margin Criteria = 1 if Gross Margin > Gross Margin(t-1)
        - Asset Turnover Criteria = 1 if Asset Turnover > Asset Turnover(t-1)

        Where (t-1) is the same period a year earlier and Beginning Total Assets are the total assets at the end of the
        previous period. Every criterion is 1 when the condition of its line holds and 0 otherwise. Profitability,
        Leverage and Liquidity (with the source of funds) and Operating Efficiency are the points of the three groups
        above, so the score is the sum of the nine criteria.

        A firm that issues shares each year scores lower on the share issuance criterion, so compare scores within
        a sector.

        Also known as: Piotroski F-score, financial strength, quality score.

        For more information, see the following paper:

        - Piotroski, J.D. (2000). "Value Investing: The Use of Historical Financial Statement Information
          to Separate Winners from Losers." Journal of Accounting Research, 38(Supplement), 1-41.

        Args:
            trailing (int | None, optional): The trailing period to use for the calculation. The window
                counts calendar periods, so a period without a report makes it NaN. Defaults to None, which
                is 4 on quarterly data (a trailing twelve months), as the score was estimated on yearly
                statements.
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
            pd.DataFrame: DataFrame containing the Piotroski F-Score and its components.

        Periods for which the financial statements have not been reported yet are returned as NaN
        rather than being scored zero across the board.

        Notes:
        - (t-1) is the previous column on yearly data and four quarters back on quarterly data, so
          quarterly comparisons are year over year. Beginning Total Assets are taken trailing periods
          back when trailing is set, one year earlier with four trailing quarters.
        - With trailing, the flows (net income, operating cash flow, revenue, cost of goods sold and
          common stock issued) are summed over the trailing periods, while the balance sheet items
          (total assets, long term debt, current assets and current liabilities) are taken at the end
          of each period.
        - With a currency on the Toolkit, the income and cash flow statement are converted at the
          average rate of each fiscal period and the balance sheet at its closing rate, so a criterion
          that divides a flow by assets (the return on assets, the accruals and the asset turnover)
          moves with the exchange rate as well and can differ from the score in the reporting
          currency. The score compares a company with itself, so the Toolkit without a currency and
          with `convert_currency`=False gives it on the statements as reported.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["F", "GM", "TSLA"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_piotroski_score().xs("Piotroski Score", level=1)
        ```

        Which returns:

        |      |   2022 |   2023 |   2024 |   2025 |
        |:-----|-------:|-------:|-------:|-------:|
        | F    |      5 |      6 |      6 |      3 |
        | GM   |      6 |      6 |      7 |      5 |
        | TSLA |      8 |      3 |      4 |      5 |
        """
        # The score was estimated on yearly statements, so quarterly data is summed into a
        # year (a trailing twelve months) unless a trailing period is given.
        if trailing is None and self._quarterly:
            trailing = 4
        piotroski_score = {}

        # Every change-based criterion compares with the same period a year earlier: the previous column on yearly data and four quarters back on quarterly data, so seasonality does not drive the signal.  # noqa: E501
        comparison_lag = 4 if self._quarterly else 1

        net_income = trailing_sum(
            self._income_statement.loc[:, "Net Income", :], trailing
        )
        operating_cashflow = trailing_sum(
            self._cash_flow_statement.loc[:, "Operating Cash Flow", :], trailing
        )
        revenue = trailing_sum(self._income_statement.loc[:, "Revenue", :], trailing)
        cost_of_goods_sold = trailing_sum(
            self._income_statement.loc[:, "Cost of Goods Sold", :], trailing
        )
        common_stock_issued = trailing_sum(
            self._cash_flow_statement.loc[:, "Common Stock Issued", :], trailing
        )
        # Piotroski (2000) takes the balance sheet items at the fiscal period end, so they stay point in time while the flows above cover the trailing window.  # noqa: E501
        total_assets = self._balance_sheet_statement.loc[:, "Total Assets", :]
        long_term_debt = self._balance_sheet_statement.loc[:, "Long Term Debt", :]
        current_assets = self._balance_sheet_statement.loc[:, "Total Current Assets", :]
        current_liabilities = self._balance_sheet_statement.loc[
            :, "Total Current Liabilities", :
        ]

        # Piotroski (2000) scales ROA, CFO, accruals and asset turnover by the total assets at the beginning of the window the flows cover (the previous period's closing balance, or that of `trailing` periods back, one year earlier with trailing=4 on quarterly data) and the leverage signal by the average of that beginning and the ending balance.  # noqa: E501
        beginning_total_assets = shift_periods(total_assets, trailing or 1)
        average_total_assets = (beginning_total_assets + total_assets) / 2

        piotroski_score["Return on Assets Criteria"] = (
            piotroski_model.get_return_on_assets_criteria(
                net_income=net_income,
                beginning_total_assets=beginning_total_assets,
            )
        )

        piotroski_score["Operating Cashflow Criteria"] = (
            piotroski_model.get_operating_cashflow_criteria(
                operating_cashflow=operating_cashflow,
            )
        )

        piotroski_score["Change in Return on Assets Criteria"] = (
            piotroski_model.get_change_in_return_on_asset_criteria(
                net_income=net_income,
                beginning_total_assets=beginning_total_assets,
                lag=comparison_lag,
            )
        )

        # Piotroski scales both the Return on Assets and the Cash Flow from Operations by the same asset base, which is what makes this signal reduce to the sign of accruals  # noqa: E501
        piotroski_score["Accruals Criteria"] = piotroski_model.get_accruals_criteria(
            net_income=net_income,
            operating_cashflow=operating_cashflow,
            beginning_total_assets=beginning_total_assets,
        )

        piotroski_score["Change in Leverage Criteria"] = (
            piotroski_model.get_change_in_leverage_criteria(
                long_term_debt=long_term_debt,
                average_total_assets=average_total_assets,
                lag=comparison_lag,
            )
        )

        piotroski_score["Change in Current Ratio Criteria"] = (
            piotroski_model.get_change_in_current_ratio_criteria(
                current_assets=current_assets,
                current_liabilities=current_liabilities,
                lag=comparison_lag,
            )
        )

        piotroski_score["Number of Shares Criteria"] = (
            piotroski_model.get_number_of_shares_criteria(
                common_stock_issued=common_stock_issued,
            )
        )

        piotroski_score["Gross Margin Criteria"] = (
            piotroski_model.get_gross_margin_criteria(
                revenue=revenue,
                cost_of_goods_sold=cost_of_goods_sold,
                lag=comparison_lag,
            )
        )

        piotroski_score["Asset Turnover Criteria"] = (
            piotroski_model.get_asset_turnover_ratio_criteria(
                sales=revenue,
                beginning_total_assets=beginning_total_assets,
                lag=comparison_lag,
            )
        )

        piotroski_score["Piotroski Score"] = piotroski_model.get_piotroski_score(
            piotroski_score["Return on Assets Criteria"],
            piotroski_score["Operating Cashflow Criteria"],
            piotroski_score["Change in Return on Assets Criteria"],
            piotroski_score["Accruals Criteria"],
            piotroski_score["Change in Leverage Criteria"],
            piotroski_score["Change in Current Ratio Criteria"],
            piotroski_score["Number of Shares Criteria"],
            piotroski_score["Gross Margin Criteria"],
            piotroski_score["Asset Turnover Criteria"],
        )

        piotroski_results = (
            concat_frames(piotroski_score)
            .swaplevel(0, 1)
            .reindex(self._tickers, level=0)
        )

        # Every criterion is a boolean comparison, so a period for which the statements have not been reported yet compares NaN against a number, evaluates to False and scores a perfect zero — the worst possible F-Score — rather than being reported as missing. Mask those periods out; must cover every field feeding any of the nine criteria, not just ROA/CFO/accruals.  # noqa: E501
        reported = (
            total_assets.notna()
            & beginning_total_assets.notna()
            & net_income.notna()
            & operating_cashflow.notna()
            & long_term_debt.notna()
            & current_assets.notna()
            & current_liabilities.notna()
            & revenue.notna()
            & cost_of_goods_sold.notna()
            & common_stock_issued.notna()
        )

        piotroski_results = piotroski_results.astype(float).where(
            piotroski_model.get_reported_mask(
                reported, comparison_lag, piotroski_results
            )
        )

        # Keep only the periods with a score for at least one ticker. The beginning total assets make the first period (or `trailing` periods) incomplete and the change-based criteria need the period a year earlier complete as well, so a period with only the level criteria is dropped rather than reported without a score.  # noqa: E501
        piotroski_results = piotroski_results.loc[
            :, piotroski_results.xs("Piotroski Score", level=1).notna().any()
        ]

        # The F-Score is a count of satisfied criteria, so report it as such whenever every remaining period is fully reported and the float cast above is no longer needed  # noqa: E501
        if not piotroski_results.isna().to_numpy().any():
            piotroski_results = piotroski_results.astype(int)

        return slice_periods(piotroski_results, self._start_date, self._end_date)

    @handle_errors
    def get_beneish_m_score(
        self,
        method: str = "eight",
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        trailing: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        The Beneish M-Score shows how likely it is that a company has manipulated its earnings.

        The Beneish M-Score separates companies that manipulated their earnings from those that did not, using
        their financial statements alone. Messod Beneish compared companies known to have manipulated their earnings,
        most of them through enforcement actions of the SEC, with other companies of the same industries, and
        found that the manipulators had receivables growing faster than their sales, worsening gross margins, more
        of their assets in costs carried forward, fast sales growth and large accruals.

        Each of those signals is an index that compares a ratio with its value a year earlier, so an index of 1
        means no change, and a probit model weighs the indices into one score: the higher the score, the more the
        company looks like the manipulators.

        Fast-growing companies are flagged more often because sales growth itself raises the score, and the model was
        estimated without financial companies and is not suited to banks and insurers, so a score above the
        threshold is a prompt to read the accounts, not a finding.

        A warning names the banks, insurers, brokers and lenders among the tickers: those whose company profile
        puts them in such an industry, or that report no cost of goods sold in most periods.

        The Eight-Variable Beneish M-Score is the model of Beneish (1999), which weighs eight indices: the five
        of the five-variable model and the indices of the overhead costs, the leverage and the total accruals.

        The formula for the Eight-Variable Beneish M-Score starts from the eight indices, each comparing a ratio with
        its value of the same period a year earlier (t-1): the Days Sales in Receivables Index DSRI, the Gross Margin
        Index GMI, the Asset Quality Index AQI, the Sales Growth Index SGI, the Depreciation Index DEPI, the SG&A
        Expenses Index SGAI (selling, general and administrative expenses), the Leverage Index LVGI and the Total
        Accruals to Total Assets TATA, with PPE the property, plant and equipment:

        - Receivables to Sales = Net Receivables / Revenue
        - DSRI = Receivables to Sales / Receivables to Sales(t-1)
        - Gross Margin = (Revenue - Cost of Goods Sold) / Revenue
        - GMI = Gross Margin(t-1) / Gross Margin
        - Asset Quality = 1 - (Total Current Assets + PPE) / Total Assets
        - AQI = Asset Quality / Asset Quality(t-1)
        - SGI = Revenue / Revenue(t-1)
        - Depreciation Rate = Depreciation and Amortization / (Depreciation and Amortization + PPE)
        - DEPI = Depreciation Rate(t-1) / Depreciation Rate
        - SGA to Sales = SGA Expenses / Revenue
        - SGAI = SGA to Sales / SGA to Sales(t-1)
        - Leverage = (Total Current Liabilities + Long Term Debt) / Total Assets
        - LVGI = Leverage / Leverage(t-1)
        - TATA = (Net Income - Operating Cash Flow) / Total Assets

        The probit model of Beneish (1999) weighs them into the M-Score:

        - M Score = -4.84 + 0.92 * DSRI + 0.528 * GMI + 0.404 * AQI + 0.892 * SGI + 0.115 * DEPI - 0.172 * SGAI +
          4.679 * TATA - 0.327 * LVGI

        A score above -1.78 suggests that the company is likely to be an earnings manipulator, and a score below it
        that it is unlikely to be one (Beneish, 1999).

        The Five-Variable Beneish M-Score is the model of Beneish (1997), which weighs only the five indices of the
        receivables, the gross margin, the asset quality, the sales growth and the depreciation, and leaves out the
        overhead costs, the leverage and the total accruals.

        The formula for the Five-Variable Beneish M-Score starts from the five indices, each comparing a ratio with
        its value of the same period a year earlier (t-1): the Days Sales in Receivables Index DSRI, the Gross Margin
        Index GMI, the Asset Quality Index AQI, the Sales Growth Index SGI and the Depreciation Index DEPI, with PPE
        the property, plant and equipment:

        - Receivables to Sales = Net Receivables / Revenue
        - DSRI = Receivables to Sales / Receivables to Sales(t-1)
        - Gross Margin = (Revenue - Cost of Goods Sold) / Revenue
        - GMI = Gross Margin(t-1) / Gross Margin
        - Asset Quality = 1 - (Total Current Assets + PPE) / Total Assets
        - AQI = Asset Quality / Asset Quality(t-1)
        - SGI = Revenue / Revenue(t-1)
        - Depreciation Rate = Depreciation and Amortization / (Depreciation and Amortization + PPE)
        - DEPI = Depreciation Rate(t-1) / Depreciation Rate

        The model of Beneish (1997) weighs them into the M-Score:

        - M Score = -6.065 + 0.823 * DSRI + 0.906 * GMI + 0.593 * AQI + 0.717 * SGI + 0.107 * DEPI

        The -1.78 threshold belongs to the eight-variable model and does not carry over, as the constant and the
        weights differ; -2.22 is the threshold commonly used with the five-variable model.

        Also known as:
        - Eight-Variable Beneish M-Score: Beneish M-Score, M-Score, earnings manipulation score
        - Five-Variable Beneish M-Score: five-factor M-Score, Beneish (1997) model

        Args:
            method (str, optional): The variant of the M-Score. Options are: "eight" (Eight-Variable Beneish
                M-Score, Beneish, 1999) or "five" (Five-Variable Beneish M-Score, Beneish, 1997, which returns its
                five indices and score). Defaults to "eight".
            rounding (int, optional): The number of decimals to round the results to. Defaults to None.
            growth (bool, optional): Whether to calculate the growth of the values. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            trailing (int | None, optional): The trailing period to use for the calculation. The window
                counts calendar periods, so a period without a report makes it NaN. Defaults to None, which
                is 4 on quarterly data (a trailing twelve months), as the score was estimated on yearly
                statements.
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
            pd.DataFrame: DataFrame containing the Beneish M-Score and its components.

        Notes:
        - A M-Score greater than -1.78 suggests that the company is likely to be an earnings
        manipulator. A M-Score lower than -1.78 suggests the company is unlikely to be a manipulator.
        - As with the Altman Z-Score and Piotroski F-Score, this is a probabilistic, not a
        definitive, indicator and should be combined with further fundamental analysis.
        - Every index compares the current period with the same period a year earlier, so the first
        year of the results (one period on yearly data, four on quarterly data) has no M-Score.
        - Total Accruals are Net Income minus Cash Flow from Operations, the cash flow form of
        Beneish, Lee and Nichols (2013), rather than the balance sheet form of Beneish (1999).
        - The Depreciation Index uses Depreciation and Amortization, since statements report the two
        as one line, where Beneish (1999) uses depreciation alone.
        - With `trailing`, the flows are summed over the trailing periods, while the balance sheet
        items are taken at the end of each period.

        References:
        - Five-Variable Beneish M-Score: Beneish, Messod D. "Detecting GAAP Violation: Implications for Assessing
        Earnings Management among Firms with Extreme Financial Performance." Journal of Accounting and Public
        Policy, Vol. 16, No. 3, 1997, pp. 271-309.
        - Eight-Variable Beneish M-Score: Beneish, Messod D. "The Detection of Earnings Manipulation." Financial
        Analysts Journal, Vol. 55, No. 5, 1999, pp. 24-36.
        - Eight-Variable Beneish M-Score: Beneish, Messod D., Charles M. C. Lee, and D. Craig Nichols. "Earnings
        Manipulation and Expected Returns." Financial Analysts Journal, Vol. 69, No. 2, 2013, pp. 57-82.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["NFLX", "DIS", "CMCSA"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_beneish_m_score().xs("Beneish M-Score", level=1)
        ```

        Which returns:

        |       |    2021 |    2022 |    2023 |    2024 |    2025 |
        |:------|--------:|--------:|--------:|--------:|--------:|
        | CMCSA | -2.6609 | -2.8625 | -2.661  | -2.6852 | -2.734  |
        | DIS   | -2.5143 | -2.5357 | -2.6392 | -2.6963 | -2.595  |
        | NFLX  | -1.6697 | -1.3345 | -2.5628 | -2.3319 | -2.1611 |
        """
        method = method.lower()
        check_option("method", method, ("eight", "five"))
        # The score was estimated on yearly statements, so quarterly data is summed into a
        # year (a trailing twelve months) unless a trailing period is given.
        if trailing is None and self._quarterly:
            trailing = 4
        beneish_m_score = {}

        # Every index compares with the same period a year earlier: the previous column on yearly data and four quarters back on quarterly data, so seasonality does not drive the score.  # noqa: E501
        comparison_lag = 4 if self._quarterly else 1

        # Beneish (1999) takes the balance sheet items at the fiscal period end, so they stay point in time while the flows cover the trailing window.  # noqa: E501
        net_receivables = self._balance_sheet_statement.loc[:, "Net Receivables", :]
        revenue = trailing_sum(self._income_statement.loc[:, "Revenue", :], trailing)
        cost_of_goods_sold = trailing_sum(
            self._income_statement.loc[:, "Cost of Goods Sold", :], trailing
        )
        total_current_assets = self._balance_sheet_statement.loc[
            :, "Total Current Assets", :
        ]
        property_plant_and_equipment = self._balance_sheet_statement.loc[
            :, "Property, Plant and Equipment", :
        ]
        total_assets = self._balance_sheet_statement.loc[:, "Total Assets", :]
        depreciation_and_amortization = trailing_sum(
            self._income_statement.loc[:, "Depreciation and Amortization", :], trailing
        )
        selling_general_and_administrative_expenses = trailing_sum(
            self._income_statement.loc[
                :, "Selling, General and Administrative Expenses", :
            ],
            trailing,
        )
        total_current_liabilities = self._balance_sheet_statement.loc[
            :, "Total Current Liabilities", :
        ]
        long_term_debt = self._balance_sheet_statement.loc[:, "Long Term Debt", :]
        net_income = trailing_sum(
            self._income_statement.loc[:, "Net Income", :], trailing
        )
        cash_flow_from_operations = trailing_sum(
            self._cash_flow_statement.loc[:, "Operating Cash Flow", :], trailing
        )

        beneish_m_score["Days Sales in Receivables Index"] = (
            beneish_model.get_days_sales_in_receivables_index(
                net_receivables=net_receivables,
                revenue=revenue,
                lag=comparison_lag,
            )
        )

        beneish_m_score["Gross Margin Index"] = beneish_model.get_gross_margin_index(
            revenue=revenue,
            cost_of_goods_sold=cost_of_goods_sold,
            lag=comparison_lag,
        )

        beneish_m_score["Asset Quality Index"] = beneish_model.get_asset_quality_index(
            total_current_assets=total_current_assets,
            property_plant_and_equipment=property_plant_and_equipment,
            total_assets=total_assets,
            lag=comparison_lag,
        )

        beneish_m_score["Sales Growth Index"] = beneish_model.get_sales_growth_index(
            revenue=revenue,
            lag=comparison_lag,
        )

        beneish_m_score["Depreciation Index"] = beneish_model.get_depreciation_index(
            depreciation_and_amortization=depreciation_and_amortization,
            property_plant_and_equipment=property_plant_and_equipment,
            lag=comparison_lag,
        )

        beneish_m_score["SGA Expenses Index"] = (
            beneish_model.get_selling_general_and_administrative_expenses_index(
                selling_general_and_administrative_expenses=(
                    selling_general_and_administrative_expenses
                ),
                revenue=revenue,
                lag=comparison_lag,
            )
        )

        beneish_m_score["Leverage Index"] = beneish_model.get_leverage_index(
            total_current_liabilities=total_current_liabilities,
            long_term_debt=long_term_debt,
            total_assets=total_assets,
            lag=comparison_lag,
        )

        beneish_m_score["Total Accruals to Total Assets"] = (
            beneish_model.get_total_accruals_to_total_assets(
                net_income=net_income,
                cash_flow_from_operations=cash_flow_from_operations,
                total_assets=total_assets,
            )
        )

        if method == "five":
            five_variables = {
                name: beneish_m_score[name]
                for name in [
                    "Days Sales in Receivables Index",
                    "Gross Margin Index",
                    "Asset Quality Index",
                    "Sales Growth Index",
                    "Depreciation Index",
                ]
            }
            five_variables["Beneish M-Score"] = (
                beneish_model.get_beneish_five_variable_m_score(
                    days_sales_in_receivables_index=five_variables[
                        "Days Sales in Receivables Index"
                    ],
                    gross_margin_index=five_variables["Gross Margin Index"],
                    asset_quality_index=five_variables["Asset Quality Index"],
                    sales_growth_index=five_variables["Sales Growth Index"],
                    depreciation_index=five_variables["Depreciation Index"],
                )
            )
            return self._finalize_components(
                five_variables,
                rounding,
                growth,
                lag,
                standardize,
                transform=transform,
            )

        beneish_m_score["Beneish M-Score"] = beneish_model.get_beneish_m_score(
            days_sales_in_receivables_index=beneish_m_score[
                "Days Sales in Receivables Index"
            ],
            gross_margin_index=beneish_m_score["Gross Margin Index"],
            asset_quality_index=beneish_m_score["Asset Quality Index"],
            sales_growth_index=beneish_m_score["Sales Growth Index"],
            depreciation_index=beneish_m_score["Depreciation Index"],
            selling_general_and_administrative_expenses_index=beneish_m_score[
                "SGA Expenses Index"
            ],
            leverage_index=beneish_m_score["Leverage Index"],
            total_accruals_to_total_assets=beneish_m_score[
                "Total Accruals to Total Assets"
            ],
        )

        self._warn_financial_companies("Beneish M-Score")

        return self._finalize_components(
            beneish_m_score,
            rounding,
            growth,
            lag,
            standardize,
            transform=transform,
        )

    def _score_inputs(self, trailing: int | None) -> dict[str, pd.DataFrame]:
        """
        The statement rows the quality and manipulation scores use, per ticker. With
        `trailing`, the flows are summed over that many periods (4 quarters give a trailing
        twelve months) while the balance sheet items stay as reported at the period end, so
        that compared `trailing` periods back they give the change over the year and the
        assets at its start, as in the yearly statements the scores were estimated on.
        """

        def flow(statement: pd.DataFrame, row: str) -> pd.DataFrame:
            return trailing_sum(self._rows(statement, row), trailing)

        balance_rows = [
            "Total Assets",
            "Total Current Assets",
            "Total Current Liabilities",
            "Total Liabilities",
            "Cash and Short Term Investments",
            "Cash and Cash Equivalents",
            "Short Term Investments",
            "Long Term Investments",
            "Short Term Debt",
            "Long Term Debt",
            "Preferred Stock",
            "Accounts Receivable",
            "Inventory",
            "Property, Plant and Equipment",
            "Gross Property, Plant and Equipment",
            "Other Current Assets",
            "Tax Payables",
            "Total Debt",
            "Minority Interest",
        ]
        income_rows = [
            "Revenue",
            "Cost of Goods Sold",
            "Operating Income",
            "Net Income",
            "Research and Development Expenses",
            "Selling and Marketing Expenses",
            "Depreciation and Amortization",
        ]
        cash_rows = [
            "Operating Cash Flow",
            "Capital Expenditure",
            "Cash Flow from Investing",
            "Long Term Debt Issued",
            "Gross Long Term Debt Issued",
            "Common Stock Issued",
        ]
        inputs = {
            row: self._rows(self._balance_sheet_statement, row) for row in balance_rows
        }
        inputs.update({row: flow(self._income_statement, row) for row in income_rows})
        inputs.update({row: flow(self._cash_flow_statement, row) for row in cash_rows})
        return inputs

    @handle_errors
    @transform_result
    def get_magic_formula(
        self,
        diluted: bool = True,
        trailing: int | None = None,
        rounding: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate Joel Greenblatt's Magic Formula ranking, which shows the good businesses at a
        low price.

        Joel Greenblatt's Magic Formula looks for good businesses at a low price. Companies are ranked on two
        measures and the ranks are added: the Earnings Yield shows how cheap the company is and the Return on
        Capital how good the business is, so the lowest total combines a good business with a low price. It
        answers a stock picker's question in one number: which of these companies offers the most operating
        profit per unit of price while earning the most on the capital it needs? Greenblatt (2006) applies it to a
        broad universe of listed companies, leaves out utilities and financial companies, and buys the best
        ranked ones in a portfolio held for a year.

        The formula for the Magic Formula is as follows:

        - Earnings Yield = EBIT / Enterprise Value
        - Return on Capital = EBIT / (Net Working Capital + Net Fixed Assets)
        - Magic Formula Rank = Rank(Earnings Yield Rank + Return on Capital Rank)

        Where EBIT is the reported Operating Income (summed over the trailing four quarters on quarterly data),
        Enterprise Value the market capitalization (the share price at the end of the period times the
        weighted average shares) plus the Total Debt, Minority Interest and Preferred Stock minus the Cash and
        Cash Equivalents, Net Working Capital the current assets without the cash minus the current liabilities
        without the short-term debt, Net Fixed Assets the net Property, Plant and Equipment, and Rank the rank
        across the Toolkit's tickers in each period, 1 for the highest Earnings Yield or Return on Capital and 1
        for the lowest sum of the two ranks. Leaving the cash and the debt out of the capital makes the return on
        capital measure the operating business, independent of how it is financed, and taking the EBIT over the
        enterprise value makes the earnings yield compare companies with different debt fairly.

        A rank of 1 is the most attractive company of the group on both counts together; a company can reach
        the top by being very cheap with an average business or excellent at an average price. As the ranks are
        relative, they say nothing about whether the group as a whole is cheap, and they change when tickers are
        added or removed, so the universe passed to the Toolkit is the choice that matters most. Look at the
        earnings yield and the return on capital themselves, and at their history, next to the ranks.

        The return on capital leaves out goodwill and other intangible assets, so a company that grew through
        acquisitions shows a high return on the tangible capital without having earned it on what it paid, and a
        company whose capital is in brands, software or research, expensed under IAS 38 rather than capitalized,
        shows a return far above that of a manufacturer. A company with little or negative capital, such as one
        whose suppliers fund its working capital, has no meaningful return on capital and gets none. The EBIT of
        a single year can be lifted by a cyclical peak or by one-off items, which makes a cyclical company look
        cheapest just before its profits fall. Banks and insurers have no operating income or working capital in
        this sense, which is why Greenblatt leaves them out.

        A warning names the banks, insurers, brokers and lenders among the tickers: those whose company profile
        puts them in such an industry, or that report no cost of goods sold in most periods.

        For more information, see the following sources:

        - Greenblatt, J. (2006). "The Little Book That Beats the Market." Wiley.
        - IFRS Foundation, IAS 38 Intangible Assets:
          https://www.ifrs.org/issued-standards/list-of-standards/ias-38-intangible-assets/

        Also known as: Greenblatt formula, earnings yield and return on capital ranking.

        Args:
            diluted (bool, optional): Whether to use the diluted share count for the market
                capitalization. Defaults to True.
            trailing (int | None, optional): Sum the operating income over this many periods
                (e.g. 4 quarters, a trailing twelve months). The enterprise value and the
                capital are taken at the period end. The window counts calendar periods, so a
                period without a report makes it NaN. Defaults to None, which is 4 for
                quarterly data (a year of operating income) and 1 otherwise.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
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
            pd.DataFrame: Per ticker and period the Earnings Yield, Return on Capital, their
            ranks and the Magic Formula Rank (1 is the most attractive).

        Notes:
        - The ranking is across the Toolkit's tickers, so pass the universe to choose from.
        - With quarterly data and the default trailing twelve months, the first ranks are in
          the fourth quarter of statements. When the statements cover fewer periods, the
          result is empty and a warning names the number of periods needed; set an earlier
          `start_date` to obtain the ranks.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "GOOGL", "META", "INTC"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_magic_formula().xs("Magic Formula Rank", level=1)
        ```

        Which returns:

        |       |   2021 |   2022 |   2023 |   2024 |   2025 |
        |:------|-------:|-------:|-------:|-------:|-------:|
        | AAPL  |      1 |      1 |      1 |      1 |      1 |
        | GOOGL |      4 |      2 |      2 |      1 |      4 |
        | INTC  |      3 |      5 |      5 |      5 |      5 |
        | META  |      1 |      2 |      2 |      3 |      2 |
        | MSFT  |      4 |      4 |      4 |      3 |      2 |
        """
        # The scores were estimated on yearly statements, so quarterly data is summed into a
        # year (a trailing twelve months) unless a trailing period is given.
        if trailing is None and self._quarterly:
            trailing = 4
        inputs = self._score_inputs(trailing)
        shares = self._rows(
            self._income_statement,
            "Weighted Average Shares Diluted" if diluted else "Weighted Average Shares",
        )
        market_cap = self._period_prices() * shares
        enterprise_value = (
            market_cap
            + inputs["Total Debt"].fillna(0)
            + inputs["Minority Interest"].fillna(0)
            + inputs["Preferred Stock"].fillna(0)
            - inputs["Cash and Cash Equivalents"].fillna(0)
        )
        net_working_capital = (
            inputs["Total Current Assets"] - inputs["Cash and Cash Equivalents"]
        ) - (inputs["Total Current Liabilities"] - inputs["Short Term Debt"].fillna(0))

        results = quality_model.get_magic_formula(
            operating_income=inputs["Operating Income"].reindex(self._peer_tickers),
            enterprise_value=enterprise_value.reindex(self._peer_tickers),
            net_working_capital=net_working_capital.reindex(self._peer_tickers),
            net_fixed_assets=inputs["Property, Plant and Equipment"].reindex(
                self._peer_tickers
            ),
        )

        self._warn_financial_companies("Magic Formula")

        # The ranks need the operating income of a full trailing sum, so the periods before
        # the first one are left out (and the result is empty, with a warning, without one).
        return self._finish_score(
            results,
            rounding,
            first_columns=(trailing - 1) if trailing else 0,
            name="The Magic Formula",
        )

    @handle_errors
    @transform_result
    def get_mohanram_g_score(
        self,
        variance_periods: int = 5,
        trailing: int | None = None,
        rounding: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate Partha Mohanram's G-Score, which separates winners from losers among growth
        companies.

        Partha Mohanram's G-Score separates winners from losers among growth companies. It is a score from 0
        to 8 for companies with a low book-to-market ratio, where value measures such as the Piotroski F-Score
        say little.

        Each signal is 1 when the company does better than the median of its peers, the
        Toolkit's tickers:

        - Profitability: return on assets (G1) and cash flow return on assets (G2) above
          the median, and cash flow above net income (G3).
        - Naive extrapolation: a lower than median variance of the return on assets (G4)
          and of revenue growth (G5).
        - Accounting conservatism: research and development (G6), capital expenditure (G7)
          and advertising (G8, selling and marketing expenses) relative to assets above the
          median, as these investments depress current earnings.

        As in the paper, the return on assets, the cash flow return on assets and the three
        intensities are scaled by the total assets at the start of the year, and the variances
        are taken over the past five years with at least three available.

        A higher G-Score means more of the eight signals are met, which Mohanram (2005) built to separate winners from
        losers among low book-to-market (growth) stocks. Each signal is relative to the median of the tickers given, so
        the score changes when the group does, and two scores are comparable only within the same group and period.

        For more information, see the following paper:

        - Mohanram, P.S. (2005). "Separating Winners from Losers among Low Book-to-Market
          Stocks using Financial Statement Analysis." Review of Accounting Studies, 10,
          133-170.

        Also known as: G-Score, growth stock score.

        Args:
            variance_periods (int, optional): The number of yearly values (at least 2) the
                variances of G4 (return on assets) and G5 (revenue growth) are calculated over,
                of which at least three (or all, when fewer are asked for) must be available. With
                `trailing` the values are `trailing` periods apart (one a year with 4
                quarters); without it, one per period. Defaults to 5, the five years of the
                paper.
            trailing (int | None, optional): Sum the flows over this many periods (e.g. 4
                quarters, a trailing twelve months) and compare with the values `trailing`
                periods back, so that with quarterly data every change is year over year.
                Balance sheet items are taken at the period end. The window counts calendar
                periods, so a period without a report makes it NaN. Defaults to None, which
                is 4 for quarterly data (a year) and 1 otherwise; pass 1 for quarterly data
                to compare quarter over quarter.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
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
            pd.DataFrame: Per ticker and period the eight signals and the G-Score.

        Notes:
        - A signal that cannot be calculated for a company (a missing item, or too short a
          history) scores 0.
        - The paper compares with industry medians; here the medians are those of the
          tickers given, so pass a peer group of the same industry.
        - The variances need three yearly values and revenue growth needs the year before
          the first, so the first G-Score is in the fourth year of statements (with
          quarterly data, the sixteenth quarter). A company with a shorter history than its
          peers scores 0 on G4 and G5. When the statements cover fewer periods than that,
          the result is empty and a warning names the number of periods needed; set an
          earlier `start_date` to obtain the score.
        - The variances are of yearly values, as in the paper (Tables 2 to 4: the variance of
          the return on assets and of the annual sales growth over the past three to five
          years), also with quarterly data, where the values are trailing years a year apart.
        - Net Income stands in for the net income before extraordinary items of the paper, as
          the statements do not report extraordinary items separately.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "GOOGL", "META", "NVDA", "ADBE"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_mohanram_g_score().xs("G-Score", level=1)
        ```

        Which returns:

        |       |   2023 |   2024 |   2025 |
        |:------|-------:|-------:|-------:|
        | AAPL  |      4 |      4 |      2 |
        | ADBE  |      5 |      5 |      5 |
        | GOOGL |      4 |      4 |      6 |
        | META  |      6 |      5 |      4 |
        | MSFT  |      4 |      5 |      3 |
        | NVDA  |      3 |      3 |        |
        """
        # A variance needs two values at least.
        validate_window("variance_periods", variance_periods, 2)

        # The scores were estimated on yearly statements, so quarterly data is summed into a
        # year (a trailing twelve months) unless a trailing period is given.
        if trailing is None and self._quarterly:
            trailing = 4
        inputs = {
            name: frame.reindex(self._peer_tickers)
            for name, frame in self._score_inputs(trailing).items()
        }
        lag = trailing or 1
        results = quality_model.get_mohanram_g_score(
            net_income=inputs["Net Income"],
            operating_cash_flow=inputs["Operating Cash Flow"],
            total_assets=inputs["Total Assets"],
            revenue=inputs["Revenue"],
            research_and_development=inputs["Research and Development Expenses"],
            capital_expenditure=inputs["Capital Expenditure"],
            selling_and_marketing=inputs["Selling and Marketing Expenses"],
            variance_periods=variance_periods,
            lag=lag,
        )
        # Signals that cannot be calculated score 0, so the periods in which the variance of
        # revenue growth is not available for any company (the first trailing sums, plus the
        # minimum number of growth rates a year apart) are left out instead of shown as 0.
        first_columns = (lag - 1 if trailing else 0) + lag * min(
            quality_model.MOHANRAM_MINIMUM_VARIANCE_PERIODS, variance_periods
        )
        return self._finish_score(
            results,
            rounding,
            first_columns=first_columns,
            name="The Mohanram G-Score",
        )

    @handle_errors
    @transform_result
    def get_dechow_f_score(
        self,
        trailing: int | None = None,
        rounding: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the Dechow F-Score, the probability that a company's financial statements are
        misstated relative to the average company.

        The Dechow F-Score expresses the probability that a company's financial statements are misstated
        relative to the average company. Dechow, Ge, Larson and Sloan (2011) estimated it on companies the SEC
        charged with misstating their earnings, and it combines:

        - Accrual quality: RSST accruals (the change in non-cash working capital,
          non-current operating assets and financial assets), the changes in receivables and
          inventory, and the share of soft assets (assets other than cash and short-term
          investments and net property, plant and equipment).
        - Performance: the change in cash sales and in return on assets.
        - Incentives: whether the company issued long-term debt or stock.

        The formula for the Dechow F-Score is as follows:

            - Predicted Value = -7.893 + 0.790 * RSST Accruals + 2.518 * Delta Receivables +
              1.191 * Delta Inventory + 1.979 * Soft Assets + 0.171 * Delta Cash Sales -
              0.932 * Delta ROA + 1.029 * Issuance
            - Probability = exp(Predicted Value) / (1 + exp(Predicted Value))
            - F Score = Probability / 0.0037

        Where $$Delta$$ is the change over the year (for the cash sales, the relative change), Issuance is 1 when
        the company issued long-term debt or stock and 0 otherwise. The F Score divides the probability by 0.0037,
        the unconditional probability of a misstatement in the sample.

        An F-Score of 1 is average risk; above 1 the risk is elevated, above 1.85
        substantial and above 2.45 high.

        For more information, see the following paper:

        - Dechow, P.M., Ge, W., Larson, C.R. and Sloan, R.G. (2011). "Predicting Material
          Accounting Misstatements." Contemporary Accounting Research, 28(1), 17-82.

        Also known as: F-Score (Dechow), misstatement score, earnings manipulation
        probability.

        Args:
            trailing (int | None, optional): Sum the flows over this many periods (e.g. 4
                quarters, a trailing twelve months) and compare with the values `trailing`
                periods back, so that with quarterly data every change is year over year.
                Balance sheet items are taken at the period end. The window counts calendar
                periods, so a period without a report makes it NaN. Defaults to None, which
                is 4 for quarterly data (a year) and 1 otherwise; pass 1 for quarterly data
                to compare quarter over quarter.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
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
            pd.DataFrame: Per ticker and period the seven inputs, the Predicted Value, the
            Probability of Misstatement and the F-Score.

        Notes:
        - The paper counts the gross issuance of long-term debt. Where the statements only
          report the net issuance (issuance minus repayments), as Financial Modeling Prep's
          do, a company that issued debt but repaid more counts as not issuing.
        - The model was estimated on yearly statements, so with quarterly data the flows
          are summed over the trailing twelve months by default.
        - The changes compare with the year before and the change in return on assets with
          the return a year back, so the first F-Score is in the third year of statements
          (with quarterly data and the default trailing twelve months, the ninth quarter).
          When the statements cover fewer periods, the result is empty and a warning names
          the number of periods needed; set an earlier `start_date` to obtain the score.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "SMCI"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_dechow_f_score().xs("F-Score", level=1)
        ```

        Which returns:

        |      |   2022 |   2023 |   2024 |   2025 |
        |:-----|-------:|-------:|-------:|-------:|
        | AAPL | 0.4226 | 0.3916 | 0.3913 | 0.3962 |
        | MSFT | 0.811  | 0.7759 | 1.018  | 0.8628 |
        | SMCI | 2.797  | 0.6471 | 6.128  | 0.8275 |
        """
        # The scores were estimated on yearly statements, so quarterly data is summed into a
        # year (a trailing twelve months) unless a trailing period is given.
        if trailing is None and self._quarterly:
            trailing = 4
        inputs = self._score_inputs(trailing)
        lag = trailing or 1
        results = quality_model.get_dechow_f_score(
            total_assets=inputs["Total Assets"],
            current_assets=inputs["Total Current Assets"],
            current_liabilities=inputs["Total Current Liabilities"],
            total_liabilities=inputs["Total Liabilities"],
            cash_and_short_term_investments=inputs["Cash and Short Term Investments"],
            short_term_investments=inputs["Short Term Investments"],
            long_term_investments=inputs["Long Term Investments"],
            short_term_debt=inputs["Short Term Debt"],
            long_term_debt=inputs["Long Term Debt"],
            preferred_stock=inputs["Preferred Stock"],
            accounts_receivable=inputs["Accounts Receivable"],
            inventory=inputs["Inventory"],
            property_plant_and_equipment=inputs["Property, Plant and Equipment"],
            revenue=inputs["Revenue"],
            net_income=inputs["Net Income"],
            debt_issued=inputs["Gross Long Term Debt Issued"].fillna(
                inputs["Long Term Debt Issued"]
            ),
            stock_issued=inputs["Common Stock Issued"],
            lag=lag,
        )
        # The change in return on assets compares with the return a year back, which uses
        # the assets of the year before that, so the first full score is two years in.
        first_columns = 2 * lag
        return self._finish_score(
            results,
            rounding,
            first_columns=first_columns,
            name="The Dechow F-Score",
        )

    @handle_errors
    @transform_result
    def get_montier_c_score(
        self,
        trailing: int | None = None,
        rounding: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate James Montier's C-Score, a count from 0 to 6 of warning signs that a company
        is "cooking the books".

        James Montier's C-Score counts the warning signs that a company is "cooking the books", from 0 to 6. It
        answers an investor's screening question: which companies show the accounting patterns that tend to come
        before earnings disappointments, so that their reported profits deserve a closer look? Montier (2008)
        picked six signs that are simple to check from the statements, each pointing at a way to bring profits
        forward or hide costs, and counts them with equal weight rather than estimating a model.

        The formula for the Montier C-Score compares every ratio with its value a year earlier, with a sign of
        1 when it moves in the suspicious direction and 0 otherwise:

        - Gap = Net Income - Operating Cash Flow
        - S_1 = 1 if Gap > Gap(t-1)
        - S_2 = 1 if Accounts Receivable / Revenue > Accounts Receivable(t-1) / Revenue(t-1)
        - S_3 = 1 if Inventory / Cost of Goods Sold > Inventory(t-1) / Cost of Goods Sold(t-1)
        - S_4 = 1 if Other Current Assets / Revenue > Other Current Assets(t-1) / Revenue(t-1)
        - S_5 = 1 if Depreciation / Fixed Assets < Depreciation(t-1) / Fixed Assets(t-1)
        - S_6 = 1 if Total Assets / Total Assets(t-1) - 1 > 0.10
        - C Score = S_1 + S_2 + S_3 + S_4 + S_5 + S_6

        Where Gap is the gap between the Net Income of the income statement and the Operating Cash Flow of the
        cash flow statement, $$S_1$$ to $$S_6$$ the six signs (the Net Income to Cash Flow Gap, Days Sales Outstanding,
        Days Sales of Inventory, Other Current Assets to Revenue, Depreciation to Fixed Assets and Total Asset
        Growth), Revenue and Cost of Goods Sold from the income statement, Depreciation the Depreciation and
        Amortization, Fixed Assets the gross Property, Plant and Equipment (the net amount for a company that does
        not report the gross one), and Accounts Receivable, Inventory, Other Current Assets and Total Assets the
        balances at the end of the period. The flows cover a year (the trailing four quarters on quarterly data),
        and a company without inventory never raises the inventory sign.

        Montier found that companies scoring 5 or 6 underperformed the market markedly, so the higher the score,
        the more reason to check the accounts. The signs have support of their own: earnings made of accruals
        rather than cash persist less and are overpriced by the market (Sloan, 1996), and companies that grow
        their assets fastest earn low subsequent returns (Cooper, Gulen and Schill, 2008). Read the score next to
        its signs, as a 3 from rising receivables and a fall in depreciation is a different story from a 3 that
        is all growth, and next to the Beneish M-Score and the accruals ratio, which look for the same patterns.

        Each sign has an innocent explanation. A fast-growing company raises its receivables, inventory and assets as a
        matter of course, and an acquisition adds them in one step, so growth companies collect signs without any
        manipulation. A longer useful life under IAS 16, or a large share of assets under construction, which are not
        depreciated until they are in use, lowers the depreciation rate, and a company whose sales are seasonal or that
        changed its fiscal year end shows jumps in the days ratios. The signs are binary, so a tiny increase counts as
        much as a large one, and the score of a single year moves a lot; a score that stays high for several years says
        more. Banks and insurers have no inventory or working capital in this sense, and the score is not meant for them.

        A warning names the banks, insurers, brokers and lenders among the tickers: those whose company profile
        puts them in such an industry, or that report no cost of goods sold in most periods.

        For more information, see the following sources:

        - Montier, J. (2008). "Cooking the Books, or, More Sailing Under the Black Flag."
          Société Générale, Mind Matters.
        - Sloan, R. G. (1996). "Do Stock Prices Fully Reflect Information in Accruals and Cash Flows About Future
          Earnings?" The Accounting Review, 71(3), 289-315. https://doi.org/10.2308/tar-9608042309
        - Cooper, M. J., Gulen, H. and Schill, M. J. (2008). "Asset Growth and the Cross-Section of Stock
          Returns." The Journal of Finance, 63(4), 1609-1651. https://doi.org/10.1111/j.1540-6261.2008.01370.x
        - IFRS Foundation, IAS 16 Property, Plant and Equipment:
          https://www.ifrs.org/issued-standards/list-of-standards/ias-16-property-plant-and-equipment/

        Also known as: C-Score, cooking the books score.

        Args:
            trailing (int | None, optional): Sum the flows over this many periods (e.g. 4
                quarters, a trailing twelve months) and compare with the values `trailing`
                periods back, so that with quarterly data every change is year over year.
                Balance sheet items are taken at the period end. The window counts calendar
                periods, so a period without a report makes it NaN. Defaults to None, which
                is 4 for quarterly data (a year) and 1 otherwise; pass 1 for quarterly data
                to compare quarter over quarter.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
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
            pd.DataFrame: Per ticker and period the six signals and the C-Score.

        Notes:
        - Gross property, plant and equipment is reported by Yahoo Finance but not by
          Financial Modeling Prep; for a company without it, depreciation is compared with
          the net amount, whose ratio also rises as the assets age and so can hide a decline.
        - The signs compare with the year before, so the first C-Score is in the second year
          of statements (with quarterly data and the default trailing twelve months, the
          eighth quarter). When the statements cover fewer periods, the result is empty and a
          warning names the number of periods needed; set an earlier `start_date` to obtain
          the score.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "SMCI"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_montier_c_score().xs("C-Score", level=1)
        ```

        Which returns:

        |      |   2021 |   2022 |   2023 |   2024 |   2025 |
        |:-----|-------:|-------:|-------:|-------:|-------:|
        | AAPL |      4 |      2 |      3 |      3 |      3 |
        | MSFT |      5 |      2 |      5 |      3 |      2 |
        | SMCI |      5 |      5 |      2 |      5 |      2 |
        """
        # The scores were estimated on yearly statements, so quarterly data is summed into a
        # year (a trailing twelve months) unless a trailing period is given.
        if trailing is None and self._quarterly:
            trailing = 4
        inputs = self._score_inputs(trailing)
        lag = trailing or 1
        # Montier measures depreciation against gross fixed assets. A company whose
        # statements have no gross amount uses the net amount in every period, as switching
        # between the two would show a change that is not there.
        gross = inputs["Gross Property, Plant and Equipment"]
        fixed_assets = gross.where(
            gross.notna().any(axis=1), inputs["Property, Plant and Equipment"], axis=0
        )
        results = quality_model.get_montier_c_score(
            net_income=inputs["Net Income"],
            operating_cash_flow=inputs["Operating Cash Flow"],
            accounts_receivable=inputs["Accounts Receivable"],
            revenue=inputs["Revenue"],
            inventory=inputs["Inventory"],
            cost_of_goods_sold=inputs["Cost of Goods Sold"],
            other_current_assets=inputs["Other Current Assets"],
            depreciation_and_amortization=inputs["Depreciation and Amortization"],
            property_plant_and_equipment=fixed_assets,
            total_assets=inputs["Total Assets"],
            lag=lag,
        )
        # The signs compare a full trailing sum with the one a year back.
        first_columns = (lag - 1 if trailing else 0) + lag

        self._warn_financial_companies("Montier C-Score")

        return self._finish_score(
            results,
            rounding,
            first_columns=first_columns,
            name="The Montier C-Score",
        )

    @handle_errors
    @transform_result
    def get_quality_score(
        self,
        growth_years: int = 5,
        trailing: int | None = None,
        rounding: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        The Quality Score follows the Quality Minus Junk (QMJ) score of Asness, Frazzini and
        Pedersen (2019).

        The Quality Score rates how high the quality of a company is against the other tickers, following the
        Quality Minus Junk (QMJ) score of Asness, Frazzini and Pedersen (2019). A company is of high quality
        when it is profitable, growing, safe and pays out to its shareholders.

        Every measure is ranked across the tickers given in each period and turned into a z-score, each of the
        four components is the z-score of the average of its measures, and the Quality Score is the z-score of
        their sum.

        A higher value of a measure is a higher quality, so the measures marked "low" enter with a
        minus sign. Profitability takes the Gross Profits to Assets (Novy-Marx 2013), Return on
        Equity, Return on Assets, Cash Flow to Assets, Gross Margin and Low Accruals. Growth takes
        the change in Gross Profits to Assets, Return on Equity, Return on Assets, Cash Flow to
        Assets and Gross Margin over the growth years. Safety takes a low Beta (of the period's
        returns against the benchmark), low leverage, a low Ohlson O-Score, a high Altman Z-Score
        and low earnings volatility (the standard deviation of the Return on Equity over the
        growth years). Payout takes the low equity issuance, the low debt issuance and the net
        payout ratio.

        The formula for the measures is as follows:

            - Gross Profits to Assets = (Revenue - Cost of Goods Sold) / Total Assets
            - Cash Flow to Assets = (Operating Cash Flow - abs(Capital Expenditure)) / Total Assets
            - Low Accruals = (Operating Cash Flow - Net Income) / Total Assets
            - Low Leverage = -Total Debt / Total Assets
            - Low Equity Issuance = -ln(Diluted Shares / Diluted Shares(t-1))
            - Low Debt Issuance = -ln(Total Debt / Total Debt(t-1))
            - Net Payout Ratio = (Dividends + Share Repurchases - Shares Issued) / Net Income
            - Quality Score = Z(Profitability + Growth + Safety + Payout)

        Where Diluted Shares(t-1) are those of a year earlier and Z is the rank z-score across the tickers.

        A positive Quality Score means the company is of higher quality than the average of the tickers given, and a
        negative one lower. The score is relative to the group, so the same company moves when the other tickers
        change. The four components show where the quality comes from: a company high on profitability but low on
        payout scores differently from one high on safety, so read the components beside the total. Compare scores
        only for the same tickers and period.

        Also known as: QMJ, Quality Minus Junk, quality factor, quality composite.

        For more information, see the following papers:

        - Asness, C.S., Frazzini, A. and Pedersen, L.H. (2019). "Quality Minus Junk." Review of
          Accounting Studies, 24(1), 34-112.
        - Novy-Marx, R. (2013). "The Other Side of Value: The Gross Profitability Premium." Journal of
          Financial Economics, 108(1), 1-28.

        Args:
            growth_years (int, optional): The number of years over which the growth and the
                earnings volatility are measured. Defaults to 5, as in the paper.
            trailing (int | None, optional): Sum the flows over this many periods. The window
                counts calendar periods, so a period without a report makes it NaN. Defaults to
                None, which is 4 for quarterly data (a trailing twelve months) and 1 otherwise.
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
            pd.DataFrame: Per ticker and period the z-scores of Profitability, Growth, Safety
            and Payout, and the Quality Score.

        Notes:
            - The growth years are set with `growth_years`, for the growth measures and the earnings
              volatility alike.
        - The scores are relative to the tickers given: AQR ranks every stock in the market,
        while this ranks the tickers passed to the Toolkit, so pass a broad or comparable set
        (at least three tickers, preferably many more). With fewer than three, it is empty.
        - The growth measures need `growth_years` of earlier statements, so the first Quality
        Score is `growth_years` after the first period (with quarterly data, plus the three
        quarters of the first trailing year). Set an earlier `start_date` to obtain it.
        - The paper measures growth as the change in profits per share scaled by the assets
        of five years earlier; this takes the change in the profitability ratios themselves,
        and it leaves out the idiosyncratic volatility of the safety component.
        - A ticker without one of the components has no Quality Score.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "GOOGL", "META", "NVDA", "INTC", "IBM", "ORCL"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2016-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_quality_score().xs("Quality Score", level=1)
        ```

        Which returns:

        |       |    2019 |    2020 |    2021 |    2022 |    2023 |    2024 |     2025 |
        |:------|--------:|--------:|--------:|--------:|--------:|--------:|---------:|
        | AAPL  |  0.6124 |  0.6124 |  1.0206 |  1.4289 |  0.6124 |  0.6124 |   1.3363 |
        | GOOGL | -1.0206 | -1.0206 |  0.2041 |  0.6124 |  1.0206 |  1.0206 |   0.8018 |
        | IBM   | -1.4289 | -1.4289 | -0.6124 | -0.6124 | -0.6124 | -0.6124 |  -0.2673 |
        | INTC  | -0.6124 | -0.6124 | -1.0206 | -1.4289 | -1.4289 | -1.4289 |  -1.3363 |
        | META  |  1.0206 |  1.4289 |  1.4289 |  0.2041 | -0.2041 |  0.2041 |   0.2673 |
        | MSFT  |  0.2041 |  1.0206 |  0.6124 |  1.0206 |  0.2041 | -0.2041 |  -0.8018 |
        | NVDA  |  1.4289 |  0.2041 | -0.2041 | -0.2041 |  1.4289 |  1.4289 |          |
        | ORCL  | -0.2041 | -0.2041 | -1.4289 | -1.0206 | -1.0206 | -1.0206 |          |
        """
        if len(self._peer_tickers) < quality_model.QUALITY_MINIMUM_TICKERS:
            logger.warning(
                "The Quality Score ranks the tickers against each other and needs at least "
                "three tickers, while %s were given.",
                len(self._peer_tickers),
            )
            return pd.DataFrame()

        if trailing is None and self._quarterly:
            trailing = 4
        year = 4 if self._quarterly else 1
        growth_lag = growth_years * year
        inputs = self._score_inputs(trailing)

        total_assets = inputs["Total Assets"]
        net_income = inputs["Net Income"]
        operating_cash_flow = inputs["Operating Cash Flow"]
        gross_profit = inputs["Revenue"] - inputs["Cost of Goods Sold"]
        total_debt = inputs["Total Debt"]
        total_equity = self._rows(self._balance_sheet_statement, "Total Equity")
        shares = self._rows(self._income_statement, "Weighted Average Shares Diluted")

        profitability = {
            "Gross Profits to Assets": gross_profit / total_assets,
            "Return on Equity": net_income / total_equity,
            "Return on Assets": net_income / total_assets,
            "Cash Flow to Assets": (
                operating_cash_flow - inputs["Capital Expenditure"].abs()
            )
            / total_assets,
            "Gross Margin": gross_profit / inputs["Revenue"],
            "Low Accruals": (operating_cash_flow - net_income) / total_assets,
        }
        growth = {
            name: profitability[name] - shift_periods(profitability[name], growth_lag)
            for name in [
                "Gross Profits to Assets",
                "Return on Equity",
                "Return on Assets",
                "Cash Flow to Assets",
                "Gross Margin",
            ]
        }

        period = "quarterly" if self._quarterly else "yearly"
        returns = self._within_historical_data[period]["Return"]
        # Periods by tickers, as the tickers are at least three.
        beta = pd.DataFrame(
            get_beta(returns[self._tickers], returns[self._benchmark_name])
        ).T
        beta.columns = beta.columns.asfreq(total_assets.columns.freq)

        safety = {
            "Low Beta": -beta.reindex(
                index=self._tickers, columns=total_assets.columns
            ),
            "Low Leverage": -(total_debt / total_assets),
            "Low Ohlson O-Score": -self.get_ohlson_o_score(trailing=trailing)
            .xs("Ohlson O-Score", level=1)
            .reindex(index=self._tickers, columns=total_assets.columns),
            "Altman Z-Score": self.get_altman_z_score(trailing=trailing)
            .xs("Altman Z-Score", level=1)
            .reindex(index=self._tickers, columns=total_assets.columns),
            # Over every calendar period, so a window with a period that is not reported is empty.
            "Low Earnings Volatility": -calendar_periods(
                profitability["Return on Equity"]
            )
            .T.rolling(growth_lag, min_periods=growth_lag)
            .std()
            .T.reindex(columns=total_assets.columns),
        }

        # Logarithms of the change only exist between two positive values.
        def log_change(frame: pd.DataFrame) -> pd.DataFrame:
            previous = shift_periods(frame, year)
            return np.log(frame.where(frame > 0) / previous.where(previous > 0))

        cash_flow = self._cash_flow_statement
        dividends = trailing_sum(self._rows(cash_flow, "Dividends Paid"), trailing)
        buybacks = trailing_sum(
            self._rows(cash_flow, "Common Stock Purchased"), trailing
        )
        net_payout = (
            dividends.abs().fillna(0)
            + buybacks.abs().fillna(0)
            - inputs["Common Stock Issued"].abs().fillna(0)
        )
        payout = {
            "Low Equity Issuance": -log_change(shares),
            "Low Debt Issuance": -log_change(total_debt),
            "Net Payout Ratio": net_payout / net_income.where(net_income > 0),
        }

        results = quality_model.get_quality_minus_junk(
            {
                component: {
                    name: frame.reindex(self._peer_tickers)
                    for name, frame in measures.items()
                }
                for component, measures in {
                    "Profitability": profitability,
                    "Growth": growth,
                    "Safety": safety,
                    "Payout": payout,
                }.items()
            }
        )

        return self._finish_score(
            results,
            rounding,
            first_columns=growth_lag + ((trailing or 1) - 1),
            name="The Quality Score",
        )

    @handle_errors
    @transform_result
    def get_value_score(
        self,
        diluted: bool = True,
        trailing: int | None = None,
        rounding: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        The Value Score ranks how cheap each company is against the others on six valuation
        yields at once, the value counterpart of the Quality Score.

        The Value Score rates how cheap a company is against the other tickers on six valuation yields at
        once, the value counterpart of the Quality Score. A single multiple can mislead (a loss makes the
        earnings yield useless, a large debt load flatters the price-to-sales ratio), so composites of several
        yields pick value more reliably: O'Shaughnessy's Value Composite Two combines these six, and Asness,
        Moskowitz and Pedersen (2013) find a value premium across markets and asset classes.

        Every yield is ranked across the tickers given in each period and turned into a z-score, and the Value
        Score is the z-score of their average.

        The formula for the yields is as follows:

            - Earnings Yield = Net Income / Market Capitalization
            - Book to Price = Total Shareholder Equity / Market Capitalization
            - Sales to Price = Revenue / Market Capitalization
            - EBITDA to Enterprise Value = EBITDA / (Market Capitalization + Total Debt + Minority
              Interest + Preferred Stock - Cash and Cash Equivalents)
            - Cash Flow to Price = Operating Cash Flow / Market Capitalization
            - Shareholder Yield = (abs(Dividends Paid) + abs(Common Stock Purchased) -
              abs(Common Stock Issued)) / Market Capitalization

        A higher Value Score means the company is cheaper than the average of the tickers given on its yields, so a
        positive score is cheaper than the group and a negative one dearer. The score is relative to the group and the
        period, so the same company can move in rank when the others change, and a negative yield, from a loss or a
        net share issue, counts as expensive on that measure. Compare scores within the same group rather than across
        different universes.

        For more information, see the following sources:

        - O'Shaughnessy, J. P. (2012). "What Works on Wall Street." McGraw-Hill, 4th edition,
          chapter 15 (Value Composite Two).
        - Asness, C. S., Moskowitz, T. J. and Pedersen, L. H. (2013). "Value and Momentum
          Everywhere." The Journal of Finance, 68(3), 929-985.

        Also known as: value composite, VC2, cheapness score, value factor score.

        Args:
            diluted (bool, optional): Whether the market capitalization uses the diluted shares.
                Defaults to True.
            trailing (int | None, optional): Sum the flows over this many periods. The window
                counts calendar periods, so a period without a report makes it NaN. Defaults to
                None, which is 4 for quarterly data (a trailing twelve months) and 1 otherwise.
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
            pd.DataFrame: Per ticker and period the rank z-score of every yield and the Value
            Score.

        Notes:
        - The dividends, buybacks and issuance count by their size, as cash flow statements
          report the cash paid out as a negative amount.
        - The scores are relative to the tickers given: pass a broad or comparable set (at least
        three tickers, preferably many more). With fewer than three, it is empty.
        - Yields rather than multiples are ranked, so a negative earnings or cash flow ranks as
        expensive instead of breaking the ratio. A yield that is missing for a ticker is left out
        of that ticker's average, as in the Quality Score; O'Shaughnessy gives such a ticker the
        middle rank instead.
        - O'Shaughnessy ranks percentiles over the whole market and averages them; the rank
        z-scores here are the method of the Quality Score, which orders the tickers the same way.
        - The market capitalization is the traded close at the fiscal period end times the
        (diluted) weighted average shares, as the other market values of the Models module.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "GOOGL", "META", "NVDA", "INTC", "IBM", "ORCL"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_value_score().xs("Value Score", level=1)
        ```

        Which returns:

        |       |    2021 |    2022 |    2023 |    2024 |     2025 |
        |:------|--------:|--------:|--------:|--------:|---------:|
        | AAPL  | -0.6124 | -0.2041 | -0.6161 | -0.6124 |  -0.8018 |
        | GOOGL | -0.2041 |  0.6124 |  0.8214 |  1.4289 |  -0.2673 |
        | IBM   |  1.0206 |  0.2041 |  1.4375 |  1.0206 |   0.8018 |
        | INTC  |  1.4289 |  1.4289 | -0.2054 |  0.2041 |   0.2673 |
        | META  |  0.6124 |  1.0206 |  0.8214 |  0.6124 |   1.3363 |
        | MSFT  | -1.0206 | -0.6124 | -1.0268 | -1.0206 |  -1.3363 |
        | NVDA  | -1.4289 | -1.4289 | -1.4375 | -1.4289 |          |
        | ORCL  |  0.2041 | -1.0206 |  0.2054 | -0.2041 |          |
        """
        if len(self._peer_tickers) < quality_model.QUALITY_MINIMUM_TICKERS:
            logger.warning(
                "The Value Score ranks the tickers against each other and needs at least "
                "three tickers, while %s were given.",
                len(self._peer_tickers),
            )
            return pd.DataFrame()

        if trailing is None and self._quarterly:
            trailing = 4
        inputs = self._score_inputs(trailing)
        shares = self._rows(
            self._income_statement,
            "Weighted Average Shares Diluted" if diluted else "Weighted Average Shares",
        )
        market_cap = self._period_prices() * shares
        market_cap = market_cap.where(market_cap > 0)
        enterprise_value = (
            market_cap
            + inputs["Total Debt"].fillna(0)
            + inputs["Minority Interest"].fillna(0)
            + inputs["Preferred Stock"].fillna(0)
            - inputs["Cash and Cash Equivalents"].fillna(0)
        )

        cash_flow = self._cash_flow_statement
        dividends = trailing_sum(self._rows(cash_flow, "Dividends Paid"), trailing)
        buybacks = trailing_sum(
            self._rows(cash_flow, "Common Stock Purchased"), trailing
        )
        net_payout = (
            dividends.abs().fillna(0)
            + buybacks.abs().fillna(0)
            - inputs["Common Stock Issued"].abs().fillna(0)
        )
        ebitda = trailing_sum(self._rows(self._income_statement, "EBITDA"), trailing)

        yields = {
            "Earnings Yield": inputs["Net Income"] / market_cap,
            "Book to Price": self._rows(
                self._balance_sheet_statement, "Total Shareholder Equity"
            )
            / market_cap,
            "Sales to Price": inputs["Revenue"] / market_cap,
            "EBITDA to Enterprise Value": ebitda
            / enterprise_value.where(enterprise_value > 0),
            "Cash Flow to Price": inputs["Operating Cash Flow"] / market_cap,
            "Shareholder Yield": net_payout.where(market_cap.notna()) / market_cap,
        }

        results = quality_model.get_value_composite(
            {name: frame.reindex(self._peer_tickers) for name, frame in yields.items()}
        )

        return self._finish_score(
            results,
            rounding,
            first_columns=(trailing or 1) - 1,
            name="The Value Score",
        )

    @handle_errors
    @transform_result
    def get_accrual_quality(
        self,
        method: Literal["dechow_dichev", "mcnichols"] = "dechow_dichev",
        window: int = 8,
        rounding: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the accrual quality of Dechow and Dichev (2002).

        Accrual quality measures how reliably a company's accruals turn into cash. Accruals anticipate cash flows:
        a sale on credit is booked as revenue this year and collected next year, and an expense is booked before
        it is paid. Accruals that the cash flows of the year before, the year itself and the year after do not
        explain are estimation errors, so the variability of those errors measures the quality of the accruals
        and of the earnings they are part of.

        A higher value means lower quality. Francis et al. (2005) found that companies with poor accrual quality
        have a higher cost of capital.

        The Dechow-Dichev Accrual Quality of Dechow and Dichev (2002) maps the working capital accruals of a company
        into its operating cash flows of the year before, the year itself and the year after, and takes the
        variability of what the cash flows leave unexplained.

        The formula for the Dechow-Dichev Accrual Quality starts from a regression, per company over the N years
        before the period, of the increase in working capital Delta WC on the cash flow from operations CFO of the
        year before, the year itself and the year after, with coefficients $$b_0$$ to $$b_3$$ and residual $$e_t$$, every
        variable divided by the average total assets of its year:

        - Delta WC = b_0 + b_1 * CFO(t-1) + b_2 * CFO + b_3 * CFO(t+1) + e_t

        The accrual quality is the standard deviation of the residuals:

        - Accrual Quality = std(e_t)

        A larger standard deviation means accruals that turn into cash less predictably, and with them less
        reliable earnings. Companies with volatile operations, long operating cycles or large accruals tend to have
        a higher value by their nature, so the measure is best compared within an industry.

        The McNichols Accrual Quality adds the change in revenue and the property, plant and equipment to the
        regression of Dechow and Dichev. McNichols (2002) proposed to combine the regression with those drivers of
        accruals from the Jones model, so that the residual no longer counts the accruals that follow from growth
        and from the asset base as estimation errors.

        The formula for the McNichols Accrual Quality starts from a regression, per company over the N years before the
        period, of the increase in working capital Delta WC on the cash flow from operations CFO of the year before, the
        year itself and the year after, the change in revenue Delta Revenue and the property, plant and equipment PPE,
        with coefficients $$b_0$$ to $$b_5$$ and residual $$e_t$$, every variable divided by the average total assets of
        its year:

        - Delta WC = b_0 + b_1 * CFO(t-1) + b_2 * CFO + b_3 * CFO(t+1) + b_4 * Delta Revenue + b_5 * PPE + e_t

        The accrual quality is the standard deviation of the residuals:

        - Accrual Quality = std(e_t)

        As with the Dechow-Dichev Accrual Quality, a larger value means lower quality. Over the same years it is
        never above the Dechow-Dichev value of the same company, as the two extra variables can only explain more of
        the accruals.

        For more information, see the following sources:

        - Dechow-Dichev Accrual Quality, McNichols Accrual Quality: Dechow, P. M. and Dichev, I. D. (2002). "The
          Quality of Accruals and Earnings: The Role of Accrual Estimation Errors." The Accounting Review,
          77(Supplement), 35-59.
        - McNichols Accrual Quality: McNichols, M. F. (2002). "Discussion of The Quality of Accruals and Earnings:
          The Role of Accrual Estimation Errors." The Accounting Review, 77(Supplement), 61-69.
        - Dechow-Dichev Accrual Quality, McNichols Accrual Quality: Francis, J., LaFond, R., Olsson, P. and
          Schipper, K. (2005). "The Market Pricing of Accruals Quality." Journal of Accounting and Economics, 39(2),
          295-327.

        Also known as:
        - Dechow-Dichev Accrual Quality: Dechow-Dichev model, DD model, accruals quality, AQ
        - McNichols Accrual Quality: McNichols model, modified Dechow-Dichev model

        Args:
            method (str, optional): Options are: "dechow_dichev" (Dechow-Dichev Accrual Quality, Dechow and
                Dichev, 2002), "mcnichols" (McNichols Accrual Quality, McNichols, 2002, which adds the change in
                revenue and the property, plant and equipment). Defaults to "dechow_dichev".
            window (int, optional): The number of years every regression is estimated on, at
                least one more than the coefficients it estimates: 5 for the Dechow and Dichev
                model and 7 for the McNichols model. Dechow and Dichev required at least 8 years
                per company. Defaults to 8.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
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
            pd.DataFrame: Per ticker and period the Working Capital Accruals and the Cash Flow from
            Operations (both over the average total assets) and the Accrual Quality.

        Notes:
        - No look-ahead: the regression needs the cash flow of the year after each accrual, so the
          Accrual Quality of period T uses the accruals of the `window` years up to $$T - 1$$, whose
          next-year cash flow is known at T at the latest. It therefore needs `window` + 2 years of
          statements: set a `start_date` at least that many years back.
        - Dechow and Dichev estimate one regression per company over its whole history and
          Francis et al. (2005) estimate them per industry and year; this rolls a regression per
          company over the window, so the measure is known at each period.
        - On quarterly data the flows are summed over the trailing twelve months and the years of
          the regression are four quarters apart.
        - The increase in working capital is minus the Change in Working Capital of the cash flow
          statement (the change in receivables and inventory less the change in payables, taxes
          payable and other working capital), and the standard deviation of the residuals is a
          sample standard deviation (with $$n - 1$$ in the denominator).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2010-01-01",
            end_date="2025-12-31",
        )

        # The last six years, each estimated on the eight years before it
        toolkit.models.get_accrual_quality().xs("Accrual Quality", level=1).iloc[:, -6:]
        ```

        Which returns:

        |      |   2020 |   2021 |   2022 |   2023 |   2024 |   2025 |
        |:-----|-------:|-------:|-------:|-------:|-------:|-------:|
        | AAPL | 0.0295 | 0.0282 | 0.0291 | 0.0199 | 0.0216 | 0.0216 |
        | MSFT | 0.0546 | 0.054  | 0.0346 | 0.0352 | 0.0225 | 0.0197 |
        """
        method = method.lower()
        check_option("method", method, ("dechow_dichev", "mcnichols"))
        # One year more than the coefficients of the regression: the intercept and the three
        # cash flows, plus the change in revenue and the PP&E of the McNichols model.
        validate_window("window", window, 5 if method == "dechow_dichev" else 7)
        year = 4 if self._quarterly else 1
        trailing = year if self._quarterly else None

        total_assets = self._rows(self._balance_sheet_statement, "Total Assets")
        average_assets = (total_assets + shift_periods(total_assets, year)) / 2
        average_assets = average_assets.where(average_assets > 0)

        def scaled_flow(statement: pd.DataFrame, row: str) -> pd.DataFrame:
            return trailing_sum(self._rows(statement, row), trailing) / average_assets

        working_capital_accruals = -scaled_flow(
            self._cash_flow_statement, "Change in Working Capital"
        )
        operating_cash_flow = scaled_flow(
            self._cash_flow_statement, "Operating Cash Flow"
        )
        extra = {}
        if method == "mcnichols":
            revenue = trailing_sum(
                self._rows(self._income_statement, "Revenue"), trailing
            )
            extra = {
                "change_in_revenue": (revenue - shift_periods(revenue, year))
                / average_assets,
                "property_plant_and_equipment": self._rows(
                    self._balance_sheet_statement, "Property, Plant and Equipment"
                )
                / average_assets,
            }

        results = {
            "Working Capital Accruals": working_capital_accruals,
            "Cash Flow from Operations": operating_cash_flow,
            "Accrual Quality": quality_model.get_accrual_quality(
                working_capital_accruals=working_capital_accruals,
                operating_cash_flow=operating_cash_flow,
                window=window,
                lag=year,
                **extra,
            ),
        }

        # The inputs are shown for every year, so a window longer than the history leaves
        # only the Accrual Quality empty, which the result alone would not explain.
        available_years = working_capital_accruals.shape[1] // year
        if (
            results["Accrual Quality"].isna().all(axis=None)
            and available_years < window + 2
        ):
            logger.warning(
                "The Accrual Quality needs %s years of statements (the window of %s plus the "
                "year before and after it) and %s were available, so it could not be "
                "calculated. Set an earlier start_date or a smaller window to obtain it.",
                window + 2,
                window,
                available_years,
            )

        return self._finish_score(
            results, rounding, first_columns=0, name="The Accrual Quality"
        )

    @handle_errors
    @transform_result
    def get_earnings_attributes(
        self,
        method: Literal["francis", "leuz"] = "francis",
        window: int | None = None,
        rounding: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the accounting-based earnings attributes of Francis, LaFond, Olsson and
        Schipper (2004).

        The Francis Earnings Attributes are the persistence, predictability and smoothness of a company's earnings
        over the past years, three of the accounting-based attributes that Francis, LaFond, Olsson and Schipper
        (2004) relate to the cost of equity; the fourth is the accrual quality. Persistent and predictable earnings
        are more useful to forecast with, and the paper finds that companies with less favourable attributes have a
        higher cost of equity.

        The formula for the Francis Earnings Attributes starts from a regression of the earnings per share EPS on
        those of the year before over the N years up to the period, with intercept $$phi_0$$, slope $$phi_1$$ and residual
        $$nu_t$$. The persistence is the slope, and the predictability the standard deviation of the residuals:

        - EPS = phi_0 + phi_1 * EPS(t-1) + nu_t
        - Persistence = phi_1
        - Predictability = sqrt(sum(t=1..N, nu_t^2) / (N - 2))

        The smoothness compares how much the earnings vary with how much the cash flows from operations vary, both
        over the total assets at the start of the year, with std the standard deviation over the same N years:

        - Smoothness = std(Net Income / Total Assets(t-1)) / std(Cash Flow from Operations / Total Assets(t-1))

        Where EPS is the net income from continuing operations (the earnings before extraordinary items of the
        paper) over the weighted average shares, and the net income in the smoothness is that same income. A
        persistence near 1 means earnings shocks last; larger predictability and smoothness values mean less
        predictable and less smooth earnings, and as in the paper larger values are less desirable.

        The Leuz Earnings Management Measures show how much management smooths the reported earnings with accruals
        instead of letting them follow the cash flows. Leuz, Nanda and Wysocki (2003) built them to compare earnings
        management across countries and found it to be lower where outside investors are better protected.

        The formula for the Leuz Earnings Management Measures starts from the accruals of the balance sheet, as in
        the paper, with $$Delta$$ the change from the year before:

        - Accruals = (Delta Current Assets - Delta Cash) - (Delta Current Liabilities - Delta Short Term Debt -
          Delta Taxes Payable) - Depreciation

        The three measures compare the operating income, the accruals and the cash flows from operations, each over
        the total assets at the start of the year, over the N years up to the period, with std the standard
        deviation, Spearman the rank correlation and Median the median over those years:

        - Operating Earnings Smoothness = std(Operating Income / Total Assets(t-1)) /
          std(Cash Flow from Operations / Total Assets(t-1))
        - Accruals and Cash Flow Correlation = Spearman(Delta Accruals / Total Assets(t-1),
          Delta Cash Flow from Operations / Total Assets(t-1))
        - Accruals Magnitude = Median(abs(Accruals) / abs(Cash Flow from Operations))

        The Operating Earnings Smoothness is below 1 when the reported earnings vary less than the cash flows they
        come from, the Accruals and Cash Flow Correlation is strongly negative when accruals absorb the cash flow
        shocks, and the Accruals Magnitude shows how large the accruals are next to the cash earnings. Lower
        smoothness, a more negative correlation and a larger magnitude point at more earnings management.

        For more information, see the following sources:

        - Francis Earnings Attributes: Francis, J., LaFond, R., Olsson, P. M. and Schipper, K. (2004). "Costs of
          Equity and Earnings Attributes." The Accounting Review, 79(4), 967-1010.
        - Leuz Earnings Management Measures: Leuz, C., Nanda, D. and Wysocki, P.D. (2003). "Earnings Management and
          Investor Protection: An International Comparison." Journal of Financial Economics, 69(3), 505-527.

        Also known as:
        - Francis Earnings Attributes: accounting-based earnings attributes, earnings quality attributes
        - Leuz Earnings Management Measures: Leuz earnings management measures

        Args:
            method (str, optional): The set of attributes. Options are: "francis" (Francis Earnings
                Attributes, the persistence, predictability and smoothness of Francis et al., 2004) and "leuz"
                (Leuz Earnings Management Measures, those of Leuz, Nanda and Wysocki, 2003). Defaults to
                "francis".
            window (int | None, optional): The number of years of every window, at least 3.
                Defaults to None, which is 10 for "francis" (as in the paper) and 5 for "leuz".
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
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
            pd.DataFrame: Per ticker and period the Persistence, Predictability and Smoothness
            ("francis"), or the Operating Earnings Smoothness, Accruals and Cash Flow Correlation
            and Accruals Magnitude ("leuz").

        Notes:
        - The windows only use the years up to the period (no look-ahead) and need every one of
          them, plus the year before for the lagged EPS and the beginning total assets: set a
          `start_date` at least `window` + 1 years back.
        - The net income from continuing operations falls back on the net income where the
          statements do not report it.
        - On quarterly data the flows are summed over the trailing twelve months and the years of
          the window are four quarters apart.
        - The windows cover the `window` years up to the period (N in the formulas), and the
          standard deviations are sample standard deviations (with $$n - 1$$ in the denominator).
        - Leuz, Nanda and Wysocki measure their earnings management per country over its
          companies; here the measures are per company over the years of the window.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2010-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_earnings_attributes()
        ```

        Which returns:

        |      |                |    2018 |    2019 |   2020 |   2021 |   2022 |   2023 |   2024 |   2025 |
        |:-----|:---------------|--------:|--------:|-------:|-------:|-------:|-------:|-------:|-------:|
        | AAPL | Persistence    |  0.9719 |  0.8779 | 0.8644 | 1.3562 | 1.1528 | 0.9926 | 0.9229 | 1.015  |
        | AAPL | Predictability |  0.3459 |  0.3408 | 0.3384 | 0.7336 | 0.7608 | 0.7721 | 0.7744 | 0.8457 |
        | AAPL | Smoothness     |  0.7622 |  0.7474 | 0.7391 | 0.8799 | 0.8643 | 0.9365 | 0.9284 | 1.1048 |
        | MSFT | Persistence    | -0.0581 | -0.3582 | 0.6982 | 1.1725 | 1.1663 | 1.0312 | 1.0803 | 1.0464 |
        | MSFT | Predictability |  0.5798 |  1.0244 | 1.2588 | 1.4298 | 1.3595 | 1.4282 | 1.4569 | 1.2686 |
        | MSFT | Smoothness     |  1.2413 |  1.2008 | 1.2202 | 1.1846 | 1.5726 | 1.616  | 1.4189 | 1.3102 |
        """
        check_option("method", method, ("francis", "leuz"))
        if window is None:
            window = 10 if method == "francis" else 5
        validate_window("window", window, 3)
        year = 4 if self._quarterly else 1
        trailing = year if self._quarterly else None

        def flow(statement: pd.DataFrame, row: str) -> pd.DataFrame:
            return trailing_sum(self._rows(statement, row), trailing)

        earnings = flow(
            self._income_statement, "Net Income from Continuing Operations"
        ).combine_first(flow(self._income_statement, "Net Income"))
        shares = self._rows(self._income_statement, "Weighted Average Shares")
        beginning_assets = shift_periods(
            self._rows(self._balance_sheet_statement, "Total Assets"), year
        )
        beginning_assets = beginning_assets.where(beginning_assets > 0)

        if method == "leuz":
            inputs = self._score_inputs(trailing)
            accruals = quality_model.get_balance_sheet_accruals(
                current_assets=inputs["Total Current Assets"],
                cash_and_cash_equivalents=inputs["Cash and Cash Equivalents"],
                current_liabilities=inputs["Total Current Liabilities"],
                short_term_debt=inputs["Short Term Debt"],
                tax_payables=inputs["Tax Payables"],
                depreciation_and_amortization=inputs["Depreciation and Amortization"],
                lag=year,
            )
            results = quality_model.get_earnings_management_measures(
                operating_income_to_assets=inputs["Operating Income"]
                / beginning_assets,
                cash_flow_to_assets=inputs["Operating Cash Flow"] / beginning_assets,
                accruals_to_assets=accruals / beginning_assets,
                window=window,
                lag=year,
            )
            return self._finish_score(
                results, rounding, first_columns=0, name="The earnings attributes"
            )

        results = quality_model.get_earnings_attributes(
            earnings_per_share=earnings / shares.where(shares > 0),
            earnings_to_assets=earnings / beginning_assets,
            cash_flow_to_assets=flow(self._cash_flow_statement, "Operating Cash Flow")
            / beginning_assets,
            window=window,
            lag=year,
        )

        return self._finish_score(
            results, rounding, first_columns=0, name="The Earnings Attributes"
        )

    @handle_errors
    def get_graham_criteria(
        self,
        minimum_revenue: float = 800_000_000,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the seven criteria Benjamin Graham sets for the stocks of the defensive
        investor in The Intelligent Investor (chapter 14), with the number met.

        Benjamin Graham's criteria for the defensive investor are seven tests a stock should pass: an adequate
        size, a strong financial condition, earnings stability, a dividend record, earnings growth, a moderate
        price to earnings and a moderate price to assets. Graham meant them as a minimum of quality and a
        maximum of price for an investor who does not want to analyse companies in depth.

        The strong financial condition asks for current assets of at least twice the current liabilities and
        long term debt of at most the net current assets, the earnings growth for a recent EPS at least a third
        above the past one, and the moderate price to assets for a positive recent EPS and book value, with
        Graham's 15 times earnings and 1.5 times book value (a lower multiple of the one allowing a higher
        multiple of the other).

        The formula for the Graham criteria is as follows:

            - Recent EPS = (EPS + EPS(t-1) + EPS(t-2)) / 3
            - Past EPS = (EPS(t-10) + EPS(t-11) + EPS(t-12)) / 3
            - Adequate Size = 1 if Revenue >= `minimum_revenue`
            - Strong Financial Condition = 1 if min(Current Assets - 2 * Current Liabilities,
              Current Assets - Current Liabilities - Long Term Debt) >= 0
            - Earnings Stability = 1 if min(Net Income(t-j)) > 0
            - Dividend Record = 1 if min(abs(Dividends Paid(t-j))) > 0
            - Earnings Growth = 1 if Recent EPS >= Past EPS + abs(Past EPS) / 3
            - Moderate Price to Earnings = 1 if Price <= 15 * Recent EPS
            - Moderate Price to Assets = 1 if Price / Recent EPS * Price / Book Value per Share <= 22.5
            - Criteria Met = sum(c=1..7, Criterion_c)

        Where Recent EPS is the average EPS of the last 3 years and Past EPS that of the 3 years ending ten
        years earlier, (t-j) is j years earlier, and the minimum runs over the past 10 years ($$j = 0$$ to 9) for
        the earnings stability and the past 20 years ($$j = 0$$ to 19) for the dividend record. Every criterion is 1
        when the condition of its line holds and 0 when not; Criteria Met adds the criteria that could be
        evaluated, and Criteria Evaluated is their number.

        A higher Criteria Met means the stock passes more of Graham's tests, with seven the most. It is read against
        Criteria Evaluated, because a company with less data is tested on fewer criteria and its count is not comparable
        with a full one. Graham meant the criteria as a minimum, so a 0 in one of the seven columns names the test a
        company failed.

        For more information, see the following sources:

        - Graham, B. (1973). "The Intelligent Investor." Harper & Row, 4th revised edition,
          chapter 14 (Stock Selection for the Defensive Investor).

        Also known as: Graham defensive investor criteria, Graham screen, Graham's seven criteria,
        defensive stock selection.

        Args:
            minimum_revenue (float, optional): The yearly revenue of the size criterion, in the
                reporting currency. Graham asked for at least $100 million of sales for an
                industrial company in 1971, about $800 million in 2025 prices (the US consumer price
                index rose about eightfold). Defaults to 800,000,000.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per ticker and period the seven criteria (1, 0 or NaN), Criteria Met and
            Criteria Evaluated.

        Notes:
        - A criterion is NaN when the statements do not go back far enough (the dividend record
          needs 20 years of statements, the earnings growth 13).
        - Graham's criteria for public utilities differ (debt below twice the equity at book
          value instead of the current ratio); these are the criteria for industrial companies.
        - The price is the close at the end of the fiscal period (traded, adjusted for splits),
          the EPS the diluted EPS and the book value the Total Shareholder Equity over the diluted
          weighted average shares. The dividend record counts a year with dividends paid on the
          cash flow statement.
        - On quarterly data the flows are summed over the trailing twelve months and the years
          are four quarters apart.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["KO", "JNJ", "PG"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2000-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_graham_criteria().loc["KO"].iloc[:, -3:]
        ```

        Which returns:

        |                            |   2023 |   2024 |   2025 |
        |:---------------------------|-------:|-------:|-------:|
        | Adequate Size              |      1 |      1 |      1 |
        | Strong Financial Condition |      0 |      0 |      0 |
        | Earnings Stability         |      1 |      1 |      1 |
        | Dividend Record            |      1 |      1 |      1 |
        | Earnings Growth            |      0 |      0 |      1 |
        | Moderate Price to Earnings |      0 |      0 |      0 |
        | Moderate Price to Assets   |      0 |      0 |      0 |
        | Criteria Met               |      3 |      3 |      4 |
        | Criteria Evaluated         |      7 |      7 |      7 |
        """
        year = 4 if self._quarterly else 1
        trailing = year if self._quarterly else None
        balance = self._balance_sheet_statement

        def flow(statement: pd.DataFrame, row: str) -> pd.DataFrame:
            return trailing_sum(self._rows(statement, row), trailing)

        shares = self._rows(self._income_statement, "Weighted Average Shares Diluted")
        criteria = quality_model.get_graham_criteria(
            revenue=flow(self._income_statement, "Revenue"),
            total_current_assets=self._rows(balance, "Total Current Assets"),
            total_current_liabilities=self._rows(balance, "Total Current Liabilities"),
            long_term_debt=self._rows(balance, "Long Term Debt"),
            net_income=flow(self._income_statement, "Net Income"),
            dividends_paid=flow(self._cash_flow_statement, "Dividends Paid"),
            earnings_per_share=flow(self._income_statement, "EPS Diluted"),
            share_price=self._period_prices(),
            book_value_per_share=self._rows(balance, "Total Shareholder Equity")
            / shares.where(shares > 0),
            minimum_revenue=minimum_revenue,
            lag=year,
        )
        frames = list(criteria.values())
        criteria["Criteria Met"] = sum(frame.fillna(0) for frame in frames).where(
            sum(frame.notna() for frame in frames) > 0
        )
        criteria["Criteria Evaluated"] = sum(
            frame.notna().astype(float) for frame in frames
        ).where(sum(frame.notna() for frame in frames) > 0)

        return self._finish_score(criteria, rounding, first_columns=0)

    @handle_errors
    @transform_result
    def get_accruals_ratio(
        self,
        trailing: int | None = None,
        rounding: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the accruals ratios: the part of earnings that is not backed by cash, relative
        to the average of the total assets at the start and the end of the year.

        The accruals ratio is the part of a company's earnings that is not backed by cash, relative to its
        average total assets. Richard Sloan showed that earnings driven by accruals are less persistent than
        cash earnings and that companies with high accruals earn lower future returns (the accrual anomaly).

        The formula for the accruals ratios is as follows:

            - Balance Sheet Accruals Ratio = ((Delta Current Assets - Delta Cash) - (Delta Current
              Liabilities - Delta Short Term Debt - Delta Taxes Payable) - Depreciation) / Average
              Total Assets
            - Cash Flow Accruals Ratio = (Net Income - Cash Flow from Operations - Cash Flow
              from Investing) / Average Total Assets

        Where $$Delta$$ is the change over the year.

        The balance sheet version is Sloan's (1996). The cash flow version, earnings minus
        free cash flow, takes the accruals from the cash flow statement instead: Hribar and
        Collins (2002) showed that balance sheet changes misstate accruals when a company
        acquires, divests or discontinues operations (their own measure is earnings before
        extraordinary items minus cash flow from operations), and subtracting the investing
        cash flow as well counts the investment in long-term operating assets as an
        accrual, as the broad accruals of Richardson, Sloan, Soliman and Tuna (2005) do.

        A higher accruals ratio means more of the earnings are not backed by cash, and Sloan links high accruals to
        lower future returns, so values near zero or negative are a sign of high earnings quality. The two versions
        count different things: Hribar and Collins (2002) show that balance sheet changes misstate accruals when a
        company acquires or divests, which the cash flow version avoids, so where they disagree the cash flow version is
        the better guide.

        For more information, see the following papers:

        - Sloan, R.G. (1996). "Do Stock Prices Fully Reflect Information in Accruals and
          Cash Flows about Future Earnings?" The Accounting Review, 71(3), 289-315.
        - Hribar, P. and Collins, D.W. (2002). "Errors in Estimating Accruals: Implications
          for Empirical Research." Journal of Accounting Research, 40(1), 105-134.
        - Richardson, S.A., Sloan, R.G., Soliman, M.T. and Tuna, I. (2005). "Accrual
          Reliability, Earnings Persistence and Stock Prices." Journal of Accounting and
          Economics, 39(3), 437-485.

        Also known as: Sloan ratio, accrual ratio.

        Args:
            trailing (int | None, optional): Sum the flows over this many periods (e.g. 4
                quarters, a trailing twelve months) and compare with the values `trailing`
                periods back, so that with quarterly data every change is year over year.
                Balance sheet items are taken at the period end. The window counts calendar
                periods, so a period without a report makes it NaN. Defaults to None, which
                is 4 for quarterly data (a year) and 1 otherwise; pass 1 for quarterly data
                to compare quarter over quarter.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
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
            pd.DataFrame: Per ticker and period the Balance Sheet Accruals Ratio and the Cash
            Flow Accruals Ratio.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_accruals_ratio()
        ```

        Which returns:

        |      |                              |    2021 |    2022 |    2023 |    2024 |    2025 |
        |:-----|:-----------------------------|--------:|--------:|--------:|--------:|--------:|
        | AAPL | Balance Sheet Accruals Ratio | -0.1047 | -0.0446 | -0.0115 | -0.0285 | -0.108  |
        | AAPL | Cash Flow Accruals Ratio     |  0.0154 |  0      | -0.0489 | -0.0765 | -0.0405 |
        | MSFT | Balance Sheet Accruals Ratio | -0.0687 | -0.1109 | -0.0683 | -0.1017 | -0.0735 |
        | MSFT | Cash Flow Accruals Ratio     |  0.0381 |  0.0401 |  0.0192 |  0.144  |  0.0677 |
        """
        # The scores were estimated on yearly statements, so quarterly data is summed into a
        # year (a trailing twelve months) unless a trailing period is given.
        if trailing is None and self._quarterly:
            trailing = 4
        inputs = self._score_inputs(trailing)
        results = quality_model.get_accruals_ratios(
            current_assets=inputs["Total Current Assets"],
            cash_and_cash_equivalents=inputs["Cash and Cash Equivalents"],
            current_liabilities=inputs["Total Current Liabilities"],
            short_term_debt=inputs["Short Term Debt"],
            tax_payables=inputs["Tax Payables"],
            depreciation_and_amortization=inputs["Depreciation and Amortization"],
            net_income=inputs["Net Income"],
            operating_cash_flow=inputs["Operating Cash Flow"],
            investing_cash_flow=inputs["Cash Flow from Investing"],
            total_assets=inputs["Total Assets"],
            lag=trailing or 1,
        )
        # The balance sheet changes look a year back, by when the trailing sums are complete.
        return self._finish_score(results, rounding, first_columns=trailing or 1)

    @handle_errors
    @transform_result
    def get_discretionary_accruals(
        self,
        method: str = "time_series",
        min_observations: int = 10,
        intercept: bool = False,
        trailing: int | None = None,
        rounding: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the discretionary accruals of the modified Jones model.

        Discretionary accruals are the part of a company's accruals that its change in revenues and its fixed
        assets do not explain, and that is therefore attributed to management's discretion. Jones (1991)
        modelled the accruals a company needs as a function of its change in revenues (working capital moves
        with sales) and its property, plant and equipment (depreciation). Dechow, Sloan and Sweeney (1995)
        subtracted the change in receivables from the change in revenues, because revenue booked on credit can
        itself be managed, and found this modified model the most powerful at detecting earnings management.

        The formula for the modified Jones model is as follows:

            - Total Accruals = (Net Income - Cash Flow from Operations) / Total Assets(t-1)
            - Total Accruals = a_1 * 1 / A(t-1) + a_2 * Delta Revenue / A(t-1) + a_3 * PPE / A(t-1) + e
            - Non Discretionary Accruals = a_1 * 1 / A(t-1) +
              a_2 * (Delta Revenue - Delta Receivables) / A(t-1) + a_3 * PPE / A(t-1)
            - Discretionary Accruals = Total Accruals - Non Discretionary Accruals
            - Discretionary Accruals to Net Income = Discretionary Accruals * A(t-1) / abs(Net Income)

        Where $$A(t-1)$$ is the total assets at the start of the year, Delta Revenue and Delta Receivables the changes
        over the year and PPE the property, plant and equipment at the end of it. The regression of the Total Accruals on
        the scaled inverse assets, revenue change and PPE is the estimation (Jones, 1991). The coefficients $$a_1$$,
        $$a_2$$ and $$a_3$$ are estimated with ordinary least squares without an intercept, as in Jones (1991); with an
        intercept a constant $$a_0$$ is added to the estimation and the Non-Discretionary Accruals (Kothari, Leone and
        Wasley, 2005).

        Large positive discretionary accruals point at earnings that were managed up.

        For more information, see the following papers:

        - Jones, J.J. (1991). "Earnings Management During Import Relief Investigations."
          Journal of Accounting Research, 29(2), 193-228.
        - Dechow, P.M., Sloan, R.G. and Sweeney, A.P. (1995). "Detecting Earnings
          Management." The Accounting Review, 70(2), 193-225.
        - Kothari, S.P., Leone, A.J. and Wasley, C.E. (2005). "Performance Matched
          Discretionary Accrual Measures." Journal of Accounting and Economics, 39(1),
          163-197.
        - Hafzalla, N., Lundholm, R. and Van Winkle, E.M. (2011). "Percent Accruals." The
          Accounting Review, 86(1), 209-236.
        - Hribar, P. and Collins, D.W. (2002). "Errors in Estimating Accruals: Implications
          for Empirical Research." Journal of Accounting Research, 40(1), 105-134.

        Also known as: modified Jones model, abnormal accruals, Jones model, earnings
        management, percent discretionary accruals.

        Referenced against:
        - statsmodels, OLS (time series): https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.OLS.html
        - statsmodels, OLS (with an intercept): https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.OLS.html

        Args:
            method (str, optional): How the coefficients are estimated. Options are: "time_series" (for every year
                on the company's own earlier years, as Jones (1991) and Dechow, Sloan and Sweeney (1995) did, with
                the change in revenues in the estimation and the change in receivables subtracted only for the year
                itself), "cross_section" (per year across the tickers of the Toolkit, with the change in revenues
                minus the change in receivables in the estimation as well, which is meaningful with many companies
                of one industry). Defaults to "time_series".
            min_observations (int, optional): The fewest observations a regression is
                estimated on: earlier years of the company with "time_series", tickers with
                "cross_section". At least the number of coefficients: 3, or 4 with an
                intercept. Defaults to 10, the minimum estimation period of Dechow, Sloan and
                Sweeney (1995).
            intercept (bool, optional): Whether to add a constant to the regression, as
                Kothari, Leone and Wasley (2005) do, in both methods. It removes the average
                level of the accruals from the other coefficients at the cost of a degree of
                freedom (one observation more is needed). Defaults to False, the formulation
                of Jones (1991) and Dechow, Sloan and Sweeney (1995).
            trailing (int | None, optional): Sum the flows over this many periods (e.g. 4
                quarters, a trailing twelve months) and compare with the values `trailing`
                periods back, so that with quarterly data every change is year over year.
                Balance sheet items are taken at the period end. The window counts calendar
                periods, so a period without a report makes it NaN. Defaults to None, which
                is 4 for quarterly data (a year) and 1 otherwise; pass 1 for quarterly data
                to compare quarter over quarter.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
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
            pd.DataFrame: Per ticker and period the Total Accruals, Non-Discretionary
            Accruals and Discretionary Accruals, as a share of the total assets at the start
            of the period, and the Discretionary Accruals to Net Income, the discretionary
            accruals as a share of the absolute net income (Hafzalla, Lundholm and Van Winkle,
            2011). The last three are NaN where fewer than `min_observations` observations are
            available.

        Notes:
        - Total accruals are Net Income minus Cash Flow from Operations, the cash flow form
          of Hribar and Collins (2002) that the Beneish M-Score's Total Accruals to Total
          Assets also uses; Jones (1991) and Dechow, Sloan and Sweeney (1995) derived them
          from balance sheet changes, which misstate them around acquisitions and
          divestitures.
        - Jones (1991) uses gross property, plant and equipment. Where a company's
          statements report no gross amount (Financial Modeling Prep's do not), the net
          amount is used in every year, as switching between the two would move the ratio.
        - The time series design estimates every year on the years before it only (an
          expanding window ending a year earlier), so there is no look-ahead. With the
          default of 10 observations, the first discretionary accruals are in the twelfth
          year of statements (a year for the beginning assets and ten to estimate on), so set
          a `start_date` well over a decade back; the Toolkit's data plan may cover fewer
          years, in which case only the Total Accruals are returned. Lowering
          `min_observations` gives earlier but noisier estimates.
        - The cross-section design uses the companies of the same year, so it needs at
          least `min_observations` tickers that report every input. Kothari, Leone and
          Wasley (2005) estimate it per industry and year with an intercept, which the
          intercept option does.
        - Without an intercept the PPE term carries the average level of the accruals, so a
          company whose PPE intensity or size trends away from its estimation years gets
          discretionary accruals of one sign. In the example below AAPL's and MSFT's PPE
          averaged about 0.11 of their beginning assets in the estimation years and is 0.15
          to 0.17 (AAPL) and 0.24 to 0.45 (MSFT) in the years shown, where their
          discretionary accruals are positive in every year. An intercept removes this
          level bias within the estimation years at the cost of a degree of freedom, and
          gives both companies discretionary accruals of either sign in these years.
        - The expanding window of the time series design starts at the first year loaded,
          so the estimates, and with them the discretionary accruals, depend on the
          `start_date` of the Toolkit.
        - On quarterly data the flows are summed over the trailing twelve months and the
          time series estimation uses the same quarter of earlier years, so that the
          observations do not overlap.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2005-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_discretionary_accruals().loc[:, "2021":]
        ```

        Which returns:

        |      |                                      |    2021 |    2022 |    2023 |    2024 |    2025 |
        |:-----|:-------------------------------------|--------:|--------:|--------:|--------:|--------:|
        | AAPL | Total Accruals                       | -0.0289 | -0.0637 | -0.0384 | -0.0695 |  0.0014 |
        | AAPL | Non-Discretionary Accruals           | -0.1208 | -0.084  | -0.0696 | -0.0707 | -0.0794 |
        | AAPL | Discretionary Accruals               |  0.0919 |  0.0203 |  0.0312 |  0.0012 |  0.0808 |
        | AAPL | Discretionary Accruals to Net Income |  0.3142 |  0.0714 |  0.1135 |  0.0044 |  0.2634 |
        | MSFT | Total Accruals                       | -0.0513 | -0.0488 | -0.0417 | -0.0738 | -0.067  |
        | MSFT | Non-Discretionary Accruals           | -0.1076 | -0.0973 | -0.1047 | -0.0961 | -0.1061 |
        | MSFT | Discretionary Accruals               |  0.0563 |  0.0485 |  0.063  |  0.0223 |  0.039  |
        | MSFT | Discretionary Accruals to Net Income |  0.2769 |  0.2224 |  0.3175 |  0.104  |  0.1964 |
        """
        validate_window("min_observations", min_observations, 4 if intercept else 3)

        # The model was estimated on yearly statements, so quarterly data is summed into a
        # year (a trailing twelve months) unless a trailing period is given.
        if trailing is None and self._quarterly:
            trailing = 4
        inputs = self._score_inputs(trailing)
        lag = trailing or 1
        # Jones (1991) uses gross fixed assets. A company whose statements have no gross
        # amount uses the net amount in every period, as switching between the two would
        # show a change that is not there.
        gross = inputs["Gross Property, Plant and Equipment"]
        fixed_assets = gross.where(
            gross.notna().any(axis=1), inputs["Property, Plant and Equipment"], axis=0
        )
        results = quality_model.get_modified_jones_accruals(
            net_income=inputs["Net Income"],
            operating_cash_flow=inputs["Operating Cash Flow"],
            total_assets=inputs["Total Assets"],
            revenue=inputs["Revenue"],
            accounts_receivable=inputs["Accounts Receivable"],
            property_plant_and_equipment=fixed_assets,
            lag=lag,
            method=method,
            min_observations=min_observations,
            intercept=intercept,
        )
        # Hafzalla, Lundholm and Van Winkle (2011) scale the discretionary accruals by the
        # size of the earnings instead, which separates the companies whose earnings are
        # mostly accruals.
        net_income = inputs["Net Income"].abs()
        results["Discretionary Accruals to Net Income"] = (
            results["Discretionary Accruals"]
            * shift_periods(inputs["Total Assets"], lag)
            / net_income.where(net_income > 0)
        )
        # The accruals are scaled by the assets a year back.
        return self._finish_score(
            results, rounding, first_columns=lag, name="The modified Jones model"
        )

    @handle_errors
    @transform_result
    def get_accrual_components(
        self,
        trailing: int | None = None,
        rounding: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the accrual components of Richardson, Sloan, Soliman and Tuna (2005): which
        changes in the balance sheet make up a company's total accruals, each over the average
        total assets.

        The accrual components of Richardson, Sloan, Soliman and Tuna (2005) show which changes in the balance
        sheet make up a company's total accruals. Sloan (1996) measured the accruals as the change in working
        capital. Richardson et al. widen them to every part of the balance sheet that is not cash, split into
        operating and financial assets and liabilities, and rank the parts by how reliably they can be measured:
        the working capital and non-current operating parts are the least reliable, are the least persistent in
        earnings and predict the lowest future returns when high.

        The components are the asset growth signals of many anomaly studies (Fairfield, Whisenant and Yohn,
        2003, find that the growth in net operating assets predicts lower returns as well as the accruals do).

        The formula for the accrual components is as follows:

            - COA = Current Assets - Cash and Short Term Investments
            - COL = Current Liabilities - Short Term Debt
            - NCOA = Total Assets - Current Assets - Long Term Investments
            - NCOL = Total Liabilities - Current Liabilities - Long Term Debt
            - FINL = Short Term Debt + Long Term Debt + Preferred Stock
            - Change in Working Capital = Delta COA - Delta COL
            - Change in Net Non Current Operating Assets = Delta NCOA - Delta NCOL
            - Change in Net Financial Assets = Delta Short Term Investments + Delta Long Term Investments -
              Delta FINL
            - Total Accruals = Change in Working Capital + Change in Net Non Current Operating
              Assets + Change in Net Financial Assets

        Where COA are the Current Operating Assets, COL the Current Operating Liabilities, NCOA the Non-Current
        Operating Assets, NCOL the Non-Current Operating Liabilities, FINL the Financial Liabilities and Delta
        the change over the year. Every change is over the average of the total assets at the start and the end
        of the year. The total accruals are the change in the common equity other than the cash, the change of
        Total Assets - Total Liabilities - Preferred Stock - Cash, with the short term investments counted as
        financial assets.

        Each component shows how much of the total accruals comes from that part of the balance sheet, scaled by the
        average total assets, so the components add up to the total. Richardson et al. (2005) study how persistent each
        part is in earnings, so the parts are worth reading one by one rather than only through their total. A negative
        component offsets accruals from the other parts, and the total is the figure to compare with the balance sheet
        accruals ratio.

        For more information, see the following papers:

        - Richardson, S.A., Sloan, R.G., Soliman, M.T. and Tuna, I. (2005). "Accrual
          Reliability, Earnings Persistence and Stock Prices." Journal of Accounting and
          Economics, 39(3), 437-485.
        - Sloan, R.G. (1996). "Do Stock Prices Fully Reflect Information in Accruals and
          Cash Flows about Future Earnings?" The Accounting Review, 71(3), 289-315.
        - Fairfield, P.M., Whisenant, J.S. and Yohn, T.L. (2003). "Accrued Earnings and
          Growth: Implications for Future Profitability and Market Mispricing." The Accounting
          Review, 78(1), 353-371.

        Also known as: Richardson accruals, total accruals, change in net operating assets,
        change in working capital, change in net financial assets, balance sheet accruals.

        Args:
            trailing (int | None, optional): The number of periods back the changes are taken
                over. Defaults to None, which is 4 for quarterly data (a year) and 1 otherwise;
                pass 1 for quarterly data to compare quarter over quarter.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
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
            pd.DataFrame: Per ticker and period the changes in the Current Operating Assets,
            Current Operating Liabilities, Working Capital, Non-Current Operating Assets,
            Non-Current Operating Liabilities, Net Non-Current Operating Assets, Short Term
            Investments, Long Term Investments, Financial Liabilities and Net Financial Assets,
            and the Total Accruals, each a decimal of the average total assets.

        Notes:
        - A short or long term investment, debt or preferred stock that is not reported counts
          as none.
        - Richardson et al. measure the components from Compustat items; the statements here
          put leases in the debt where the company does, which makes them financial liabilities.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_accrual_components()
        ```

        Which returns:

        |      |                                             |    2021 |    2022 |    2023 |    2024 |    2025 |
        |:-----|:--------------------------------------------|--------:|--------:|--------:|--------:|--------:|
        | AAPL | Change in Current Operating Assets          |  0.0576 |  0.0424 | -0.0144 |  0.0162 |  0.015  |
        | AAPL | Change in Current Operating Liabilities     |  0.0541 |  0.0654 | -0.0096 |  0.0725 | -0.0282 |
        | AAPL | Change in Working Capital                   |  0.0035 | -0.023  | -0.0049 | -0.0563 |  0.0432 |
        | AAPL | Change in Non-Current Operating Assets      |  0.0267 |  0.0235 |  0.0338 |  0.0336 |  0.036  |
        | AAPL | Change in Non-Current Operating Liabilities | -0.0035 | -0.0119 |  0.002  | -0.011  | -0.012  |
        | AAPL | Change in Net Non-Current Operating Assets  |  0.0301 |  0.0354 |  0.0318 |  0.0446 |  0.048  |
        | AAPL | Change in Short Term Investments            | -0.0748 | -0.0086 |  0.0197 |  0.0101 | -0.0455 |
        | AAPL | Change in Long Term Investments             |  0.08   | -0.0201 | -0.0575 | -0.0253 | -0.038  |
        | AAPL | Change in Financial Liabilities             |  0.0364 | -0.0132 | -0.0255 | -0.0124 | -0.022  |
        | AAPL | Change in Net Financial Assets              | -0.0312 | -0.0155 | -0.0123 | -0.0027 | -0.0614 |
        | AAPL | Total Accruals                              |  0.0025 | -0.0032 |  0.0146 | -0.0144 |  0.0298 |
        | MSFT | Change in Current Operating Assets          |  0.0276 |  0.0309 |  0.0208 |  0.0242 |  0.0219 |
        | MSFT | Change in Current Operating Liabilities     |  0.0379 |  0.0336 |  0.0169 |  0.0377 |  0.0387 |
        | MSFT | Change in Working Capital                   | -0.0103 | -0.0028 |  0.0039 | -0.0135 | -0.0168 |
        | MSFT | Change in Non-Current Operating Assets      |  0.0849 |  0.1285 |  0.0761 |  0.2597 |  0.1324 |
        | MSFT | Change in Non-Current Operating Liabilities |  0.0061 |  0.0089 |  0.0088 |  0.0348 |  0.0326 |
        | MSFT | Change in Net Non-Current Operating Assets  |  0.0788 |  0.1195 |  0.0673 |  0.2248 |  0.0998 |
        | MSFT | Change in Short Term Investments            | -0.0218 | -0.0722 | -0.0367 | -0.0418 |  0.0125 |
        | MSFT | Change in Long Term Investments             |  0.0095 |  0.0026 |  0.0077 |  0.0102 |  0.0009 |
        | MSFT | Change in Financial Liabilities             | -0.0163 | -0.0239 | -0.0065 |  0.0095 | -0.015  |
        | MSFT | Change in Net Financial Assets              |  0.004  | -0.0456 | -0.0225 | -0.0411 |  0.0285 |
        | MSFT | Total Accruals                              |  0.0725 |  0.0711 |  0.0487 |  0.1702 |  0.1115 |
        """
        if trailing is None and self._quarterly:
            trailing = 4
        lag = trailing or 1
        inputs = self._score_inputs(None)
        results = quality_model.get_accrual_components(
            total_assets=inputs["Total Assets"],
            current_assets=inputs["Total Current Assets"],
            current_liabilities=inputs["Total Current Liabilities"],
            total_liabilities=inputs["Total Liabilities"],
            cash_and_short_term_investments=inputs["Cash and Short Term Investments"],
            short_term_investments=inputs["Short Term Investments"],
            long_term_investments=inputs["Long Term Investments"],
            short_term_debt=inputs["Short Term Debt"],
            long_term_debt=inputs["Long Term Debt"],
            preferred_stock=inputs["Preferred Stock"],
            lag=lag,
        )

        return self._finish_score(
            results, rounding, first_columns=lag, name="The accrual components"
        )

    @handle_errors
    @transform_result
    def get_accounting_conservatism(
        self,
        years: int = 3,
        rounding: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the accounting conservatism of Givoly and Hayn (2000): how much of a
        company's losses and write-downs it recognizes before its gains, measured by its
        accumulated negative non-operating accruals.

        Accounting conservatism is the habit of recognizing bad news early (impairments, provisions,
        restructuring charges) and good news only when realized. Those charges are accruals outside the working
        capital, so a company that is conservative keeps negative non-operating accruals for years, while the
        operating accruals reverse with its working capital. Givoly and Hayn (2000) measure conservatism with
        those accumulated non-operating accruals, and found that those of US companies turned increasingly
        negative from the 1980s, a sign of more conservative reporting.

        The formula for the accounting conservatism is as follows:

            - Total Accruals = Net Income + Depreciation and Amortization - Cash Flow from
              Operations
            - Operating Accruals = Delta Accounts Receivable + Delta Inventory + Delta Prepaids -
              Delta Accounts Payable - Delta Taxes Payable
            - Non Operating Accruals = Total Accruals - Operating Accruals
            - Conservatism = -sum(j=0..Y-1, Non Operating Accruals(t-j)) / Average Total Assets
            - Average Total Assets = sum(j=0..Y-1, Total Assets(t-j)) / Y

        Where $$Delta$$ is the change over the year, (t-j) j years earlier and Y the number of years accumulated.

        A higher value means more conservative accounting; a negative value means the
        company booked more non-operating gains than charges over the years.

        For more information, see the following paper:

        - Givoly, D. and Hayn, C. (2000). "The Changing Time-Series Properties of Earnings,
          Cash Flows and Accruals: Has Financial Reporting Become More Conservative?" Journal
          of Accounting and Economics, 29(3), 287-320.

        Also known as: Givoly-Hayn conservatism, negative accruals, non-operating accruals,
        conditional conservatism.

        Args:
            years (int, optional): The number of years the non-operating accruals are
                accumulated over; Givoly and Hayn use 3. Defaults to 3.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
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
            pd.DataFrame: Per ticker the Accounting Conservatism per period, a decimal of the
            average total assets.

        Notes:
        - The window needs `years` years of flows and the year before the first for the
          changes in working capital: set a `start_date` at least `years` + 1 years back.
        - A working capital item that is not reported counts as none.
        - On quarterly data the flows are summed over the trailing twelve months and the years
          of the window are four quarters apart.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2017-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_accounting_conservatism().loc[:, "2021":]
        ```

        Which returns:

        |      |                         |   2021 |   2022 |   2023 |    2024 |   2025 |
        |:-----|:------------------------|-------:|-------:|-------:|--------:|-------:|
        | AAPL | Accounting Conservatism | 0.0554 | 0.0093 | -0.006 | -0.0185 | 0.0447 |
        | MSFT | Accounting Conservatism | 0.0442 | 0.0528 |  0.045 |  0.0445 | 0.0541 |
        """
        validate_window("years", years, 1)
        lag = 4 if self._quarterly else 1
        trailing = lag if self._quarterly else None
        inputs = self._score_inputs(trailing)
        balance = self._balance_sheet_statement

        conservatism = quality_model.get_conservatism(
            net_income=inputs["Net Income"],
            depreciation_and_amortization=inputs["Depreciation and Amortization"],
            operating_cash_flow=inputs["Operating Cash Flow"],
            accounts_receivable=inputs["Accounts Receivable"],
            inventory=inputs["Inventory"],
            prepaids=self._rows(balance, "Prepaids"),
            accounts_payable=self._rows(balance, "Accounts Payable"),
            tax_payables=inputs["Tax Payables"],
            total_assets=inputs["Total Assets"],
            years=years,
            lag=lag,
        )

        return self._finish_score(
            {"Accounting Conservatism": conservatism},
            rounding,
            first_columns=lag * years,
            name="The accounting conservatism",
        )

    @handle_errors
    def get_benford_score(
        self,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate how closely the first digits of a company's reported numbers follow
        Benford's law, a test of whether its financial statements look manipulated or in error.

        Benford's law describes how first digits are spread in many sets of naturally occurring numbers, such
        as the items of financial statements: the first digit is far more often small than large, a 1 in 30.1%
        of the numbers and a 9 in only 4.6%, a share of log10(1 + 1/d) for digit d (Benford, 1938). Numbers
        that were made up, rounded to targets or misstated tend to be spread more evenly, which makes the law a
        test of whether financial statements look manipulated or in error.

        Amiram, Bozanic and Rouen (2015) call the mean absolute deviation of the first digits of all of a
        company's statement items in a year its Financial Statement Divergence (FSD) score, and find it higher
        before restatements and for companies with lower-quality earnings. Nigrini (2012) gives the ranges of
        the deviation that conform to the law.

        The formula for the Benford score is as follows:

            - Expected Share_d = ln(1 + 1 / d) / ln(10)
            - Mean Absolute Deviation = sum(d=1..9, abs(Actual Share_d - Expected Share_d)) / 9
            - Kolmogorov Smirnov Statistic = max(abs(sum(j=1..d, Actual Share_j) -
              sum(j=1..d, Expected Share_j)))
            - Critical Value = 1.36 / sqrt(N)

        Where the first digit d runs from 1 to 9, the maximum runs over d, the Mean Absolute Deviation is the
        FSD Score, and N is the number of items. The Critical Value is the Kolmogorov-Smirnov statistic above
        which the digits depart from Benford's law at the 5% level.

        A higher Mean Absolute Deviation means the first digits of the company's items depart further from Benford's
        law, which Amiram, Bozanic and Rouen link to restatements and lower earnings quality. A Kolmogorov-Smirnov
        statistic above its critical value means the digits depart from the law at the 5% level, and the critical
        value shrinks as the number of items grows, so a company with many items is flagged for smaller departures. A
        departure is a reason to look at the statements, not evidence of misstatement.

        For more information, see the following papers and book:

        - Benford, F. (1938). "The Law of Anomalous Numbers." Proceedings of the American
          Philosophical Society, 78(4), 551-572.
        - Nigrini, M.J. (2012). Benford's Law: Applications for Forensic Accounting, Auditing,
          and Fraud Detection. Wiley.
        - Amiram, D., Bozanic, Z. and Rouen, E. (2015). "Financial Statement Errors: Evidence
          from the Distributional Properties of Financial Statement Numbers." Review of
          Accounting Studies, 20(4), 1540-1593.

        Also known as: Benford's law, first digit test, FSD score, financial statement
        divergence, digit analysis.

        Args:
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per ticker and period the number of Items, the Mean Absolute Deviation
            (FSD Score), the Kolmogorov-Smirnov Statistic and its Critical Value.

        Notes:
        - Every item of the balance sheet, income statement and cash flow statement of the
          period counts, as in Amiram et al., with the absolute value of negative items. Items
          below 1 (per-share amounts in cents, ratios) and zeros are left out.
        - A year of statements holds about a hundred numbers, too few for Nigrini's (2012)
          conformity ranges of the mean absolute deviation (0.006, 0.012 and 0.015 for first
          digits), which were set for large sets of numbers and which nearly every company
          exceeds at this size. The Kolmogorov-Smirnov test, which Amiram et al. use as well,
          takes the number of items into account; the FSD score is meant to be compared across
          companies and years.
        - The subtotals of the statements are sums of their items; Amiram et al. use all of
          the items in the same way.
        - Translating the statements into another currency (`convert_currency`) multiplies
          every number by one rate, to which Benford's law is invariant on the whole, but it
          changes the digits of each number.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_benford_score()
        ```

        Which returns:

        |      |                              |     2021 |     2022 |     2023 |     2024 |     2025 |
        |:-----|:-----------------------------|---------:|---------:|---------:|---------:|---------:|
        | AAPL | Items                        |  97      |  99      |  97      |  95      |  95      |
        | AAPL | Mean Absolute Deviation      |   0.0313 |   0.0315 |   0.0361 |   0.0264 |   0.032  |
        | AAPL | Kolmogorov-Smirnov Statistic |   0.1217 |   0.0828 |   0.0701 |   0.0806 |   0.0767 |
        | AAPL | Critical Value               |   0.1381 |   0.1367 |   0.1381 |   0.1395 |   0.1395 |
        | MSFT | Items                        | 103      | 103      | 103      | 104      | 103      |
        | MSFT | Mean Absolute Deviation      |   0.0318 |   0.0279 |   0.0393 |   0.028  |   0.0305 |
        | MSFT | Kolmogorov-Smirnov Statistic |   0.0888 |   0.0878 |   0.0684 |   0.0613 |   0.0403 |
        | MSFT | Critical Value               |   0.134  |   0.134  |   0.134  |   0.1334 |   0.134  |
        """
        statements = pd.concat(
            [
                self._balance_sheet_statement,
                self._income_statement,
                self._cash_flow_statement,
            ]
        )
        results: dict[str, pd.DataFrame] = {}
        for ticker in self._tickers:
            if ticker not in statements.index.get_level_values(0):
                continue
            items = statements.loc[ticker]
            for period in items.columns:
                statistics = quality_model.get_benford_statistics(items[period])
                for metric, value in statistics.items():
                    results.setdefault(
                        metric,
                        pd.DataFrame(
                            index=self._tickers, columns=items.columns, dtype=float
                        ),
                    ).loc[ticker, period] = value

        # A period without any reported item has no score.
        results = {metric: frame.astype(float) for metric, frame in results.items()}
        results["Items"] = results["Items"].where(
            results["Mean Absolute Deviation"].notna()
        )

        return self._finish_score(results, rounding, first_columns=0)

    @handle_errors
    @transform_result
    def get_earnings_consistency(
        self,
        window: int = 4,
        diluted: bool = True,
        rounding: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate how steadily a company's earnings per share grow: the number of periods in
        a row they rose against a year earlier, and how consistent their changes were.

        Earnings consistency describes how steadily a company's earnings per share grow: how many periods in a
        row they rose against a year earlier, and how consistent their changes were. Loh and Warachka (2012)
        find that investors underreact to a streak of good earnings news, so that companies whose earnings rose
        for several quarters in a row keep earning higher returns, and Alwathainani (2009) that companies whose
        earnings grew consistently over the past years outperform those whose growth was erratic. Both are
        momentum signals of the earnings rather than the price.

        The formula for the earnings consistency is as follows:

            - Delta EPS = EPS - EPS(t-k)
            - Earnings Increase Streak = min(Earnings Increase Streak(t-1) + 1, 8) if Delta EPS > 0
            - Earnings Increase Streak = 0 if Delta EPS <= 0
            - Earnings Consistency = mean(Delta EPS) / mean(abs(Delta EPS))

        Where EPS(t-k) is the EPS a year earlier, so the streak counts the consecutive periods up to t with a
        rise, up to 8. The means run over the window of years up to t, so the consistency runs from -1 (every
        change a decline) to 1 (every change an increase).

        A higher earnings consistency means the changes in EPS over the window were more often rises on balance: 1 when
        every change is an increase, -1 when every change is a decline, and values near zero where rises and falls
        offset each other. The streak is capped at 8 periods and resets to zero at the first period without a rise, so a
        long run reads as 8. Read the two together, since the streak looks only at the latest run of rises while the
        consistency looks at the whole window.

        For more information, see the following papers:

        - Loh, R.K. and Warachka, M. (2012). "Streaks in Earnings Surprises and the
          Cross-Section of Stock Returns." Management Science, 58(7), 1305-1321.
        - Alwathainani, A.M. (2009). "Consistency of Firms' Past Financial Performance
          Measures and Future Returns." The British Accounting Review, 41(3), 184-196.

        Also known as: earnings streak, number of earnings increases, earnings consistency,
        consecutive earnings increases.

        Args:
            window (int, optional): The number of years of changes in the consistency.
                Defaults to 4 (48 months, as Alwathainani).
            diluted (bool, optional): Whether to use the diluted earnings per share, which
                falls back on the basic earnings per share where the statements do not report
                it. Defaults to True.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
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
            pd.DataFrame: Per ticker and period the Earnings Increase Streak and the Earnings
            Consistency.

        Notes:
        - A period with an unknown change is NaN and starts the streak again.
        - With quarterly statements every quarter is compared with the same quarter a year
          earlier, as in the papers.
        - The streak counts from the first change the statements allow, so it reaches its
          true length only when the `start_date` lies before the streak began; it is at most 8,
          as in Loh and Warachka.
        - The consistency needs `window` years of changes, the `start_date` `window` + 1 years
          back.
        - A period whose earnings did not change neither extends the streak nor counts as a
          decline in the consistency's numerator.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2016-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_earnings_consistency().loc[:, "2021":]
        ```

        Which returns:

        |      |                          |   2021 |   2022 |   2023 |   2024 |   2025 |
        |:-----|:-------------------------|-------:|-------:|-------:|-------:|-------:|
        | AAPL | Earnings Increase Streak | 2      | 3      |      4 | 0      | 1      |
        | AAPL | Earnings Consistency     | 0.994  | 0.9937 |      1 | 0.9655 | 0.9487 |
        | MSFT | Earnings Increase Streak | 3      | 4      |      5 | 6      | 7      |
        | MSFT | Earnings Consistency     | 0.6818 | 1      |      1 | 1      | 1      |
        """
        validate_window("window", window, 1)
        lag = 4 if self._quarterly else 1
        earnings_per_share = self._rows(self._income_statement, "EPS")
        if diluted:
            earnings_per_share = self._rows(
                self._income_statement, "EPS Diluted"
            ).combine_first(earnings_per_share)
        results = quality_model.get_earnings_consistency(
            earnings_per_share, window=window, lag=lag
        )

        return self._finish_score(
            results, rounding, first_columns=lag, name="The earnings consistency"
        )
