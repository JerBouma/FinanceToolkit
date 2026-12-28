"""Profitability Models Module"""

__docformat__ = "google"

from typing import Literal

import pandas as pd

from financetoolkit.helpers import (
    calendar_periods,
    check_trailing,
    slice_periods,
    trailing_mean,
    trailing_sum,
)
from financetoolkit.models.profitability import dupont_model, growth_model
from financetoolkit.ratios import profitability_model, valuation_model
from financetoolkit.ratios.helpers import unreported_as_missing
from financetoolkit.utilities.dataframe_model import filter_shown_columns
from financetoolkit.utilities.error_model import (
    InvalidArgumentError,
    check_option,
    handle_errors,
)
from financetoolkit.utilities.sources_model import track_sources
from financetoolkit.utilities.statistics_model import (
    apply_rounding,
    calculate_growth,
    calculate_standardization,
    drop_non_finite,
    finalize_dataset,
    shift_periods,
)
from financetoolkit.utilities.transform_model import (
    transform_result,
    transform_time_series,
)

# ruff: noqa: E501


@check_trailing
@filter_shown_columns
@track_sources
class ProfitabilityModels:
    """
    Return decompositions and growth: the DuPont analyses, the Nissim-Penman decomposition, the return decomposition and the sustainable and internal growth rates.
    """

    @handle_errors
    def get_dupont_analysis(
        self,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        trailing: int | None = None,
        method: Literal["standard", "extended"] = "standard",
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Perform a Dupont analysis to breakdown the return on equity (ROE) into its components.

        The DuPont decomposition writes the return on equity (ROE) as a product of ratios that each stand for one
        driver. The return on equity says how much a company earns on the capital of its shareholders, but not how
        it earns it; the decomposition, named after the DuPont Corporation, traces a change in the return to the
        margin, the use of the assets or the leverage behind it.

        The value of the decomposition is in comparing the factors with peers and over time: two companies can
        earn the same return on equity, one through its asset turnover and the other through its margin or its
        leverage. Soliman (2008) found that the components carry information about future profitability that the
        return on equity alone does not.

        The DuPont Analysis splits the return on equity into three factors: the Net Profit Margin (profitability),
        the Asset Turnover (efficiency) and the Equity Multiplier (leverage).

        The formula for the DuPont Analysis multiplies the share of revenue kept as net income, the revenue earned
        per unit of assets and the assets financed per unit of equity, with the Total Assets and the Total
        Shareholder Equity averaged over the period:

        - Net Profit Margin = Net Income / Revenue
        - Asset Turnover = Revenue / Average Total Assets
        - Equity Multiplier = Average Total Assets / Average Total Shareholder Equity
        - ROE = Net Profit Margin * Asset Turnover * Equity Multiplier

        A rising return on equity driven only by the Equity Multiplier, for example through share buybacks that
        shrink the equity, comes from leverage rather than from the margin or the turnover, and with negative
        equity the decomposition stops being meaningful.

        The Extended DuPont Analysis splits the Net Profit Margin of the three-factor analysis further into the Tax
        Burden, the Interest Burden and the Operating Profit Margin, so that the effect of taxation, of financing
        costs and of operating performance on the return on equity can be read separately.

        The formula for the Extended DuPont Analysis multiplies five factors: the share of operating income left
        after interest, the share of pre-tax income left after tax, the operating income per unit of revenue, the
        revenue earned per unit of assets and the assets financed per unit of equity, with the Total Assets and the
        Total Shareholder Equity averaged over the period:

        - Interest Burden Ratio = Income Before Tax / Operating Income
        - Tax Burden Ratio = Net Income / Income Before Tax
        - Operating Profit Margin = Operating Income / Revenue
        - Asset Turnover = Revenue / Average Total Assets
        - Equity Multiplier = Average Total Assets / Average Total Shareholder Equity
        - ROE = Interest Burden Ratio * Tax Burden Ratio * Operating Profit Margin * Asset Turnover * Equity Multiplier

        An Interest Burden Ratio of 1 means no net interest expense, and it falls as interest costs rise; the Tax
        Burden Ratio is one minus the effective tax rate. The first three factors multiply back to the Net Profit
        Margin, so both analyses give the same return on equity. As with the three-factor analysis, a return on
        equity that rises through the Equity Multiplier alone comes from leverage, and with negative equity the
        decomposition stops being meaningful.

        Also known as:
        - DuPont Analysis: DuPont, three-factor DuPont, ROE decomposition, ROE breakdown, DuPont identity
        - Extended DuPont Analysis: five-factor DuPont, five-step DuPont, extended ROE decomposition

        For more information, see the following sources:

        - DuPont Analysis, Extended DuPont Analysis: CFA Institute (2020). "International Financial Statement
          Analysis." 4th edition, Wiley, chapter "Financial Analysis Techniques".
        - DuPont Analysis, Extended DuPont Analysis: Soliman, M.T. (2008). "The Use of DuPont Analysis by Market
          Participants." The Accounting Review, 83(3), 823-853.

        Args:
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the values. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            trailing (int | None, optional): The number of periods to sum flows (income statement items)
                over, with the Total Assets and Total Shareholder Equity averaged over the trailing + 1
                period ends that open and close those periods, so trailing=1 equals the default average
                of the opening and closing balance. E.g. 4 with quarterly data gives the trailing twelve
                months (TTM). The window counts calendar periods, so a period without a report makes it
                NaN. Defaults to None.
            method (str, optional): Options are: "standard" (DuPont Analysis, the three-factor decomposition),
                "extended" (Extended DuPont Analysis, the five-factor decomposition). Defaults to "standard".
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
            pd.DataFrame: DataFrame containing Dupont analysis results, including Net Profit Margin, Asset
                          Turnover, Equity Multiplier, and the calculated ROE values. In
                          the extended analysis the Interest Burden Ratio, Tax Burden Ratio and Operating
                          Profit Margin take the place of the Net Profit Margin.

        Notes:
            - The Net Profit Margin is the ratio of Net Income to Total Revenue, indicating the percentage
            of revenue that translates into profit.
            - The Interest Burden Ratio (Income Before Tax / Operating Income) measures how much of
            operating profit survives the cost of debt financing. It equals 1 for a company with no
            net interest expense and falls as interest costs rise.
            - The Tax Burden Ratio (Net Income / Income Before Tax) measures how much of pre-tax
            profit survives taxation, i.e. it equals ($$1 - Effective Tax Rate$$).
            - The Operating Profit Margin measures operating performance before financing and tax
            effects.
            - Asset Turnover measures the efficiency of a company's use of its assets to generate sales
            revenue.
            - The Equity Multiplier measures financial leverage, the use of debt to finance a company's
            operations, which can amplify returns as well as risks.
            - The equity is the Total Shareholder Equity, which excludes minority interests, as the
            Net Income is the income attributable to the shareholders; this is the Return on Equity
            of the Ratios module.
            - Multiplying the Interest Burden Ratio, Tax Burden Ratio and Operating Profit Margin back
            together reproduces the Net Profit Margin, so both decompositions resolve to the same ROE.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["GOOGL"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_dupont_analysis()
        ```

        Which returns:

        |                   |   2021 |   2022 |   2023 |   2024 |   2025 |
        |:------------------|-------:|-------:|-------:|-------:|-------:|
        | Net Profit Margin | 0.2951 | 0.212  | 0.2401 | 0.286  | 0.3281 |
        | Asset Turnover    | 0.759  | 0.7807 | 0.8009 | 0.821  | 0.7706 |
        | Equity Multiplier | 1.4317 | 1.4269 | 1.4228 | 1.4013 | 1.4122 |
        | Return on Equity  | 0.3207 | 0.2362 | 0.2736 | 0.3291 | 0.357  |
        """
        check_option("method", method, ("standard", "extended"))

        # The balances are averaged over the period ends that open and close the (trailing) periods,
        # as in the Return on Equity, Asset Turnover and Return on Assets of the Ratios module, so
        # that the components multiply to the Return on Equity that module reports.
        period_ends = (trailing or 1) + 1
        income = self._income_statement
        balance = self._balance_sheet_statement
        net_income = trailing_sum(income.loc[:, "Net Income", :], trailing)
        revenue = trailing_sum(income.loc[:, "Revenue", :], trailing)
        average_total_assets = trailing_mean(
            balance.loc[:, "Total Assets", :], period_ends
        )
        average_total_equity = trailing_mean(
            balance.loc[:, "Total Shareholder Equity", :], period_ends
        )

        if method == "extended":
            dupont_analysis = dupont_model.get_extended_dupont_analysis(
                operating_income=trailing_sum(
                    income.loc[:, "Operating Income", :], trailing
                ),
                income_before_tax=trailing_sum(
                    income.loc[:, "Income Before Tax", :], trailing
                ),
                net_income=net_income,
                total_revenue=revenue,
                average_total_assets=average_total_assets,
                average_total_equity=average_total_equity,
            )
        else:
            dupont_analysis = dupont_model.get_dupont_analysis(
                net_income, revenue, average_total_assets, average_total_equity
            )

        # A period without revenue (or equity) has no margin (or multiplier): NaN like any
        # other undefined ratio rather than infinite.
        dupont_analysis = drop_non_finite(dupont_analysis)

        # The steps run before the growth, as in every other method.
        if transform:
            dupont_analysis = transform_time_series(dupont_analysis, transform).round(
                rounding if rounding is not None else self._rounding
            )

        if growth:
            dupont_analysis = calculate_growth(
                dataset=dupont_analysis,
                lag=lag,
                rounding=rounding if rounding is not None else self._rounding,
                axis="columns",
            )
        else:
            dupont_analysis = apply_rounding(
                dupont_analysis, rounding if rounding is not None else self._rounding
            )

        if standardize:
            dupont_analysis = calculate_standardization(
                dataset=slice_periods(
                    dupont_analysis, self._start_date, self._end_date
                ),
                rounding=rounding if rounding is not None else self._rounding,
                axis="columns",
            )

        if len(self._tickers) == 1:
            dupont_analysis = dupont_analysis.droplevel(level=0)

        return slice_periods(dupont_analysis, self._start_date, self._end_date)

    @handle_errors
    def get_nissim_penman_decomposition(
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
        Perform the Nissim and Penman (2001) decomposition of the return on common equity (ROCE)
        into the return on the operations and the effect of how they are financed.

        The Nissim and Penman (2001) decomposition splits the return on common equity (ROCE) into the return
        the operations earn and the effect of how they are financed. Where the DuPont analyses split the return
        on equity into margins, turnover and an equity multiplier that mixes operating and financing
        liabilities, Nissim and Penman separate the operating activities from the financing activities.

        The return on common equity then becomes the return on net operating assets (RNOA) plus a leverage
        effect: the financial leverage (FLEV) times the spread between the RNOA and the net borrowing cost
        (NBC). Borrowing raises the return on equity only while the operations earn more than the debt costs,
        and a company with net financial assets (negative FLEV) has a return on equity below its RNOA when its
        financial assets earn less than its operations.

        The formula for the Nissim and Penman decomposition is as follows:

            - Net Financial Expense = (Interest Expense - Interest Income) * (1 - Effective Tax Rate)
            - Operating Income = Net Income + Net Financial Expense
            - Net Financial Obligations = Total Debt + Preferred Stock - Cash and Short Term Investments -
              Long Term Investments
            - Common Equity = Total Shareholder Equity - Preferred Stock
            - Net Operating Assets = Net Financial Obligations + Common Equity
            - RNOA = Operating Income / Average Net Operating Assets
            - NBC = Net Financial Expense / Average Net Financial Obligations
            - Spread = RNOA - NBC
            - FLEV = Average Net Financial Obligations / Average Common Equity
            - Leverage Effect = FLEV * Spread
            - ROCE = RNOA + Leverage Effect

        Where RNOA is the Return on Net Operating Assets, NBC the Net Borrowing Cost, FLEV the Financial
        Leverage and ROCE the Return on Common Equity.

        The return on net operating assets is in turn the product of the margin and the turnover of the
        operations, with PM the Operating Profit Margin and ATO the Net Operating Asset Turnover. Soliman (2008)
        finds that the changes in the two predict future changes in the RNOA and stock returns that analysts
        and investors only partly anticipate.

        The formula for the margin and the turnover is as follows:

            - PM = Operating Income / Revenue
            - ATO = Revenue / Average Net Operating Assets
            - RNOA = PM * ATO

        The balance sheet is split into operating and financial items:

            - Financial assets: the cash and cash equivalents, the short term investments and the
            long term investments. Nissim and Penman treat the marketable securities as financial;
            the long term investments of the statements are mostly those securities (Apple's long
            term marketable securities), but also hold equity method stakes (Coca-Cola's bottlers),
            which Nissim and Penman count as operating and which are financial here.
            - Financial obligations: the Total Debt, which holds the short and long term debt and
            the lease obligations (capital leases are debt in Nissim and Penman), and the preferred
            stock, which Nissim and Penman treat as a financial claim.
            - Common equity: the Total Shareholder Equity minus the preferred stock.
            - Operating: everything else, so the net operating assets are the net financial
            obligations plus the common equity (the operating assets minus the operating
            liabilities and the minority interest).

        A positive leverage effect means the borrowing added to the return on common equity, which holds only while the
        RNOA stays above the net borrowing cost. A negative FLEV, from net financial assets, makes the leverage effect a
        drag whenever the RNOA is above that cost, that is, whenever those assets earn less than the operations. The
        margin and turnover split shows which part of the RNOA moved: the margin shows what the operations keep from
        each unit of revenue, and the turnover how much revenue each unit of net operating assets generates.

        Also known as: Nissim-Penman decomposition, ROCE decomposition, advanced DuPont analysis.

        For more information, see the following papers:

        - Nissim, D. and Penman, S.H. (2001). "Ratio Analysis and Equity Valuation: From Research to
          Practice." Review of Accounting Studies, 6(1), 109-154.
        - Soliman, M.T. (2008). "The Use of DuPont Analysis by Market Participants." The Accounting
          Review, 83(3), 823-853.

        Args:
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the values. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            trailing (int | None, optional): The number of periods to sum the income statement items
                over, with the balance sheet items averaged over the trailing + 1 period ends that
                open and close those periods, as in the Ratios module. E.g. 4 with quarterly data
                gives the trailing twelve months (TTM). The window counts calendar periods, so a
                period without a report makes it NaN. Defaults to None, which uses single-period
                flows over the average of the opening and closing balance.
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
            pd.DataFrame: DataFrame containing the Operating Profit Margin and Net Operating Asset
                Turnover, whose product is the Return on Net Operating Assets, the Net Borrowing
                Cost, the Spread, the Financial Leverage, the Leverage Effect and the Return on Common
                Equity per ticker and period.

        Notes:
            - The changes in the margin and the turnover that Soliman (2008) studies are the result
              with growth or a "diff" transform.
            - The Return on Common Equity equals Net Income / Average Common Equity exactly, as the
            net operating assets are the net financial obligations plus the common equity and the
            operating income the net income plus the net financial expense. It differs from the
            Return on Equity of the Ratios module only by the preferred stock, which that ratio
            keeps in the equity.
            - Nissim and Penman add the minority interest to the net operating assets and its share
            of the income to the operating income, and multiply the decomposition by a minority
            sharing ratio. The statements give no minority share of the income, so the minority
            interest is deducted from the net operating assets instead: the operating income and
            the net operating assets are both the share of the parent's shareholders, and the
            decomposition adds up without a sharing ratio.
            - Nissim and Penman use the comprehensive income to common shareholders; the net
            income here leaves out the other comprehensive income (such as currency translation
            differences). The net financial expense is taxed at the effective tax rate (bounded to
            [0, 1], 0 for a pre-tax loss) instead of the marginal statutory rate, and holds no
            preferred dividends, which the statements do not report.
            - Missing data is treated in two ways. A short or long term investment, preferred
            stock or interest income that is not reported is absent and counts as zero (a company
            with debt but no interest income is normal). A period with neither an interest
            expense nor an interest income (both missing or zero, as in Apple's statements from
            fiscal 2024) has an unknown net financial expense rather than a zero one, so the
            Return on Net Operating Assets, the Net Borrowing Cost, the Spread, the Leverage
            Effect and the Return on Common Equity are NaN for that period (and every trailing
            window that holds it); the Financial Leverage remains.
            - The Return on Net Operating Assets, the Net Borrowing Cost and the Financial Leverage
            are also available as `Toolkit.ratios.get_return_on_net_operating_assets`,
            the net borrowing cost and the financial leverage.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["KO"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_nissim_penman_decomposition()
        ```

        Which returns:

        |                                |   2021 |   2022 |   2023 |   2024 |   2025 |
        |:-------------------------------|-------:|-------:|-------:|-------:|-------:|
        | Operating Profit Margin        | 0.2797 | 0.2301 | 0.2454 | 0.2374 | 0.2883 |
        | Net Operating Asset Turnover   | 1.1118 | 1.2146 | 1.303  | 1.2954 | 1.169  |
        | Return on Net Operating Assets | 0.311  | 0.2795 | 0.3197 | 0.3076 | 0.337  |
        | Net Borrowing Cost             | 0.0765 | 0.0299 | 0.0508 | 0.0497 | 0.057  |
        | Spread                         | 0.2345 | 0.2496 | 0.2689 | 0.2579 | 0.28   |
        | Financial Leverage             | 0.644  | 0.5033 | 0.4032 | 0.4304 | 0.4383 |
        | Leverage Effect                | 0.151  | 0.1256 | 0.1085 | 0.111  | 0.1227 |
        | Return on Common Equity        | 0.462  | 0.4051 | 0.4282 | 0.4186 | 0.4597 |
        """
        income = self._income_statement
        balance = self._balance_sheet_statement
        # The short and long term investments, the preferred stock and the interest income count
        # as zero where they are not reported (they are absent); a period without any data stays
        # NaN through the Total Debt, the equity and the interest expense.
        preferred_stock = self._rows(balance, "Preferred Stock").fillna(0)
        net_financial_obligations = profitability_model.get_net_financial_obligations(
            self._rows(balance, "Total Debt"),
            preferred_stock,
            self._rows(balance, "Cash and Cash Equivalents").add(
                self._rows(balance, "Short Term Investments"), fill_value=0
            ),
            self._rows(balance, "Long Term Investments").fillna(0),
        )
        common_equity = (
            self._rows(balance, "Total Shareholder Equity") - preferred_stock
        )

        interest_income = self._rows(income, "Interest Income").fillna(0)
        interest_expense = self._rows(income, "Interest Expense")
        # Interest income alone may be absent, but without either interest row the net financial
        # expense is unknown, not zero: those periods are NaN before the trailing sums.
        interest_expense = interest_expense.where(
            (interest_expense.fillna(0) != 0) | (interest_income != 0)
        )

        net_financial_expense = profitability_model.get_net_financial_expense(
            trailing_sum(interest_expense, trailing),
            trailing_sum(interest_income, trailing),
            trailing_sum(self._rows(income, "Income Tax Expense"), trailing),
            trailing_sum(self._rows(income, "Income Before Tax"), trailing),
        )

        # The balances are averaged over the period ends that open and close the (trailing)
        # periods, as the Ratios module does, so the components equal those ratios.
        balance_periods = trailing + 1 if trailing else 2
        nissim_penman_decomposition = drop_non_finite(
            dupont_model.get_nissim_penman_decomposition(
                net_income=trailing_sum(self._rows(income, "Net Income"), trailing),
                net_financial_expense=net_financial_expense,
                average_net_financial_obligations=trailing_mean(
                    net_financial_obligations, balance_periods
                ),
                average_common_equity=trailing_mean(common_equity, balance_periods),
                revenue=trailing_sum(self._rows(income, "Revenue"), trailing),
            )
        )

        # The steps run before the growth, as in every other method.
        if transform:
            nissim_penman_decomposition = apply_rounding(
                transform_time_series(nissim_penman_decomposition, transform),
                rounding if rounding is not None else self._rounding,
            )

        if growth:
            nissim_penman_decomposition = calculate_growth(
                dataset=nissim_penman_decomposition,
                lag=lag,
                rounding=rounding if rounding is not None else self._rounding,
                axis="columns",
            )
        else:
            nissim_penman_decomposition = apply_rounding(
                nissim_penman_decomposition,
                rounding if rounding is not None else self._rounding,
            )

        if standardize:
            nissim_penman_decomposition = calculate_standardization(
                dataset=slice_periods(
                    nissim_penman_decomposition, self._start_date, self._end_date
                ),
                rounding=rounding if rounding is not None else self._rounding,
                axis="columns",
            )

        if len(self._tickers) == 1:
            nissim_penman_decomposition = nissim_penman_decomposition.droplevel(level=0)

        return slice_periods(
            nissim_penman_decomposition, self._start_date, self._end_date
        )

    @handle_errors
    @transform_result
    def get_return_decomposition(
        self,
        lag: int | None = None,
        diluted: bool = True,
        trailing: int | None = None,
        logarithmic: bool = False,
        rounding: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        The Return Decomposition splits the share price return over a window into the growth of
        the Earnings per Share and the change of the Price-to-Earnings ratio.

        The return decomposition separates the two sources of a share's price return over a window: the growth
        of its Earnings per Share and the change of the multiple investors pay for those earnings, the
        Price-to-Earnings ratio. Adding the dividends paid over the window gives the total return.

        Since the share price equals the Earnings per Share times the P/E ratio, the price
        relative over a window is the product of the earnings relative and the multiple
        relative, which is the earnings and valuation split of equity returns used in return
        attribution (e.g. Bogle, "Common Sense on Mutual Funds").

        The formula for the return decomposition is as follows:

            - 1 + Price Return = (1 + EPS Growth) * (1 + PE Change)
            - EPS Growth = EPS / EPS(t-k) - 1
            - PE Change = (Price / EPS) / (Price(t-k) / EPS(t-k)) - 1
            - Window Dividends = sum(j=0..k-1, Dividends per Share(t-j))
            - Dividend Return = Window Dividends / Price(t-k)
            - Total Return = Price Return + Dividend Return

        Where the window spans k periods, so Price(t-k) and EPS(t-k) are those at its start, PE Change is the
        change of the P/E ratio and Window Dividends the Dividends per Share paid over the window.

        In logarithmic form the parts are log returns that add up.

        The formula for the logarithmic form is as follows:

            - ln(1 + Total Return) = ln(1 + EPS Growth) + ln(1 + PE Change) + ln(1 + Window Dividends / Price)

        A share can rise because the company earned more or because investors paid more for the same earnings: a share
        whose earnings beat expectations but whose price fell because its multiple contracted is the case the split is
        for. Read the EPS growth and the P/E change together, since the price return is their product and a large gain
        in one can be cancelled by a fall in the other. The dividend return is added on top, so the total return can
        be positive when the price return is slightly negative.

        Also known as: earnings and multiple decomposition, P/E expansion and contraction,
        multiple expansion, return attribution by earnings growth and re-rating.

        For more information, see the following book:

        - Bogle, J.C. (1999). "Common Sense on Mutual Funds: New Imperatives for the Intelligent
          Investor." Wiley.

        Args:
            lag (int | None, optional): The number of periods the window spans. Defaults to None,
                which compares each period with the same period a year earlier: 1 with annual
                data and 4 with quarterly data.
            diluted (bool, optional): Whether to use the diluted Earnings per Share. Defaults to
                True.
            trailing (int | None, optional): The number of periods to sum the Net Income over
                (and average the shares over). The window counts calendar periods, so a period
                without a report makes it NaN. Defaults to None, which uses the trailing twelve
                months (4 quarters) with quarterly data and single years with annual data, as
                the P/E ratio does.
            logarithmic (bool, optional): Whether to return log returns, which add up, instead of
                simple returns, which multiply. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the Toolkit (4 unless set otherwise).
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
            pd.DataFrame: The Price Return, EPS Growth, P/E Change, Dividend Return and Total
            Return per ticker (rows) and period (columns), as decimals.

        Notes:
        - The window of k periods is the lag.
        - The share price is the traded Close (adjusted for splits, not for dividends) at the end
        of each fiscal period, and the Earnings per Share is the Net Income over the weighted
        average (diluted) shares, as in `ratios.get_earnings_per_share`.
        - The P/E ratio has no meaning when the earnings are zero or negative, so the EPS Growth
          and P/E Change are NaN when the Earnings per Share at either end of the window is not
          positive. The Price Return, Dividend Return and Total Return remain; the growth of the
          earnings themselves is the growth of `ratios.get_earnings_per_share`.
        - Dividends are added as paid, without reinvestment, so the Total Return differs slightly
        from a return on the dividend-adjusted price.
        - The price is the close on the last trading day of each fiscal period (the filing day
        with `point_in_time`), the date the earnings reported for it run up to, and the dividends
        are those paid between two such days. The calendar period's close and dividends are
        used where the daily prices do not reach those days.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AMD", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_return_decomposition()
        ```

        Which returns:

        |      |                 |    2022 |    2023 |    2024 |    2025 |
        |:-----|:----------------|--------:|--------:|--------:|--------:|
        | AMD  | Price Return    | -0.5568 |  1.2759 | -0.1507 |  0.7173 |
        | AMD  | EPS Growth      | -0.6734 | -0.3745 |  0.9075 |  1.6433 |
        | AMD  | P/E Change      |  0.3571 |  2.6387 | -0.5548 | -0.3503 |
        | AMD  | Dividend Return |  0      |  0      |  0      |  0      |
        | AMD  | Total Return    | -0.5568 |  1.2759 | -0.1507 |  0.7173 |
        | MSFT | Price Return    | -0.0519 |  0.3259 |  0.3125 |  0.1129 |
        | MSFT | EPS Growth      |  0.1979 |  0.0039 |  0.2185 |  0.156  |
        | MSFT | P/E Change      | -0.2085 |  0.3208 |  0.0771 | -0.0373 |
        | MSFT | Dividend Return |  0.0089 |  0.0104 |  0.0086 |  0.0072 |
        | MSFT | Total Return    | -0.043  |  0.3363 |  0.3211 |  0.1201 |
        """
        if trailing is None and self._quarterly:
            trailing = 4
        lag = lag if lag is not None else (4 if self._quarterly else 1)

        if not isinstance(lag, int) or lag < 1:
            raise InvalidArgumentError(
                "The lag is the number of periods of the window: 1 or more."
            )

        shares = trailing_mean(
            self._rows(
                self._income_statement,
                (
                    "Weighted Average Shares Diluted"
                    if diluted
                    else "Weighted Average Shares"
                ),
            ),
            trailing,
        )
        net_income = trailing_sum(
            self._rows(self._income_statement, "Net Income"), trailing
        )

        earnings_per_share = valuation_model.get_earnings_per_share(
            net_income=net_income,
            preferred_dividends=0,
            average_outstanding_shares=shares,
        )

        columns = self._income_statement.columns
        dividends = self._historical_data["quarterly" if self._quarterly else "yearly"][
            "Dividends"
        ].reindex(columns=self._tickers)
        dividends.index = dividends.index.asfreq(columns.freq)
        dividends = dividends.reindex(columns).T
        # The dividends paid within each fiscal period, after the previous period's price
        # date up to and including its own, so the window between the prices holds exactly
        # the dividends paid in it; the calendar period's dividends where the daily data do
        # not cover both dates.
        paid_to_date = self._values_at_market_dates(
            self._historical_data["daily"]["Dividends"].fillna(0).cumsum()
        )
        dividends = (
            paid_to_date.diff(axis=1)
            .reindex(index=self._tickers, columns=columns)
            .combine_first(dividends)
        )

        decomposition = growth_model.get_return_decomposition(
            close_prices=self._period_prices(),
            earnings_per_share=earnings_per_share,
            dividends_per_share=dividends,
            lag=lag,
            logarithmic=logarithmic,
        )

        decomposition = apply_rounding(
            slice_periods(decomposition, self._start_date, self._end_date),
            rounding if rounding is not None else self._rounding,
        ).dropna(how="all", axis=1)

        if len(self._tickers) == 1:
            return decomposition.droplevel(level=0)

        return decomposition

    @handle_errors
    def get_sustainable_growth_rate(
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
        The Sustainable Growth Rate (SGR) is the maximum rate at which a company can grow its
        revenue without new equity or more leverage.

        The sustainable growth rate (SGR) is the fastest a company can grow its revenue without issuing new
        equity or raising its leverage. Higgins (1977) introduced it to answer the question management faces when
        growth outruns the cash: how much growth can the company afford with its current profitability, payout
        and financial policy? The retained earnings add to the equity, the debt grows in step to keep the ratio
        of debt to equity the same, and the assets those two fund carry the extra revenue, so the equity grows
        by the return on equity times the share of the profit that is retained.

        The formula for the sustainable growth rate is as follows:

        - Return on Equity = Net Income / Beginning Total Shareholder Equity
        - Retention Ratio = 1 - Dividend Payout Ratio
        - SGR = Return on Equity * Retention Ratio

        Where Net Income is the bottom line of the income statement, Beginning Total Shareholder Equity the Total
        Shareholder Equity of the balance sheet at the beginning of the period (the end of the previous one),
        Dividend Payout Ratio the dividends paid of the cash flow statement (as a positive amount) over the Net
        Income and Retention Ratio the share of the Net Income that is kept. The flows cover one period, or the
        sum of the trailing periods when a trailing window is given, and the result is a decimal (0.05 is 5%) per
        period of those flows.

        Higgins (1977) reads the rate against the actual growth: a company that grows faster than its sustainable
        growth rate has to raise its profitability, retain more, borrow more or issue shares, and one that grows
        slower builds up cash it can pay out or invest. Splitting the return on equity into margin, asset
        turnover and leverage (the DuPont analysis) shows which of these levers drives the rate. Compare it with
        the company's actual revenue growth, its own history and its internal growth rate, which leaves out the
        extra debt and is lower for a company that borrows.

        The SGR assumes the company keeps its leverage and pays out only through dividends. Companies that
        return cash mainly through share buybacks have a low payout ratio on paper and a return on equity
        inflated by a shrinking equity base, so their SGR overstates what they can fund internally. A company with
        negative equity has no meaningful return on equity, and in a loss year the payout ratio turns negative and
        the rate says nothing. One-off gains and losses in the net income move the rate for a single year, and
        goodwill impairments (IAS 36) shrink the equity and lift the return on equity of the following years without any
        change in the business. A rate that holds only while the leverage holds is no guide for a company that is
        deleveraging or near its borrowing limits.

        Also known as: SGR, self-sustainable growth rate.

        For more information, see the following sources:

        - Higgins, R.C. (1977). "How Much Growth Can a Firm Afford?" Financial Management, 6(3), 7-16.
          https://doi.org/10.2307/3665251
        - IFRS Foundation, IAS 36 Impairment of Assets:
          https://www.ifrs.org/issued-standards/list-of-standards/ias-36-impairment-of-assets/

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
            pd.DataFrame: DataFrame containing the Sustainable Growth Rate.

        Notes:
        - Growing faster than the SGR without external financing requires either
        improving profitability, reducing the dividend payout, or increasing leverage.
        - Following Higgins ("Analysis for Financial Management"), the Return on Equity is measured
        on the equity at the beginning of the period (the previous period's closing balance, or that of
        `trailing` periods back with `trailing` set): the retained earnings then grow that equity by
        exactly the SGR. The two forms are equal under the model's assumption that equity grows only
        through retained earnings: with that assumption the SGR equals ROE * b / (1 - ROE * b) with the
        Return on Equity measured on the ending equity. Share issuance, buybacks and other changes in
        equity break the equality.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["NKE", "LULU", "DECK"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_sustainable_growth_rate()
        ```

        Which returns:

        |      |   2021 |   2022 |   2023 |   2024 |
        |:-----|-------:|-------:|-------:|-------:|
        | DECK | 0.3129 | 0.3359 | 0.4302 | 0.4584 |
        | LULU | 0.3812 | 0.312  | 0.4923 | 0.4288 |
        | NKE  | 0.3297 | 0.2001 | 0.2521 | 0.0637 |
        """
        return_on_equity, dividend_payout_ratio = self._return_on_equity_and_payout(
            trailing
        )
        retention_ratio = valuation_model.get_retention_ratio(
            dividend_payout_ratio=dividend_payout_ratio,
        )

        sustainable_growth_rate = growth_model.get_sustainable_growth_rate(
            return_on_equity=return_on_equity,
            retention_ratio=retention_ratio,
        )

        return finalize_dataset(
            dataset=sustainable_growth_rate,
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
    def get_internal_growth_rate(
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
        The Internal Growth Rate (IGR) is the maximum rate at which a company can grow its
        revenue using only its retained earnings.

        The internal growth rate (IGR) is the fastest a company can grow its revenue using only its retained
        earnings, without raising any external financing, neither debt nor equity. It answers a planning
        question: how much growth can the business fund from its own profits, and from which growth rate on does
        it need lenders or shareholders? The model behind it assumes that the assets grow in step with the revenue
        and that the profit margin and the payout ratio stay as they are, so the retained earnings are the only
        source of the new assets (Ross, Westerfield and Jordan, 2022).

        The formula for the internal growth rate is as follows:

        - Return on Assets = Net Income / Ending Total Assets
        - Retention Ratio = 1 - Dividend Payout Ratio
        - IGR = (Return on Assets * Retention Ratio) / (1 - (Return on Assets * Retention Ratio))

        Where Net Income is the bottom line of the income statement, Ending Total Assets the Total Assets of the
        balance sheet at the end of the period, Dividend Payout Ratio the dividends paid of the cash flow
        statement (as a positive amount) over the Net Income and Retention Ratio the share of the Net Income
        that is kept. The flows cover one period, or the sum of the trailing periods when a trailing window is
        given, and the result is a decimal (0.05 is 5%) per period of those flows.

        A company that grows its revenue faster than its internal growth rate has to borrow, issue shares or
        stretch its suppliers to fund the extra assets, while one growing slower builds up cash or pays down
        debt. The rate rises with the return on assets and with the share of the profit that is retained, so a
        profitable company that pays no dividend has the highest one. Compare it with the company's actual
        revenue growth and with its sustainable growth rate, which also lets the debt grow in step with the
        equity and is therefore higher for a company with debt.

        The payout ratio counts only dividends, so a company that returns its cash through share buybacks looks
        as if it retains everything and gets an internal growth rate it cannot fund while it keeps buying back
        shares. A loss makes the return on assets negative and the payout ratio meaningless, so the rate says
        nothing in a loss year. The return on assets is measured on all the assets, including those funded by
        suppliers and other non-interest-bearing liabilities, which grow with the revenue on their own; for
        companies whose payables fund much of their assets the model therefore understates the growth they can
        fund without new capital. A one-off gain in the net income lifts the rate for one year without any change
        in the funding capacity of the business.

        Also known as: IGR.

        For more information, see the following book:

        - Ross, S.A., Westerfield, R.W. and Jordan, B.D. (2022). "Fundamentals of Corporate Finance."
          McGraw-Hill, 13th edition, chapter 4 (Long-Term Financial Planning and Growth).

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
            pd.DataFrame: DataFrame containing the Internal Growth Rate.

        Notes:
        - The IGR is more conservative than the Sustainable Growth Rate (SGR) since it assumes
        no additional debt is raised to fund growth, whereas the SGR assumes the company
        maintains its current level of financial leverage.
        - The Return on Assets is measured on the Total Assets at the end of the period, as in
        Ross, Westerfield and Jaffe ("Corporate Finance"). Under the model's assumption that assets
        grow only through retained earnings, the formula equals the Return on Assets on the beginning
        Total Assets times the Retention Ratio, the growth the retained earnings add to the beginning
        assets, consistent with the beginning-equity definition of the Sustainable Growth Rate. Assets
        funded otherwise (new debt, equity or payables) break the equality.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["ADBE", "INTU", "ADSK"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_internal_growth_rate()
        ```

        Which returns:

        |      |   2021 |   2022 |   2023 |   2024 |     2025 |
        |:-----|-------:|-------:|-------:|-------:|---------:|
        | ADBE | 0.2151 | 0.2122 | 0.2229 | 0.2254 |   0.3188 |
        | ADSK | 0.0613 | 0.0955 | 0.1006 | 0.1144 |          |
        | INTU | 0.1004 | 0.0489 | 0.0569 | 0.0639 |   0.0782 |
        """
        net_income = trailing_sum(
            self._income_statement.loc[:, "Net Income", :], trailing
        )
        # The ROA * b / (1 - ROA * b) form of the Internal Growth Rate measures ROA on the ending assets.
        ending_total_assets = self._balance_sheet_statement.loc[:, "Total Assets", :]
        dividends = trailing_sum(
            self._cash_flow_statement.loc[:, "Dividends Paid", :], trailing
        )

        return_on_assets = profitability_model.get_return_on_assets(
            net_income=net_income,
            average_total_assets=ending_total_assets,
        )
        dividend_payout_ratio = valuation_model.get_dividend_payout_ratio(
            dividends=dividends,
            net_income=net_income,
        )
        retention_ratio = valuation_model.get_retention_ratio(
            dividend_payout_ratio=dividend_payout_ratio,
        )

        internal_growth_rate = growth_model.get_internal_growth_rate(
            return_on_assets=return_on_assets,
            retention_ratio=retention_ratio,
        )

        return finalize_dataset(
            dataset=internal_growth_rate,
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
    def get_fundamental_growth_rate(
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
        Calculate Damodaran's fundamental growth rate of operating income.

        Damodaran's fundamental growth rate is the growth in operating income that a company's reinvestment
        produces at its return on capital. It comes with the reinvestment rate and the sales-to-capital ratio
        it is built from.

        Where the sustainable growth rate grows the equity with the retained net income, the fundamental growth
        rate grows the operating income with the capital reinvested in the operations. It is the growth a
        discounted cash flow valuation of the firm assumes.

        The formula for the fundamental growth rate is as follows:

            - NOPAT = EBIT * (1 - Tax Rate)
            - Net Capital Expenditure = Capital Expenditure - Depreciation and Amortization
            - Reinvestment = Net Capital Expenditure + Change in Working Capital
            - Reinvestment Rate = Reinvestment / NOPAT
            - Invested Capital = Total Equity + Total Debt - Cash and Short Term Investments
            - Return on Invested Capital = NOPAT / Beginning Invested Capital
            - Fundamental Growth Rate = Reinvestment Rate * Return on Invested Capital
            - Sales to Capital = Revenue / Beginning Invested Capital

        Where Beginning Invested Capital is the Invested Capital at the beginning of the period.

        The reinvestment is NOPAT minus the free cash flow to the firm, so a company that reinvests less than
        its depreciation has a negative reinvestment rate and a negative fundamental growth. The
        sales-to-capital ratio links revenue growth to the reinvestment it needs: Reinvestment = Change in
        Revenue / Sales to Capital.

        For more information, see the following sources:

        - Damodaran, A. (2012). "Investment Valuation." Wiley, 3rd edition, chapter 11 (Estimating
          Growth) and chapter 12 (Closure in Valuation).

        Also known as: Damodaran reinvestment rate, fundamental growth, expected growth in EBIT,
        reinvestment rate times return on capital, sales to capital ratio, sales to invested capital.

        Args:
            rounding (int, optional): The number of decimals to round the results to. Defaults to None.
            growth (bool, optional): Whether to calculate the growth of the values. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            trailing (int | None, optional): The number of periods to sum the flows over, with the
                invested capital taken `trailing` periods back. The window counts calendar periods, so
                a period without a report makes it NaN. Defaults to None, which is 4 on quarterly data
                (a trailing twelve months against the capital a year earlier) and single years on
                yearly data.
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
            pd.DataFrame: Per ticker the NOPAT, Net Capital Expenditure, Change in Working Capital,
            Reinvestment, Reinvestment Rate, Invested Capital (at the beginning of the period), Return
            on Invested Capital, Fundamental Growth Rate and Sales to Capital, rates as decimals.

        Notes:
        - The reinvestment is NOPAT minus the free cash flow to firm.
        - The tax rate is the effective tax rate kept within 0 and 1 (0 without a pre-tax profit), as
        in the economic value added, and EBIT the reported Operating Income.
        - The Capital Expenditure is the purchase of property, plant and equipment of the cash flow
        statement; Damodaran also counts acquisitions, which are lumpy and left out here. The Change
        in Working Capital is that of the cash flow statement (an increase is positive here), the
        non-cash working capital Damodaran uses.
        - The Invested Capital is Damodaran's: the book value of equity and debt net of cash, at the
        beginning of the period, as the return on capital measures the income on the capital already
        in place. A non-positive invested capital leaves the return and the ratio NaN, and a
        non-positive NOPAT the reinvestment rate.
        - This is a different measure from the retention ratio of the Ratios module
        (the retention ratio, 1 minus the dividend payout), the equity counterpart that the
        sustainable growth rate multiplies with the return on equity.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["MSFT", "GOOGL", "META"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_fundamental_growth_rate().loc["MSFT"]
        ```

        Which returns:

        |                                  |       2021 |         2022 |        2023 |         2024 |        2025 |
        |:---------------------------------|-----------:|-------------:|------------:|-------------:|------------:|
        | Net Operating Profit After Taxes | 6.0249e+10 |  7.24487e+10 | 7.17226e+10 |  8.94819e+10 | 1.05869e+11 |
        | Net Capital Expenditure          | 8.936e+09  |  9.426e+09   | 1.4246e+10  |  2.219e+10   | 3.0398e+10  |
        | Change in Working Capital        | 9.36e+08   | -4.46e+08    | 2.388e+09   | -1.824e+09   | 5.35e+09    |
        | Reinvestment                     | 9.872e+09  |  8.98e+09    | 1.6634e+10  |  2.0366e+10  | 3.5748e+10  |
        | Reinvestment Rate                | 0.1639     |  0.1239      | 0.2319      |  0.2276      | 0.3377      |
        | Invested Capital                 | 6.3887e+10 |  9.401e+10   | 1.40193e+11 |  1.74408e+11 | 2.90798e+11 |
        | Return on Invested Capital       | 0.9431     |  0.7706      | 0.5116      |  0.5131      | 0.3641      |
        | Fundamental Growth Rate          | 0.1545     |  0.0955      | 0.1187      |  0.1168      | 0.1229      |
        | Sales to Capital                 | 2.631      |  2.109       | 1.5116      |  1.4055      | 0.9688      |
        """
        trailing, periods_per_year = self._annual_trailing(trailing)
        span = trailing or periods_per_year

        def flow(statement: pd.DataFrame, row: str) -> pd.DataFrame:
            return trailing_sum(self._rows(statement, row), trailing)

        balance = self._balance_sheet_statement
        components = {}
        components["Net Operating Profit After Taxes"] = (
            self._net_operating_profit_after_taxes(trailing).reindex(self._tickers)
        )
        components["Net Capital Expenditure"] = -flow(
            self._cash_flow_statement, "Capital Expenditure"
        ) - flow(self._income_statement, "Depreciation and Amortization")
        components["Change in Working Capital"] = -flow(
            self._cash_flow_statement, "Change in Working Capital"
        )
        components["Reinvestment"] = (
            components["Net Capital Expenditure"]
            + components["Change in Working Capital"]
        )
        components["Reinvestment Rate"] = growth_model.get_reinvestment_rate(
            net_capital_expenditure=components["Net Capital Expenditure"],
            change_in_working_capital=components["Change in Working Capital"],
            net_operating_profit_after_taxes=components[
                "Net Operating Profit After Taxes"
            ],
        )
        # Damodaran's invested capital (book equity and debt net of cash) at the beginning of the period.  # noqa: E501
        invested_capital = shift_periods(
            self._rows(balance, "Total Equity")
            + self._rows(balance, "Total Debt")
            - self._rows(balance, "Cash and Short Term Investments"),
            span,
        )
        components["Invested Capital"] = invested_capital
        components["Return on Invested Capital"] = components[
            "Net Operating Profit After Taxes"
        ] / invested_capital.where(invested_capital > 0)
        components["Fundamental Growth Rate"] = (
            growth_model.get_fundamental_growth_rate(
                reinvestment_rate=components["Reinvestment Rate"],
                return_on_invested_capital=components["Return on Invested Capital"],
            )
        )
        components["Sales to Capital"] = growth_model.get_sales_to_capital_ratio(
            revenue=flow(self._income_statement, "Revenue"),
            invested_capital=invested_capital,
        )

        return self._finalize_components(
            components, rounding, growth, lag, standardize, transform=transform
        )

    @handle_errors
    def get_rule_of_40(
        self,
        margin: str = "free_cash_flow",
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        trailing: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the Rule of 40 score: the revenue growth plus the profit margin, the measure
        of software and other subscription companies that trade growth against profitability.

        The Rule of 40 is a rule of thumb for software and other subscription companies, which trade growth
        against profitability: their revenue growth plus their profit margin should reach 40% (0.40) or more.
        A company growing 30% a year should keep a margin of at least 10%, one that grows 10% a margin of 30%.
        It answers the question an investor or a board asks of a company that spends heavily to grow: is the
        growth worth the losses, or is a slow grower profitable enough to make up for it?

        The rule comes from venture capital practice rather than research. Feld (2015) wrote it down after
        hearing it from a late-stage investor, as a test for software companies at scale (he assumes revenue of at
        least 50 million dollars), with the year-over-year growth of the recurring revenue as the growth and the
        EBITDA margin as his preferred profit measure, checked against the operating, net and free cash flow
        margins. It has no academic source, and the 40% is a convention, not an estimated threshold.

        The formula for the Rule of 40 is as follows:

        - Revenue Growth = Revenue / Revenue(t-1) - 1
        - Free Cash Flow Margin = Free Cash Flow / Revenue
        - EBITDA Margin = EBITDA / Revenue
        - Score = Revenue Growth + Free Cash Flow Margin
        - Score = Revenue Growth + EBITDA Margin

        Where Revenue is that of the income statement over a year (the trailing four quarters on quarterly
        data), Revenue(t-1) the revenue a year earlier, Free Cash Flow the Operating Cash Flow minus the Capital
        Expenditure of the cash flow statement, EBITDA the earnings before interest, taxes, depreciation and
        amortization of the income statement; the Score adds either the Free Cash Flow Margin or the EBITDA
        Margin to the growth. Every part is a decimal, so the rule is met from a score of 0.40.

        A score above 0.40 says the company balances growth and profitability as the rule asks; how far above
        or below matters more than the crossing, and so does the mix: a score of 0.40 from 40% growth and no
        margin depends on the growth lasting, one from 10% growth and a 30% margin does not. Compare the score
        with the company's own history, to see whether it keeps its balance as it grows, and with peers that
        report the same way, and look at the revenue growth and the margin of the components separately.

        The two margins tell different stories. The EBITDA margin leaves out the capital expenditure, the interest and the
        development costs a company capitalizes under IAS 38, so it flatters companies that invest heavily or capitalize
        their software development. The free cash flow margin includes the cash collected in advance on annual
        subscriptions, which lifts it while the billings grow, and leaves out the share-based compensation, an expense
        under IFRS 2 but not a cash outflow; the free cash flow margin of a company that pays its staff largely in shares
        overstates its profitability. Revenue growth from acquisitions counts as growth here, and so does a change in
        revenue recognition. Outside software and subscription businesses, with their high gross margins and recurring
        revenue, the rule has no basis.

        For more information, see the following sources:

        - Feld, B. (2015). "The Rule of 40% For a Healthy SaaS Company." Feld Thoughts
          (https://feld.com/archives/2015/02/rule-40-healthy-saas-company/).
        - IFRS Foundation, IAS 38 Intangible Assets:
          https://www.ifrs.org/issued-standards/list-of-standards/ias-38-intangible-assets/
        - IFRS Foundation, IFRS 2 Share-based Payment:
          https://www.ifrs.org/issued-standards/list-of-standards/ifrs-2-share-based-payment/

        Also known as: Rule of 40, 40% rule, growth plus margin, SaaS rule of 40.

        Args:
            margin (str, optional): The margin to add. Options are: "free_cash_flow" (Free Cash Flow / Revenue),
                "ebitda" (EBITDA / Revenue). Defaults to "free_cash_flow".
            rounding (int, optional): The number of decimals to round the results to. Defaults to None.
            growth (bool, optional): Whether to calculate the growth of the values. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            trailing (int | None, optional): The number of periods to sum the revenue and cash flows
                over. The window counts calendar periods, so a period without a report makes it NaN.
                Defaults to None, which is 4 on quarterly data (a trailing twelve months, its growth
                against the trailing twelve months a year earlier) and single years on yearly data.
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
            pd.DataFrame: Per ticker the Revenue Growth, the margin (Free Cash Flow Margin or EBITDA
            Margin) and the Rule of 40 Score, as decimals.

        Notes:
        - The margin parameter chooses between the free cash flow margin and the EBITDA margin.
        - The revenue growth compares with the same period a year earlier (four quarters back on
        quarterly data), so the first year has no score. Growth from a negative or zero revenue is
        NaN.
        - The Free Cash Flow is that of the cash flow statement (Operating Cash Flow minus Capital
        Expenditure).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["CRM", "NOW", "ADBE"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_rule_of_40().xs("Rule of 40 Score", level=1)
        ```

        Which returns:

        |      |   2021 |   2022 |   2023 |   2024 |     2025 |
        |:-----|-------:|-------:|-------:|-------:|---------:|
        | ADBE | 0.6627 | 0.5354 | 0.4601 | 0.4741 |   0.5198 |
        | CRM  | 0.446  | 0.3848 | 0.3843 | 0.4153 |          |
        | NOW  | 0.6097 | 0.5287 | 0.5396 | 0.5353 |   0.5535 |
        """
        margin = margin.lower()
        check_option("margin", margin, ("free_cash_flow", "ebitda"))
        trailing, periods_per_year = self._annual_trailing(trailing)

        revenue = trailing_sum(self._rows(self._income_statement, "Revenue"), trailing)
        previous_revenue = shift_periods(revenue, periods_per_year)
        if margin == "free_cash_flow":
            name = "Free Cash Flow Margin"
            profit = trailing_sum(
                self._rows(self._cash_flow_statement, "Free Cash Flow"), trailing
            )
        else:
            name = "EBITDA Margin"
            profit = trailing_sum(
                self._rows(self._income_statement, "EBITDA"), trailing
            )

        components = {}
        components["Revenue Growth"] = (
            revenue / previous_revenue.where(previous_revenue > 0) - 1
        )
        components[name] = profit / revenue.where(revenue > 0)
        components["Rule of 40 Score"] = growth_model.get_rule_of_40(
            revenue_growth=components["Revenue Growth"],
            profit_margin=components[name],
        )

        return self._finalize_components(
            components, rounding, growth, lag, standardize, transform=transform
        )

    @handle_errors
    def get_sales_efficiency(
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
        Calculate the sales efficiency of a listed company: the magic number and the payback period
        of its selling and marketing expenses.

        The magic number is the revenue a company adds, as an amount per year, for every unit it spent on
        selling and marketing in the period before. The payback period turns it around and takes the cost of
        delivering that revenue into account: the number of months the gross profit on the added revenue needs to
        earn the spending back. Together they answer whether a company that spends heavily to grow gets the growth
        it pays for, which the selling and marketing to revenue ratio does not show.

        Both come from the analysis of software companies. O'Driscoll (2010) describes the magic number with
        subscription revenue and chose it because it needs nothing but reported figures, so it can be compared
        between listed companies. A subscription starts to show in the revenue after it is sold, which is why the
        spending is that of the period before.

        These are proxies for listed companies. They use the total reported revenue, not the annual
        recurring revenue or the revenue of new customers, which the financial statements do not hold. The
        revenue added is therefore net of churn and includes expansion, price increases, one-off sales,
        acquisitions and currency effects, and the gross margin is that of the whole company,
        services included. The payback period is not the customer acquisition cost payback a
        company reports itself, which uses the recurring revenue of new customers and is usually shorter.

        The formula for the Sales Efficiency is as follows:

        - New Revenue = (Revenue - Revenue(t-1)) * Periods per Year
        - Gross Margin = (Revenue - Cost of Goods Sold) / Revenue
        - Magic Number = New Revenue / Selling and Marketing Expenses(t-1)
        - Payback Period = 12 * Selling and Marketing Expenses(t-1) / (New Revenue * Gross Margin)

        Where Revenue, Cost of Goods Sold and Selling and Marketing Expenses are those of the income statement over
        one period, a year by default (the trailing four quarters on quarterly data), (t-1) is the period before,
        without overlap, and Periods per Year is 1 for a year and 4 for a quarter. The Payback Period is in months.

        O'Driscoll (2010) reads a magic number above 1 as a compelling investment and one below 0.5 as a business
        model that does not work yet. These are rules of thumb of a venture capital investor for subscription
        companies, not estimated thresholds. Outside such companies, where revenue does not recur and depends less
        on selling and marketing, neither measure has a basis.

        The published magic number compares two consecutive quarters, which a window of one period gives on quarterly data. It
        reacts sooner, but four times the change of one quarter also repeats the season: a company with a strong
        fourth quarter looks efficient in that quarter and wasteful in the next. The default compares
        whole years, which leaves the season out and, at the end of a fiscal year, equals the figure on yearly data.
        Published benchmarks are mostly on the quarterly form, with the spending of one quarter before and not
        that of one year before, so compare those with the figures over a single quarter.

        For more information, see the following sources:

        - O'Driscoll, R. (2010). "Magic Number Math." Scale Venture Partners
          (https://www.scalevp.com/blog/magic-number-math).
        - Ball, J. "Clouded Judgement", which publishes the gross margin adjusted payback of listed software
          companies on the quarterly change of revenue (https://cloudedjudgement.substack.com).

        Also known as: SaaS magic number, sales and marketing efficiency, CAC payback, customer acquisition cost
        payback, S&M payback.

        Args:
            rounding (int, optional): The number of decimals to round the results to. Defaults to None.
            growth (bool, optional): Whether to calculate the growth of the values. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            trailing (int | None, optional): The number of periods to sum the revenue and expenses over,
                each sum compared with the one of as many periods before it. The window counts calendar
                periods, so a period without a report makes it NaN. Defaults to None, which is 4 on
                quarterly data (a trailing twelve months against the twelve months before) and single
                years on yearly data. Use 1 on quarterly data for the change between two quarters.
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
            pd.DataFrame: Per ticker the Gross Margin as a decimal, the Magic Number and the Payback
            Period in months.

        Notes:
        - Not every company reports Selling and Marketing Expenses separately from General and
        Administrative Expenses. The data then gives 0, which is read as not reported: both measures are
        NaN, with a warning naming the ticker.
        - The Magic Number is negative when the revenue shrinks. The Payback Period is NaN when the revenue
        does not grow or the Gross Margin is not positive, as the expenses are then never earned back, and
        it becomes very long when the revenue hardly grows.
        - The first value needs two windows of data: two years, or eight quarters on quarterly data unless
        `trailing` is shorter.
        - Related measures: the selling and marketing to revenue ratio
        (`Toolkit.ratios.get_selling_and_marketing_ratio`) and the Rule of 40
        (`Toolkit.models.get_rule_of_40`).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["CRM", "DDOG", "HUBS"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2022-01-01",
            end_date="2025-12-31",
        )

        toolkit.models.get_sales_efficiency()
        ```

        Which returns:

        |      |                |    2022 |    2023 |    2024 |    2025 |
        |:-----|:---------------|--------:|--------:|--------:|--------:|
        | CRM  | Gross Margin   |  0.7334 |  0.755  |  0.7719 |         |
        | CRM  | Magic Number   |  0.41   |  0.2591 |  0.2359 |         |
        | CRM  | Payback Period | 39.9149 | 61.3384 | 65.8923 |         |
        | DDOG | Gross Margin   |  0.793  |  0.8074 |  0.8079 |  0.7996 |
        | DDOG | Magic Number   |  2.158  |  0.9151 |  0.9124 |  0.9819 |
        | DDOG | Payback Period |  7.0122 | 16.2405 | 16.2781 | 15.2856 |
        | HUBS | Gross Margin   |  0.8221 |  0.8441 |  0.8503 |  0.8376 |
        | HUBS | Magic Number   |  0.6623 |  0.4957 |  0.428  |  0.4133 |
        | HUBS | Payback Period | 22.0394 | 28.6773 | 32.9746 | 34.6669 |
        """
        trailing, periods_per_year = self._annual_trailing(trailing)
        window = trailing or 1

        # On every calendar period, so that the shift is to the window right before this one.
        income = calendar_periods(self._income_statement)
        revenue = trailing_sum(self._rows(income, "Revenue"), trailing)
        cost_of_goods_sold = trailing_sum(
            self._rows(income, "Cost of Goods Sold"), trailing
        )
        previous_expenses = trailing_sum(
            unreported_as_missing(
                self._rows(income, "Selling and Marketing Expenses"),
                "selling and marketing expenses",
                "sales efficiency",
                start_date=self._start_date,
                end_date=self._end_date,
            ),
            trailing,
        ).shift(window, axis=1)
        new_revenue = (
            (revenue - revenue.shift(window, axis=1)) * periods_per_year / window
        )

        components = {}
        components["Gross Margin"] = profitability_model.get_gross_margin(
            revenue=revenue.where(revenue > 0),
            cost_of_goods_sold=cost_of_goods_sold,
        )
        components["Magic Number"] = growth_model.get_magic_number(
            new_revenue=new_revenue,
            selling_and_marketing_expenses=previous_expenses,
        )
        components["Payback Period"] = (
            growth_model.get_selling_and_marketing_payback_period(
                new_revenue=new_revenue,
                gross_margin=components["Gross Margin"],
                selling_and_marketing_expenses=previous_expenses,
            )
        )

        return self._finalize_components(
            components, rounding, growth, lag, standardize, transform=transform
        )

    @handle_errors
    def get_calculated_billings(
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
        Calculate the calculated billings of a company, its revenue plus the change in its deferred revenue: an
        estimate of what it invoiced its customers.

        A company that is paid in advance, such as for a yearly subscription, invoices the full amount at once but
        recognizes it as revenue over the time it delivers. Until then the amount is deferred revenue, a liability on
        the balance sheet. The revenue of a period therefore mostly reflects contracts sold earlier, while the
        billings also hold what was invoiced now for later periods. So they can show that sales speed up or slow
        down before the revenue does.

        The formula for the Calculated Billings is as follows:

        - Calculated Billings = Revenue + Deferred Revenue - Deferred Revenue(t-1)

        Where Revenue is that of the income statement over one period, a year by default (the trailing four quarters
        on quarterly data), Deferred Revenue is the current and the non-current deferred revenue of the balance sheet
        at the end of that period and (t-1) is the end of the period before, so the start of this one.

        Billings above the revenue mean that the deferred revenue grew: more was invoiced than recognized. Billings
        below it mean that the deferred revenue shrank: part of the revenue was drawn from earlier invoices without
        new ones to replace them. Their growth rates can be shown next to each other.

        The measure is not part of US GAAP or IFRS and companies define it differently. Smartsheet (2024) uses the
        formula above, while others also deduct the change in unbilled receivables or leave out the deferred revenue
        that came with an acquisition, neither of which the statements here hold. So the result can differ from the
        billings a company publishes. It also moves with the timing and the length of the invoices: a customer that
        goes from paying per year to paying per month lowers the billings without buying less.

        For more information, see the following source:

        - Smartsheet Inc. (2024). Annual report on Form 10-K for the fiscal year ended January 31, 2024, "Calculated
          billings" (https://www.sec.gov/Archives/edgar/data/1366561/000136656124000062/smar-20240131.htm).

        Also known as: billings, implied billings.

        Args:
            rounding (int, optional): The number of decimals to round the results to. Defaults to None.
            growth (bool, optional): Whether to calculate the growth of the values. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1. Use 4 on
                quarterly data for the growth over a year.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            trailing (int | None, optional): The number of periods the billings cover: the revenue is summed
                over them and the deferred revenue compared with that of as many periods before. The window
                counts calendar periods, so a period without a report makes it NaN. Defaults to None, which
                is 4 on quarterly data (a trailing twelve months) and single years on yearly data. Use 1 on
                quarterly data for the billings of each quarter, which follow the season of the renewals.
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
            pd.DataFrame: Per ticker the Revenue, the Deferred Revenue at the end of the period (current and
            non-current) and the Calculated Billings.

        Notes:
        - Without any deferred revenue the data gives 0, which is read as not reported: the Deferred Revenue and
        the Calculated Billings are NaN, with a warning naming the ticker, and not equal to the revenue.
        - Only a total of 0 is read as not reported. When a company states its current deferred revenue in some
        periods only, next to a non-current part in all of them, the billings of the first period with both include
        the whole current part.
        - Deferred revenue that a company only states within its other liabilities is not in the data. For
        Apple, for example, only the current part is.
        - When the statements are converted to another currency, the balances are converted at the rate at the end
        of the period and the revenue at the average rate, so the billings then include the effect of
        the exchange rate on the deferred revenue.
        - Related measures: the deferred revenue ratio (`Toolkit.ratios.get_deferred_revenue_ratio`) and the sales
        efficiency (`Toolkit.models.get_sales_efficiency`).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2023-12-31",
        )

        toolkit.models.get_calculated_billings()
        ```

        Which returns:

        |      |                     |        2021 |        2022 |        2023 |
        |:-----|:--------------------|------------:|------------:|------------:|
        | AAPL | Revenue             | 3.65817e+11 | 3.94328e+11 | 3.83285e+11 |
        | AAPL | Deferred Revenue    |   7.612e+09 |   7.912e+09 |   8.061e+09 |
        | AAPL | Calculated Billings | 3.66786e+11 | 3.94628e+11 | 3.83434e+11 |
        | MSFT | Revenue             | 1.68088e+11 |  1.9827e+11 | 2.11915e+11 |
        | MSFT | Deferred Revenue    |  4.4141e+10 |  4.8408e+10 |  5.3813e+10 |
        | MSFT | Calculated Billings | 1.73049e+11 | 2.02537e+11 |  2.1732e+11 |
        """
        trailing, _ = self._annual_trailing(trailing)

        # A total of 0 is unknown rather than nothing: the billings would silently equal the revenue.
        deferred_revenue = unreported_as_missing(
            self._rows(self._balance_sheet_statement, "Deferred Revenue")
            + self._rows(self._balance_sheet_statement, "Deferred Revenue Non Current"),
            "deferred revenue",
            "calculated billings",
            start_date=self._start_date,
            end_date=self._end_date,
        )

        components = {}
        components["Revenue"] = trailing_sum(
            self._rows(self._income_statement, "Revenue"), trailing
        )
        components["Deferred Revenue"] = deferred_revenue
        components["Calculated Billings"] = growth_model.get_calculated_billings(
            revenue=components["Revenue"],
            deferred_revenue=deferred_revenue,
            beginning_deferred_revenue=shift_periods(deferred_revenue, trailing or 1),
        )

        return self._finalize_components(
            components, rounding, growth, lag, standardize, transform=transform
        )
