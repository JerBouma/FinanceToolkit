"""Growth Model"""

__docformat__ = "google"


import numpy as np
import pandas as pd

from financetoolkit.helpers import calendar_periods
from financetoolkit.ratios.helpers import map_period_data_to_daily_data
from financetoolkit.utilities.statistics_model import shift_periods


def get_present_value_of_growth_opportunities(
    cost_of_equity: pd.DataFrame,
    earnings_per_share: pd.Series | pd.DataFrame,
    close_prices: pd.DataFrame,
    calculate_daily: bool = False,
    period_end_dates: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    The Present Value of Growth Opportunities (PVGO) is the net present value of all future
    investments a company is expected to make.

    It is calculated as the difference between the Close Price and the Earnings Per Share
    divided by the Cost of Equity.

    It is meant to be used as relative valuation metric and therefore doesn't necessarily have a meaning when used
    for one company.


    The formula is as follows:

        - PVGO = Close Price - Earnings per Share / Cost of Equity

    Args:
        cost_of_equity (pd.DataFrame): The cost of equity, the return shareholders require.
        earnings_per_share (pd.Series | pd.DataFrame): The earnings per share.
        close_prices (pd.DataFrame): The close prices, per period (rows) and ticker (columns): the
            close at the end of every statement period, or the daily closes with calculate_daily.
        calculate_daily (bool): Whether to calculate the PVGO on a daily basis. If False, the PVGO is calculated
        based on the provided close_prices DataFrame.
        period_end_dates (pd.DataFrame | None, optional): With calculate_daily and yearly or
            quarterly periods (a PeriodIndex) as columns, the last day of the fiscal period behind
            each column, with the tickers as index and the periods as columns: each period's
            no-growth value applies from that day on (see
            financetoolkit.ratios.helpers.map_period_data_to_daily_data). Defaults to None, which
            applies each value from the last day of its column's period.

    Returns:
        pd.DataFrame: The PVGO.

    Notes:
    - Following the textbook derivation of PVGO (e.g. Bodie, Kane & Marcus, "Investments"), the
    no-growth value EPS / r is discounted at r = the cost of equity (the "market capitalization rate"
    for the stock), since both the share Price and EPS are equity-only, per-share quantities.
    """
    no_growth_value = earnings_per_share / cost_of_equity

    if calculate_daily and period_end_dates is not None:
        # A period's earnings are only known after its fiscal period ends, so each no-growth
        # value applies from the period's last day on (the next trading day when it falls on a
        # weekend), as the daily ratios do.
        no_growth_value = map_period_data_to_daily_data(
            period_data=no_growth_value,
            daily_dates=close_prices.index,
            quarterly=no_growth_value.columns.freqstr.startswith("Q"),
            period_end_dates=period_end_dates,
        )
    elif calculate_daily:
        no_growth_value = no_growth_value.T
        no_growth_value.index = pd.PeriodIndex(no_growth_value.index, freq="D")
        # Fill on the union so observations on non-trading dates are not discarded.
        no_growth_value = (
            pd.DataFrame(no_growth_value)
            .reindex(no_growth_value.index.union(close_prices.index))
            .sort_index()
            .ffill()
            .reindex(close_prices.index)
        )
    else:
        no_growth_value = no_growth_value.T

    return close_prices - no_growth_value


def get_sustainable_growth_rate(
    return_on_equity: float | pd.Series | pd.DataFrame,
    retention_ratio: float | pd.Series | pd.DataFrame,
) -> float | pd.Series | pd.DataFrame:
    """
    The Sustainable Growth Rate (SGR) is the maximum rate at which a company can grow its
    revenue without new equity or more leverage.

    It uses internally generated funds only.

    The formula is as follows:

        - SGR = Return on Equity * Retention Ratio

    Also known as: SGR, self-sustainable growth rate.

    Args:
        return_on_equity (float | pd.Series | pd.DataFrame): The return on equity (ROE) of
        the company, measured on the equity at the beginning of the period (Higgins).
        retention_ratio (float | pd.Series | pd.DataFrame): The retention ratio of the company,
        i.e. the proportion of net income retained rather than paid out as dividends. This is
        equal to (1 - Dividend Payout Ratio).

    Returns:
        float | pd.Series | pd.DataFrame: The Sustainable Growth Rate.

    Notes:
    - Growing faster than the SGR without external financing typically requires either
    improving profitability, reducing the dividend payout, or increasing leverage.
    """
    return return_on_equity * retention_ratio


def get_internal_growth_rate(
    return_on_assets: float | pd.Series | pd.DataFrame,
    retention_ratio: float | pd.Series | pd.DataFrame,
) -> float | pd.Series | pd.DataFrame:
    """
    The Internal Growth Rate (IGR) is the maximum rate at which a company can grow its
    revenue using only its retained earnings.

    It raises no external financing, neither debt nor equity.

    The formula is as follows:

        - IGR = (Return on Assets * Retention Ratio) / (1 - Return on Assets * Retention Ratio)

    Also known as: IGR.

    Args:
        return_on_assets (float | pd.Series | pd.DataFrame): The return on assets (ROA) of
        the company, measured on the total assets at the end of the period.
        retention_ratio (float | pd.Series | pd.DataFrame): The retention ratio of the company,
        i.e. the proportion of net income retained rather than paid out as dividends. This is
        equal to (1 - Dividend Payout Ratio).

    Returns:
        float | pd.Series | pd.DataFrame: The Internal Growth Rate.

    Notes:
    - The IGR is more conservative than the Sustainable Growth Rate (SGR) since it assumes
    no additional debt is raised to fund growth, whereas the SGR assumes the company
    maintains its current level of financial leverage.
    """
    return_on_assets_retained = return_on_assets * retention_ratio

    return return_on_assets_retained / (1 - return_on_assets_retained)


def get_return_decomposition(
    close_prices: pd.DataFrame,
    earnings_per_share: pd.DataFrame,
    dividends_per_share: pd.DataFrame,
    lag: int = 1,
    logarithmic: bool = False,
) -> pd.DataFrame:
    """
    Splits the share price return over a window into the growth of the Earnings per Share
    and the change of the Price-to-Earnings ratio.

    It adds the dividends paid over the window for the total return.

    Since the share price equals the Earnings per Share times the P/E ratio (PE), the price
    relative over a window is the product of the earnings relative and the multiple relative.
    The window spans k periods (`lag`), and Window Dividends are the Dividends per Share paid
    over it. In logarithms the parts add up (the last line), with PE Change the P/E Change.

    The formula is as follows:

        - Price / Price(t-k) = (EPS / EPS(t-k)) * (PE / PE(t-k))
        - Window Dividends = sum(j=0..k-1, Dividends per Share(t-j))
        - Dividend Return = Window Dividends / Price(t-k)
        - Total Return = Price Return + Dividend Return
        - ln(1 + Total Return) = ln(1 + EPS Growth) + ln(1 + PE Change) + ln(1 + Window Dividends / Price)

    Args:
        close_prices (pd.DataFrame): The share price at the end of every period, with the
            tickers as index and the periods as columns.
        earnings_per_share (pd.DataFrame): The Earnings per Share of every period, in the same
            layout.
        dividends_per_share (pd.DataFrame): The Dividends per Share paid within every period,
            in the same layout.
        lag (int): The number of periods the window spans. Defaults to 1.
        logarithmic (bool): Whether to return log returns, which add up, instead of simple
            returns, which multiply. Defaults to False.

    Returns:
        pd.DataFrame: The Price Return, EPS Growth, P/E Change, Dividend Return and Total Return
        with the tickers and these parts as index and the periods as columns.

    Notes:
    - The P/E ratio has no meaning when the earnings are zero or negative, so the EPS Growth and
    P/E Change are NaN when the Earnings per Share at either end of the window is not positive.
    The Price Return, Dividend Return and Total Return remain.
    - Dividends are added as paid, without reinvestment.
    """
    price_relative = close_prices / shift_periods(close_prices, lag)
    previous_earnings = shift_periods(earnings_per_share, lag)
    positive_earnings = (earnings_per_share > 0) & (previous_earnings > 0)
    # Without a price at both ends there is no return to split, even when earnings are reported.
    earnings_relative = (earnings_per_share / previous_earnings).where(
        positive_earnings & price_relative.notna()
    )
    multiple_relative = price_relative / earnings_relative

    # Over every calendar period, so that a window with a period that is not reported has no sum.
    window_dividends = (
        calendar_periods(dividends_per_share)
        .T.rolling(lag, min_periods=lag)
        .sum()
        .T.reindex(columns=dividends_per_share.columns)
    )
    dividend_return = window_dividends / shift_periods(close_prices, lag)
    total_relative = price_relative + dividend_return

    if logarithmic:
        price_relative, earnings_relative, multiple_relative = (
            np.log(price_relative),
            np.log(earnings_relative),
            np.log(multiple_relative),
        )
        dividend_return = np.log(total_relative) - price_relative
        total_relative = np.log(total_relative)
        parts = {
            "Price Return": price_relative,
            "EPS Growth": earnings_relative,
            "P/E Change": multiple_relative,
            "Dividend Return": dividend_return,
            "Total Return": total_relative,
        }
    else:
        parts = {
            "Price Return": price_relative - 1,
            "EPS Growth": earnings_relative - 1,
            "P/E Change": multiple_relative - 1,
            "Dividend Return": dividend_return,
            "Total Return": total_relative - 1,
        }

    decomposition = pd.concat(parts, names=["Part", "Ticker"])

    return decomposition.swaplevel().reindex(
        pd.MultiIndex.from_product([close_prices.index, list(parts)])
    )


def get_reinvestment_rate(
    net_capital_expenditure: pd.Series | pd.DataFrame,
    change_in_working_capital: pd.Series | pd.DataFrame,
    net_operating_profit_after_taxes: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Damodaran's reinvestment rate.

    It is the share of the after-tax operating income that a company reinvests in its
    operations, in capital expenditure beyond its depreciation and in working capital.

    The formula is as follows:

        - Reinvestment Rate = (Net Capital Expenditure + Change in Working Capital) / NOPAT

    Args:
        net_capital_expenditure (pd.Series | pd.DataFrame): The capital expenditure minus the
            depreciation and amortization.
        change_in_working_capital (pd.Series | pd.DataFrame): The increase in (non-cash)
            working capital, positive when working capital grows.
        net_operating_profit_after_taxes (pd.Series | pd.DataFrame): EBIT * (1 - tax rate).

    Returns:
        pd.Series | pd.DataFrame: The reinvestment rate as a decimal, NaN where the NOPAT is
        not positive (the rate has no meaning there).

    References:
    - Damodaran, A. (2012). "Investment Valuation." Wiley, 3rd edition, chapter 11.
    """
    return (net_capital_expenditure + change_in_working_capital) / (
        net_operating_profit_after_taxes.where(net_operating_profit_after_taxes > 0)
    )


def get_fundamental_growth_rate(
    reinvestment_rate: pd.Series | pd.DataFrame,
    return_on_invested_capital: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Damodaran's fundamental growth rate of operating income: the growth that the reinvestment
    of a company produces at its return on capital.

    The formula is as follows:

        - Expected Growth in EBIT = Reinvestment Rate * Return on Invested Capital

    Args:
        reinvestment_rate (pd.Series | pd.DataFrame): The reinvestment rate.
        return_on_invested_capital (pd.Series | pd.DataFrame): The return on invested capital,
            NOPAT over the invested capital at the beginning of the period.

    Returns:
        pd.Series | pd.DataFrame: The expected growth rate of the operating income per period
        as a decimal.

    References:
    - Damodaran, A. (2012). "Investment Valuation." Wiley, 3rd edition, chapter 11.
    """
    return reinvestment_rate * return_on_invested_capital


def get_sales_to_capital_ratio(
    revenue: pd.Series | pd.DataFrame,
    invested_capital: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Damodaran's sales-to-capital ratio.

    It is the revenue every unit of invested capital generates, which turns revenue growth
    into the reinvestment it requires (Reinvestment = Change in Revenue / Sales to Capital).

    The formula is as follows:

        - Sales to Capital = Revenue / Invested Capital

    Args:
        revenue (pd.Series | pd.DataFrame): The revenue.
        invested_capital (pd.Series | pd.DataFrame): The invested capital.

    Returns:
        pd.Series | pd.DataFrame: The sales-to-capital ratio, NaN where the invested capital is
        not positive.

    References:
    - Damodaran, A. (2012). "Investment Valuation." Wiley, 3rd edition, chapter 11.
    """
    return revenue / invested_capital.where(invested_capital > 0)


def get_rule_of_40(
    revenue_growth: pd.Series | pd.DataFrame,
    profit_margin: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    The Rule of 40 score of software and other subscription companies: the revenue growth
    plus a profit margin (the free cash flow margin or the EBITDA margin).

    A score of 0.40 (40%) or more is seen as a healthy balance between growth and
    profitability.

    The formula is as follows:

        - Score = Revenue Growth + Profit Margin

    Score is the Rule of 40 score.

    Args:
        revenue_growth (pd.Series | pd.DataFrame): The year-over-year revenue growth as a
            decimal.
        profit_margin (pd.Series | pd.DataFrame): The free cash flow or EBITDA margin as a
            decimal.

    Returns:
        pd.Series | pd.DataFrame: The Rule of 40 score as a decimal (0.40 is the threshold).
    """
    return revenue_growth + profit_margin


def get_magic_number(
    new_revenue: pd.Series | pd.DataFrame,
    selling_and_marketing_expenses: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    The magic number of software and other subscription companies: the annualized revenue
    gained per unit of selling and marketing expenses of the period before.

    A magic number of 1 means that the selling and marketing expenses of a period came back
    as revenue within a year, before the cost of delivering it.

    The formula is as follows:

        - Magic Number = New Revenue / Selling and Marketing Expenses(t-1)

    Args:
        new_revenue (pd.Series | pd.DataFrame): The change in revenue from the period before,
            as an amount per year (times four for a change between two quarters).
        selling_and_marketing_expenses (pd.Series | pd.DataFrame): The selling and marketing
            expenses of the period before, not annualized.

    Returns:
        pd.Series | pd.DataFrame: The magic number, negative where the revenue shrinks and NaN
        where the selling and marketing expenses are not positive.

    References:
    - O'Driscoll, R. (2010). "Magic Number Math." Scale Venture Partners.
    """
    return new_revenue / selling_and_marketing_expenses.where(
        selling_and_marketing_expenses > 0
    )


def get_selling_and_marketing_payback_period(
    new_revenue: pd.Series | pd.DataFrame,
    gross_margin: pd.Series | pd.DataFrame,
    selling_and_marketing_expenses: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    The payback period of the selling and marketing expenses in months: how long the gross
    profit on the revenue gained takes to earn back the expenses of the period before.

    The formula is as follows:

        - Payback Period = 12 * Selling and Marketing Expenses(t-1) / (New Revenue * Gross Margin)

    Args:
        new_revenue (pd.Series | pd.DataFrame): The change in revenue from the period before,
            as an amount per year (times four for a change between two quarters).
        gross_margin (pd.Series | pd.DataFrame): The gross margin as a decimal.
        selling_and_marketing_expenses (pd.Series | pd.DataFrame): The selling and marketing
            expenses of the period before, not annualized.

    Returns:
        pd.Series | pd.DataFrame: The payback period in months, NaN where the revenue gained,
        the gross profit on it or the selling and marketing expenses are not positive.

    References:
    - Ball, J. "Clouded Judgement." (the gross margin adjusted payback of listed companies).
    """
    new_gross_profit = new_revenue.where(new_revenue > 0) * gross_margin.where(
        gross_margin > 0
    )
    return (
        12
        * selling_and_marketing_expenses.where(selling_and_marketing_expenses > 0)
        / new_gross_profit
    )


def get_calculated_billings(
    revenue: pd.Series | pd.DataFrame,
    deferred_revenue: pd.Series | pd.DataFrame,
    beginning_deferred_revenue: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    The calculated billings: the revenue of a period plus the change in deferred revenue, an
    estimate of what a company invoiced its customers in the period.

    The formula is as follows:

        - Calculated Billings = Revenue + Deferred Revenue - Deferred Revenue(t-1)

    Args:
        revenue (pd.Series | pd.DataFrame): The revenue of the period.
        deferred_revenue (pd.Series | pd.DataFrame): The current and non-current deferred
            revenue at the end of the period.
        beginning_deferred_revenue (pd.Series | pd.DataFrame): The current and non-current
            deferred revenue at the start of the period.

    Returns:
        pd.Series | pd.DataFrame: The calculated billings, in the currency of the revenue.

    References:
    - Smartsheet Inc. (2024). Annual report on Form 10-K for the fiscal year ended January 31,
      2024, "Calculated billings".
    """
    return revenue + deferred_revenue - beginning_deferred_revenue


def get_analyst_growth_forecast(
    reported_eps: pd.Series,
    estimated_eps: pd.Series,
    periods_per_year: int = 1,
) -> pd.Series:
    """
    The EPS growth the analysts' consensus implies for the next year and for the years after,
    and the gap between the two (La Porta, 1996; Da and Warachka, 2011).

    With FY1 the first estimated period after the last reported one, FY0 the reported period a
    year before it, FYn the furthest estimated period and Y the years between FY1 and FYn. Short
    Term Growth is the growth over the next year and Long Term Growth the compound growth per year
    from FY1 to FYn.

    The formula is as follows:

    - Short Term Growth = EPS_FY1 / EPS_FY0 - 1
    - Long Term Growth = (EPS_FYn / EPS_FY1)^(1 / Y) - 1
    - Growth Disparity = Long Term Growth - Short Term Growth

    Analysts' long-term growth forecasts are too optimistic for the companies they expect to
    grow fastest, whose shares then underperform (La Porta, 1996), and a long-term forecast far
    above the short-term one predicts lower returns (Da and Warachka, 2011).

    - La Porta, R. (1996). "Expectations and the Cross-Section of Stock Returns." The Journal
      of Finance, 51(5), 1715-1742.
    - Da, Z. and Warachka, M. (2011). "The Disparity between Long-Term and Short-Term
      Forecasted Earnings Growth." Journal of Financial Economics, 100(2), 424-442.

    Args:
        reported_eps (pd.Series): The reported EPS per period (a PeriodIndex).
        estimated_eps (pd.Series): The consensus EPS per period, NaN for a period without
            (enough) analysts.
        periods_per_year (int, optional): 1 for yearly and 4 for quarterly periods. Defaults
            to 1.

    Returns:
        pd.Series: The Last Reported Period, EPS FY0, EPS FY1, Furthest Period, EPS FYn,
        Short-Term Growth, Long-Term Growth and Growth Disparity; a growth is NaN where an EPS
        it compares is zero or negative, the long-term one also with a single estimated
        period.
    """
    result = pd.Series(
        {
            "Last Reported Period": np.nan,
            "EPS FY0": np.nan,
            "EPS FY1": np.nan,
            "Furthest Period": np.nan,
            "EPS FYn": np.nan,
            "Short-Term Growth": np.nan,
            "Long-Term Growth": np.nan,
            "Growth Disparity": np.nan,
        },
        dtype=object,
    )
    reported = reported_eps.dropna()

    if reported.empty:
        return result

    last_reported = reported.index.max()
    future = estimated_eps[estimated_eps.index > last_reported].dropna()

    if future.empty:
        return result

    first, furthest = future.index[0], future.index[-1]
    year_before = first - periods_per_year
    eps_fy0 = reported.get(year_before, np.nan)
    eps_fy1, eps_fyn = float(future.iloc[0]), float(future.iloc[-1])

    short_term = eps_fy1 / eps_fy0 - 1 if eps_fy0 > 0 and eps_fy1 > 0 else np.nan
    years = (furthest - first).n / periods_per_year
    long_term = (
        (eps_fyn / eps_fy1) ** (1 / years) - 1
        if years > 0 and eps_fy1 > 0 and eps_fyn > 0
        else np.nan
    )

    result["Last Reported Period"] = str(last_reported)
    result["EPS FY0"] = eps_fy0
    result["EPS FY1"] = eps_fy1
    result["Furthest Period"] = str(furthest)
    result["EPS FYn"] = eps_fyn
    result["Short-Term Growth"] = short_term
    result["Long-Term Growth"] = long_term
    result["Growth Disparity"] = long_term - short_term

    return result
