"""Intrinsic Value Module"""

__docformat__ = "google"

from math import fsum

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from financetoolkit.models.helpers import align_inputs
from financetoolkit.utilities.error_model import InvalidArgumentError


def get_intrinsic_value(
    cash_flow: float,
    growth_rate: float,
    perpetual_growth_rate: float,
    weighted_average_cost_of_capital: float,
    cash_and_cash_equivalents: float,
    total_debt: float,
    shares_outstanding: float,
    periods: int = 5,
    short_term_investments: float = 0.0,
    minority_interest: float = 0.0,
    preferred_stock: float = 0.0,
    terminal_value: float | None = None,
) -> pd.DataFrame:
    """
    Intrinsic value is a fundamental concept in finance and investing that represents the
    true worth of an asset, independent of its current market price.

    This function estimates the intrinsic value of a company using a Discounted Cash Flow
    (DCF) model: it projects a base cash flow forward at a constant growth rate, discounts a
    terminal value off the final projection, and discounts every projected cash flow back to
    the present at the weighted average cost of capital.

    $$Cash Flow Projection_0$$ is the base cash flow and N the number of periods (`periods`); a
    `terminal_value` that is given replaces the second line.

    The formula is as follows:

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
        - Intrinsic Value = Equity Value / Total Shares Outstanding

    Args:
        cash_flow (float): The base cash flow (e.g. the most recent period's Free Cash Flow)
        used as the starting point for the cash flow projections.
        growth_rate (float): The growth rate used to project the cash flow forward each period.
        perpetual_growth_rate (float): The perpetual (terminal) growth rate used to calculate
        the Terminal Value from the final cash flow projection.
        weighted_average_cost_of_capital (float): The discount rate used to discount the
        projected cash flows and the Terminal Value back to their present value.
        cash_and_cash_equivalents (float): The cash and cash equivalents of the company.
        total_debt (float): The total debt of the company.
        shares_outstanding (float): The total shares outstanding of the company.
        periods (int, optional): The number of periods to project the cash flow for. Defaults to 5.
        short_term_investments (float, optional): The marketable securities that are not cash
        equivalents, added back with the cash. Defaults to 0.0.
        minority_interest (float, optional): The minority (non-controlling) interest, deducted as a
        claim on the Enterprise Value that does not belong to the shareholders. Defaults to 0.0.
        preferred_stock (float, optional): The preferred stock, deducted as a claim senior to the
        common shareholders. Defaults to 0.0.
        terminal_value (float | None, optional): The value at the end of the projection from
        another method (a value driver or exit multiple), used instead of the growing perpetuity.
        Defaults to None.

    Returns:
        pd.DataFrame: A DataFrame containing the Terminal Value, Cash Flow Projection (the last
        projected cash flow), Present Value of Cash Flows, Present Value of Terminal Value,
        Enterprise Value, Equity Value and Intrinsic Value.

    Notes:
    - The results are highly dependent on the input. Therefore, think carefully about each input
    parameter to ensure the results are accurate (given your beliefs).
    - The Weighted Average Cost of Capital must be greater than the Perpetual Growth Rate,
    otherwise the Terminal Value formula divides by a non-positive number. A ValueError is
    raised when it is not.
    - The cash flows are discounted at the end of each period (no mid-year convention), and the
    Terminal Value at the end of the last projected period. The Present Value of Cash Flows and
    the Present Value of Terminal Value add up to the Enterprise Value, which shows how much of
    it comes from the years beyond the projection.
    - The Weighted Average Cost of Capital is the discount rate of the cash flow to all capital
    providers, so the base cash flow should be the Free Cash Flow to the Firm. Debt is subtracted
    from the Enterprise Value afterwards, which counts interest twice when the base cash flow is
    already after interest (such as the reported Free Cash Flow).
    - The cash and the short term investments are added back together, the mirror image of the
    Enterprise Value that deducts cash and marketable securities together (Damodaran). The
    operating cash flows do not include the income on these assets, so they are valued separately.
    - The Enterprise Value of the whole firm also belongs to the minority shareholders of its
    subsidiaries and to the preferred shareholders, so their claims are deducted with the debt
    to arrive at the value of the common equity (Damodaran, Investment Valuation, chapter 16), the
    mirror image of the Enterprise Value that adds them.
    """
    if weighted_average_cost_of_capital <= perpetual_growth_rate:
        raise InvalidArgumentError(
            f"The Weighted Average Cost of Capital ({weighted_average_cost_of_capital}) must be greater "
            f"than the Perpetual Growth Rate ({perpetual_growth_rate}): the Terminal Value of a cash flow "
            "growing at or above the discount rate forever is infinite."
        )

    components = {}

    # Project the cash flow forward. The given cash flow is the latest realized one and is therefore not itself discounted, the projection starts one period after it.  # noqa: E501
    cash_flow_projection = []
    projected_cash_flow = cash_flow

    for _ in range(periods):
        projected_cash_flow = projected_cash_flow * (1 + growth_rate)
        cash_flow_projection.append(projected_cash_flow)

    # The growing perpetuity, unless the terminal value comes from another method.
    if terminal_value is None:
        terminal_value = (
            cash_flow_projection[-1]
            * (1 + perpetual_growth_rate)
            / (weighted_average_cost_of_capital - perpetual_growth_rate)
        )

    # Calculate the Present Value based on the Discounted Cash Flow Formula
    cash_flow_present_value = [
        cash_flow_value / (1 + weighted_average_cost_of_capital) ** (index + 1)
        for index, cash_flow_value in enumerate(cash_flow_projection)
    ]

    # The Terminal Value sits at the end of the projection horizon and is therefore discounted over the number of periods, not one period further.  # noqa: E501
    terminal_value_present_value = (
        terminal_value / (1 + weighted_average_cost_of_capital) ** periods
    )

    # Calculate the Enterprise Value, using fsum so the total is correctly rounded rather than accumulation-order dependent (builtin sum only compensates on 3.12+)  # noqa: E501
    enterprise_value = fsum([*cash_flow_present_value, terminal_value_present_value])

    # Calculate the Equity Value: the cash and the marketable securities belong to the shareholders on top of the operating Enterprise Value, while the debt, the minority interest and the preferred stock are claims ahead of them.  # noqa: E501
    equity_value = (
        enterprise_value
        + cash_and_cash_equivalents
        + short_term_investments
        - total_debt
        - minority_interest
        - preferred_stock
    )

    # Calculate the Intrinsic Value; without shares (none reported, or 0) there is no value
    # per share rather than an infinite one.
    intrinsic_value = (
        equity_value / shares_outstanding if shares_outstanding > 0 else np.nan
    )

    # Combine the components into a dictionary
    components = {
        "Terminal Value": terminal_value,
        "Cash Flow Projection": cash_flow_projection[-1],
        "Present Value of Cash Flows": fsum(cash_flow_present_value),
        "Present Value of Terminal Value": terminal_value_present_value,
        "Enterprise Value": enterprise_value,
        "Equity Value": equity_value,
        "Intrinsic Value": intrinsic_value,
    }

    return pd.DataFrame.from_dict(
        components, orient="index", columns=[f"Periods = {periods}"]
    )


def get_gordon_growth_model(
    dividends_per_share: float,
    rate_of_return: float,
    growth_rate: float,
):
    """
    Calculates the intrinsic value of a stock using the Gordon Growth Model.

    The Gordon Growth Model is a method for calculating the intrinsic
    value of a stock, based on a future series of dividends that grow at a constant rate. It
    is a popular and straightforward variant of the dividend discount model (DDM). The Gordon
    Growth Model assumes that dividends increase at a constant rate indefinitely. The model is
    named after Myron J. Gordon, Professor Emeritus of Finance at the Rotman School of
    Management, University of Toronto, who originally published it (with Eli Shapiro) in 1956
    and developed it further in a 1959 paper.

    The formula is as follows:

    - Intrinsic Value = (Dividends Per Share * (1 + Growth Rate)) / (Rate of Return - Growth Rate)

    Also known as: Gordon Growth Model, GGM, dividend discount model (single-stage/constant-growth
    variant).

    Args:
        dividends_per_share (float): the dividends per share.
        rate_of_return (float): the rate of return.
        growth_rate (float): the growth rate.

    Returns:
        float: the intrinsic value of the stock.

    Notes:
    - The Rate of Return must be greater than the Growth Rate, otherwise the formula divides by a
    non-positive number. A ValueError is raised when it is not.

    References:
    - Gordon, Myron J. "Dividends, Earnings, and Stock Prices." The Review of Economics and
    Statistics, Vol. 41, No. 2, 1959, pp. 99-105.
    """
    if rate_of_return <= growth_rate:
        raise InvalidArgumentError(
            f"The Rate of Return ({rate_of_return}) must be greater than the Growth Rate ({growth_rate}): "
            "dividends growing at or above the discount rate forever have an infinite value."
        )

    return (dividends_per_share * (1 + growth_rate)) / (rate_of_return - growth_rate)


def get_economic_profit_value(
    net_operating_profit_after_taxes: float,
    invested_capital: float,
    growth_rate: float,
    perpetual_growth_rate: float,
    weighted_average_cost_of_capital: float,
    return_on_new_invested_capital: float,
    cash_and_cash_equivalents: float,
    total_debt: float,
    shares_outstanding: float,
    periods: int = 5,
    short_term_investments: float = 0.0,
    minority_interest: float = 0.0,
    preferred_stock: float = 0.0,
) -> pd.DataFrame:
    """
    The economic profit valuation shows a company's value as the capital invested in it plus
    the present value of the economic profits it will earn on that capital above its cost.

    It is the valuation of Koller, Goedhart and Wessels (2020, chapter 10), equal to a DCF with
    the same assumptions, but it shows where the value comes from: a company that earns its cost
    of capital is worth the capital invested in it, and everything above that is the value of its
    economic profits. The NOPAT and the invested capital grow at the growth rate during the
    projection, so the return on the capital at the start of each year stays that of the latest
    year:

        - NOPAT_t = NOPAT * (1 + Growth Rate)^t and Invested Capital_t = Invested Capital * (1 +
          Growth Rate)^t
        - Economic Profit_t = NOPAT_t - WACC * Invested Capital(t-1)
        - Continuing Value = Economic Profit(T+1) / WACC + NOPAT(T+1) * (g / RONIC) * (RONIC - WACC) /
          (WACC * (WACC - g)), with g the Perpetual Growth Rate, NOPAT_T+1 = NOPAT_T * (1 + g) and
          Economic Profit_T+1 = NOPAT_T+1 - WACC * Invested Capital_T
        - Enterprise Value = Invested Capital + Sum of Economic Profit_t / (1 + WACC)^t for t = 1 to
          T + Continuing Value / (1 + WACC)^T
        - Equity Value = Enterprise Value + Cash and Cash Equivalents + Short Term Investments -
          Total Debt - Minority Interest - Preferred Stock

    - Koller, T., Goedhart, M. and Wessels, D. (2020). "Valuation: Measuring and Managing the
      Value of Companies." Wiley, 7th edition, chapters 10 and 14.

    Args:
        net_operating_profit_after_taxes (float): The NOPAT of the latest year.
        invested_capital (float): The invested capital at the end of the latest year.
        growth_rate (float): The yearly growth during the projection.
        perpetual_growth_rate (float): The growth after the projection.
        weighted_average_cost_of_capital (float): The discount rate.
        return_on_new_invested_capital (float): The return on the new investments after the
            projection (RONIC).
        cash_and_cash_equivalents (float): The cash and cash equivalents.
        total_debt (float): The total debt.
        shares_outstanding (float): The number of shares outstanding.
        periods (int, optional): The number of projection years. Defaults to 5.
        short_term_investments (float, optional): Added with the cash. Defaults to 0.0.
        minority_interest (float, optional): Deducted with the debt. Defaults to 0.0.
        preferred_stock (float, optional): Deducted with the debt. Defaults to 0.0.

    Returns:
        pd.DataFrame: The Invested Capital, the Economic Profit of the last projected year, the
        Present Value of Economic Profits, the Continuing Value, the Present Value of Continuing
        Value, the Enterprise Value, the Equity Value and the Intrinsic Value per share, in one
        column named after the periods.

    Raises:
        ValueError: When the WACC is not above the perpetual growth rate or the RONIC is not
            positive.
    """
    wacc = weighted_average_cost_of_capital
    if wacc <= perpetual_growth_rate:
        raise InvalidArgumentError(
            f"The Weighted Average Cost of Capital ({wacc}) must be greater than the Perpetual "
            f"Growth Rate ({perpetual_growth_rate}): the continuing value is infinite otherwise."
        )
    if not return_on_new_invested_capital > 0:
        raise InvalidArgumentError(
            f"The return on new invested capital ({return_on_new_invested_capital}) must be positive."
        )

    years = np.arange(1, periods + 1)
    nopat = net_operating_profit_after_taxes * (1 + growth_rate) ** years
    opening_capital = invested_capital * (1 + growth_rate) ** (years - 1)
    economic_profits = nopat - wacc * opening_capital
    present_value = fsum(economic_profits / (1 + wacc) ** years)

    next_nopat = nopat[-1] * (1 + perpetual_growth_rate)
    next_economic_profit = (
        next_nopat - wacc * invested_capital * (1 + growth_rate) ** periods
    )
    continuing_value = next_economic_profit / wacc + next_nopat * (
        perpetual_growth_rate / return_on_new_invested_capital
    ) * (return_on_new_invested_capital - wacc) / (
        wacc * (wacc - perpetual_growth_rate)
    )
    continuing_present_value = continuing_value / (1 + wacc) ** periods

    enterprise_value = invested_capital + present_value + continuing_present_value
    equity_value = (
        enterprise_value
        + cash_and_cash_equivalents
        + short_term_investments
        - total_debt
        - minority_interest
        - preferred_stock
    )

    components = {
        "Invested Capital": invested_capital,
        "Economic Profit Projection": economic_profits[-1],
        "Present Value of Economic Profits": present_value,
        "Continuing Value": continuing_value,
        "Present Value of Continuing Value": continuing_present_value,
        "Enterprise Value": enterprise_value,
        "Equity Value": equity_value,
        "Intrinsic Value": (
            equity_value / shares_outstanding if shares_outstanding > 0 else np.nan
        ),
    }

    return pd.DataFrame.from_dict(
        components, orient="index", columns=[f"Periods = {periods}"]
    )


def get_graham_number(
    earnings_per_share: pd.Series | pd.DataFrame,
    book_value_per_share: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the Graham Number, a conservative estimate of a stock's fair value based
    on its earnings and book value, as devised by Benjamin Graham.

    Args:
        earnings_per_share (float or pd.Series): Earnings per share of the company.
        book_value_per_share (float or pd.Series): Book value per share of the company.

    Returns:
        float | pd.Series: The Graham Number value, missing where earnings or book value
        are not positive.
    """
    # The formula assumes a profitable company with positive equity: a loss and negative
    # equity would multiply into a positive fair value, and a single negative one into
    # the square root of a negative number.
    product = 22.5 * earnings_per_share * book_value_per_share
    profitable_with_equity = (earnings_per_share > 0) & (book_value_per_share > 0)

    if isinstance(product, pd.Series | pd.DataFrame):
        return np.sqrt(product.where(profitable_with_equity))

    return float(np.sqrt(product)) if profitable_with_equity else np.nan


def get_graham_intrinsic_value(
    earnings_per_share: float | pd.Series | pd.DataFrame,
    growth_rate: float | pd.Series | pd.DataFrame,
    bond_yield: float | pd.Series | pd.DataFrame,
) -> float | pd.Series | pd.DataFrame:
    """
    Calculate the intrinsic value of a share with Benjamin Graham's growth formula, in the
    form he gave it in 1974 with the yield of high grade corporate bonds.

    Graham wrote g, the expected annual growth rate of the earnings over the next 7 to 10
    years, and Y, the current yield of AAA corporate bonds, in percent (5 for 5%), and 4.4 is
    the average AAA yield of 1962. Here both are decimals (0.05 for 5%), which the formula
    multiplies by 100 before it applies Graham's constants, so the value is the same.

    The formula is as follows:

        - Intrinsic Value = Earnings per Share * (8.5 + 2 * g * 100) * 4.4 / (Y * 100)

    Args:
        earnings_per_share (float | pd.Series | pd.DataFrame): The annual earnings per share.
        growth_rate (float | pd.Series | pd.DataFrame): The expected annual growth rate of
            the earnings, as a decimal.
        bond_yield (float | pd.Series | pd.DataFrame): The yield of AAA corporate bonds, as a
            decimal.

    Returns:
        float | pd.Series | pd.DataFrame: The intrinsic value per share, NaN where the
        earnings or the bond yield are not positive.

    References:
    - Graham, Benjamin. "The Intelligent Investor." Fourth revised edition, Harper & Row,
    1973, chapter 11 (Intrinsic Value = Earnings per Share x (8.5 + 2 x g)).
    - Graham, Benjamin. "The Decade 1965-1974: Its Significance for Financial Analysts." In
    "The Renaissance of Value," Financial Analysts Research Foundation, 1974 (the $$4.4 / Y$$
    adjustment).
    """
    # Graham's constants are in percent: 8.5 is the multiple of a company without growth,
    # 2 the multiple per percentage point of growth and 4.4 the AAA yield of 1962 in percent.
    value = (
        earnings_per_share * (8.5 + 2 * growth_rate * 100) * 4.4 / (bond_yield * 100)
    )

    # A loss has no growth value, and a yield of zero or less divides by nothing meaningful.
    valid = (earnings_per_share > 0) & (bond_yield > 0)

    if isinstance(valid, pd.Series | pd.DataFrame):
        return value.where(valid)
    if isinstance(value, pd.Series | pd.DataFrame):
        return value if valid else value * np.nan

    return float(value) if valid else np.nan


def get_free_cash_flow_to_firm(
    net_operating_profit_after_taxes: float | pd.Series | pd.DataFrame,
    depreciation_and_amortization: float | pd.Series | pd.DataFrame,
    capital_expenditure: float | pd.Series | pd.DataFrame,
    change_in_net_working_capital: float | pd.Series | pd.DataFrame,
) -> float | pd.Series | pd.DataFrame:
    """
    Free Cash Flow to the Firm (FCFF) is the cash flow available to all providers of
    capital, both debt and equity holders.

    It is what is left after the company has paid all of its operating expenses and invested
    in the assets (fixed assets and working capital) needed to sustain its operations.
    Because it is measured before any financing cash flows (interest, debt repayments or
    issuances, dividends), FCFF is capital-structure neutral, which makes it the appropriate
    cash flow to discount at the Weighted Average Cost of Capital (WACC) when valuing the
    Enterprise Value of a company directly (as opposed to FCFE, which values equity directly
    and should be discounted at the Cost of Equity).

    The formula is as follows:

        - FCFF = NOPAT + Depreciation and Amortization - Capital Expenditure -
        Change in Net Working Capital

    Also known as: FCFF, unlevered free cash flow.

    Args:
        net_operating_profit_after_taxes (float | pd.Series | pd.DataFrame): The Net
        Operating Profit After Taxes (NOPAT), i.e. EBIT * (1 - Effective Tax Rate). See
        `get_net_operating_profit_after_taxes` in the EVA module.
        depreciation_and_amortization (float | pd.Series | pd.DataFrame): The depreciation
        and amortization of the company, added back because it is a non-cash expense.
        capital_expenditure (float | pd.Series | pd.DataFrame): The capital expenditure of
        the company, expressed as a positive number representing the amount of cash spent on
        fixed assets.
        change_in_net_working_capital (float | pd.Series | pd.DataFrame): The change in net
        working capital of the company, expressed as a positive number when working capital
        has increased (a use of cash) and a negative number when it has decreased (a source
        of cash).

    Returns:
        float | pd.Series | pd.DataFrame: The Free Cash Flow to the Firm (FCFF).

    Notes:
    - This function expects `capital_expenditure` and `change_in_net_working_capital` as
    positive-magnitude figures (spend / increase), matching the standard academic formula.
    Financial statement data sources, including the cash flow statement used elsewhere in
    this toolkit, often store these figures using a cash-flow-impact sign convention instead
    (i.e. a use of cash is already negative); when sourcing these inputs from such a
    statement, negate them first so they match the convention expected here.
    - FCFF is the cash flow base typically used together with the Weighted Average Cost of
    Capital (WACC) in a DCF valuation, see `get_intrinsic_value`.
    """
    if not isinstance(
        net_operating_profit_after_taxes, int | float | pd.Series | pd.DataFrame
    ):
        raise TypeError(
            "net_operating_profit_after_taxes must be a float, pd.Series or pd.DataFrame, "
            f"not {type(net_operating_profit_after_taxes)}."
        )

    return (
        net_operating_profit_after_taxes
        + depreciation_and_amortization
        - capital_expenditure
        - change_in_net_working_capital
    )


def get_free_cash_flow_to_equity(
    net_income: float | pd.Series | pd.DataFrame,
    depreciation_and_amortization: float | pd.Series | pd.DataFrame,
    capital_expenditure: float | pd.Series | pd.DataFrame,
    change_in_net_working_capital: float | pd.Series | pd.DataFrame,
    net_borrowing: float | pd.Series | pd.DataFrame,
) -> float | pd.Series | pd.DataFrame:
    """
    Free Cash Flow to Equity (FCFE) is the cash flow available to a company's common equity
    holders.

    It is what is left after all operating expenses, reinvestment needs (capital expenditure
    and working capital), and net payments to (or from) debt holders have been accounted
    for. Unlike FCFF, FCFE is a levered cash flow measure, so it should be discounted at the
    Cost of Equity, not the Weighted Average Cost of Capital, when used in a valuation.

    The formula is as follows:

        - FCFE = Net Income + Depreciation and Amortization - Capital Expenditure -
          Change in Net Working Capital + Net Borrowing

    Also known as: FCFE, levered free cash flow.

    Args:
        net_income (float | pd.Series | pd.DataFrame): The net income (or loss) of a company
        for the period.
        depreciation_and_amortization (float | pd.Series | pd.DataFrame): The depreciation
        and amortization of the company, added back because it is a non-cash expense.
        capital_expenditure (float | pd.Series | pd.DataFrame): The capital expenditure of
        the company, expressed as a positive number representing the amount of cash spent on
        fixed assets.
        change_in_net_working_capital (float | pd.Series | pd.DataFrame): The change in net
        working capital of the company, expressed as a positive number when working capital
        has increased (a use of cash) and a negative number when it has decreased (a source
        of cash).
        net_borrowing (float | pd.Series | pd.DataFrame): The net amount of new debt raised
        during the period (new debt issued minus debt repaid), expressed as a positive number
        when the company is a net borrower and a negative number when it is a net repayer of
        debt.

    Returns:
        float | pd.Series | pd.DataFrame: The Free Cash Flow to Equity (FCFE).

    Notes:
    - This function expects `capital_expenditure` and `change_in_net_working_capital` as
    positive-magnitude figures (spend / increase), matching the standard academic formula and
    mirroring `get_free_cash_flow_to_firm`. Financial statement data sources often store these
    figures using a cash-flow-impact sign convention instead (i.e. a use of cash is already
    negative); when sourcing these inputs from such a statement, negate them first.
    `net_borrowing`, by contrast, is typically already reported using the cash-flow-impact
    convention directly (positive = cash inflow from net new debt) and does not need negating.
    - FCFE can also be derived from FCFF as: FCFE = FCFF - Interest Expense *
    (1 - Effective Tax Rate) + Net Borrowing. The direct formula used here avoids the need to
    separately track interest expense.
    """
    if not isinstance(net_income, int | float | pd.Series | pd.DataFrame):
        raise TypeError(
            f"net_income must be a float, pd.Series or pd.DataFrame, not {type(net_income)}."
        )

    return (
        net_income
        + depreciation_and_amortization
        - capital_expenditure
        - change_in_net_working_capital
        + net_borrowing
    )


def get_two_stage_dividend_discount_model(
    dividends_per_share: float,
    rate_of_return: float,
    high_growth_rate: float,
    stable_growth_rate: float,
    high_growth_periods: int = 5,
    transition_periods: int = 0,
) -> pd.DataFrame:
    """
    The Two-Stage Dividend Discount Model extends the (single-stage) Gordon Growth Model to
    companies that are not expected to grow at a constant rate forever.

    It explicitly projects and discounts dividends over an initial "high-growth" phase (e.g.
    a young, fast-growing company), and then, from the end of that phase onward, assumes
    dividends settle into perpetual growth at a lower, more sustainable "stable" rate —
    valued with the Gordon Growth Model as a terminal value.

    N is the number of high-growth periods (`high_growth_periods`), t runs from 1 to N, and
    the formula is that without transition periods. With M transition periods, their
    dividends are discounted the same way, the Terminal Value grows from the last transition
    dividend and is discounted over $$N + M$$ periods.

    The formula is as follows:

        - Dividend Projection_t = Dividends Per Share * (1 + High Growth Rate)^t
        - High Growth Phase Present Value = sum(t=1..N, Dividend Projection_t / (1 + Rate of
          Return)^t)
        - Terminal Value = Dividend Projection_N * (1 + Stable Growth
          Rate) / (Rate of Return - Stable Growth Rate)
        - Terminal Value Present Value = Terminal Value / (1 + Rate of Return)^N
        - Intrinsic Value = High Growth Phase Present Value + Terminal Value Present Value

    Also known as: two-stage DDM, two-stage dividend discount model.

    Args:
        dividends_per_share (float): The most recent (base) dividends per share, used as the
        starting point for the high-growth phase projections.
        rate_of_return (float): The discount rate (required rate of return) used to discount
        both the high-growth phase dividends and the Terminal Value back to their present
        value.
        high_growth_rate (float): The constant growth rate applied to dividends during the
        explicit high-growth phase.
        stable_growth_rate (float): The perpetual (terminal) growth rate applied to dividends
        from the end of the high-growth phase onward.
        high_growth_periods (int, optional): The number of periods in the explicit
        high-growth phase. Defaults to 5.
        transition_periods (int, optional): The number of periods between the high-growth
        phase and the stable phase in which the growth rate declines linearly from the high to
        the stable growth rate, which makes it the Three-Stage Dividend Discount Model. In
        transition period k (of n) dividends grow at High Growth Rate - (High Growth Rate -
        Stable Growth Rate) * k / (n + 1). Defaults to 0, no transition phase.

    Returns:
        pd.DataFrame: A DataFrame containing the final high-growth dividend, the present
        value of the high-growth phase, the present value of the transition phase (only with
        transition periods), the Terminal Value (and its present value), and the resulting
        Intrinsic Value.

    Notes:
    - The Rate of Return must be greater than the Stable Growth Rate, otherwise the Terminal
    Value formula divides by a non-positive number. A ValueError is raised when it is not.
    - The results are highly dependent on the input assumptions, in particular the length of
    the high-growth phase and the two growth rates. A high-growth rate that is maintained for
    too long, or a stable growth rate too close to the discount rate, will produce unrealistic
    valuations.
    - Unlike the single-stage Gordon Growth Model, this model allows the high-growth phase to
    exceed the discount rate (i.e. `high_growth_rate` can be greater than `rate_of_return`),
    since that phase is discounted explicitly rather than valued as a perpetuity.
    """
    if not isinstance(dividends_per_share, int | float):
        raise TypeError(
            "dividends_per_share must be a float or int, "
            f"not {type(dividends_per_share)}."
        )

    if rate_of_return <= stable_growth_rate:
        raise InvalidArgumentError(
            f"The Rate of Return ({rate_of_return}) must be greater than the Stable Growth Rate "
            f"({stable_growth_rate}): dividends growing at or above the discount rate forever have an "
            "infinite Terminal Value."
        )

    dividend_projection = [dividends_per_share]

    for _ in range(1, high_growth_periods + 1):
        dividend_projection.append(dividend_projection[-1] * (1 + high_growth_rate))

    # fsum rather than sum so the total is correctly rounded rather than accumulation-order dependent (builtin sum only compensates on 3.12+)  # noqa: E501
    high_growth_present_value = fsum(
        dividend / (1 + rate_of_return) ** period
        for period, dividend in enumerate(dividend_projection[1:], start=1)
    )

    final_high_growth_dividend = dividend_projection[-1]

    # The growth rate steps down in equal parts from the high to the stable rate, reaching the stable rate in the first period after the transition.  # noqa: E501
    transition_growth_rates = [
        high_growth_rate
        - (high_growth_rate - stable_growth_rate) * period / (transition_periods + 1)
        for period in range(1, transition_periods + 1)
    ]
    for growth_rate in transition_growth_rates:
        dividend_projection.append(dividend_projection[-1] * (1 + growth_rate))

    transition_present_value = fsum(
        dividend / (1 + rate_of_return) ** period
        for period, dividend in enumerate(
            dividend_projection[high_growth_periods + 1 :],
            start=high_growth_periods + 1,
        )
    )

    explicit_periods = high_growth_periods + transition_periods
    terminal_value = (
        dividend_projection[-1]
        * (1 + stable_growth_rate)
        / (rate_of_return - stable_growth_rate)
    )
    terminal_value_present_value = (
        terminal_value / (1 + rate_of_return) ** explicit_periods
    )

    intrinsic_value = (
        high_growth_present_value
        + transition_present_value
        + terminal_value_present_value
    )

    components = {
        "Final High-Growth Dividend": final_high_growth_dividend,
        "High-Growth Phase Present Value": high_growth_present_value,
    }
    if transition_periods:
        components["Transition Phase Present Value"] = transition_present_value
    components |= {
        "Terminal Value": terminal_value,
        "Terminal Value Present Value": terminal_value_present_value,
        "Intrinsic Value": intrinsic_value,
    }

    return pd.DataFrame.from_dict(
        components,
        orient="index",
        columns=[
            f"High-Growth Periods = {high_growth_periods}"
            + (
                f", Transition Periods = {transition_periods}"
                if transition_periods
                else ""
            )
        ],
    )


def get_h_model(
    dividends_per_share: float | pd.Series | pd.DataFrame,
    rate_of_return: float,
    high_growth_rate: float,
    stable_growth_rate: float,
    high_growth_periods: int = 10,
) -> float | pd.Series | pd.DataFrame:
    """
    The H-Model of Fuller and Hsia (1984) shows the value of a stock whose dividend growth
    declines linearly to a stable rate.

    The growth starts at a high rate and declines over a number of periods, after which it
    grows at the stable rate forever. It approximates the three-stage dividend discount
    model in one closed-form expression: the Gordon Growth Model at the stable rate, plus
    the value of the extra growth during the decline.

    H is the half-life of the high-growth period.

    The formula is as follows:

        - H = High Growth Periods / 2
        - Intrinsic Value = Dividends Per Share * (1 + Stable Growth Rate) / (Rate of Return -
          Stable Growth Rate) + Dividends Per Share * H * (High Growth Rate - Stable Growth Rate) /
          (Rate of Return - Stable Growth Rate)

    Also known as: H-Model, Fuller-Hsia model.

    Args:
        dividends_per_share (float | pd.Series | pd.DataFrame): The current (annual) dividends
        per share.
        rate_of_return (float): The required rate of return.
        high_growth_rate (float): The growth rate at the start of the decline.
        stable_growth_rate (float): The growth rate the decline ends at and that holds forever
        after it.
        high_growth_periods (int, optional): The number of years over which the growth rate
        declines from the high to the stable rate. Defaults to 10.

    Returns:
        float | pd.Series | pd.DataFrame: The intrinsic value per share.

    Notes:
    - The Rate of Return must be greater than the Stable Growth Rate; a ValueError is raised
    when it is not.
    - The H-Model is an approximation: it is close to the exact value of a linearly declining
    growth rate when the high-growth period is short or the gap between the two growth rates
    is small, and overstates it as either grows.
    - Fuller, R. J. and C.-C. Hsia, "A Simplified Common Stock Valuation Model," Financial
    Analysts Journal 40(5), 1984, pp. 49-56.
    """
    if rate_of_return <= stable_growth_rate:
        raise InvalidArgumentError(
            f"The Rate of Return ({rate_of_return}) must be greater than the Stable Growth Rate "
            f"({stable_growth_rate}): dividends growing at or above the discount rate forever "
            "have an infinite value."
        )

    half_life = high_growth_periods / 2
    spread = rate_of_return - stable_growth_rate

    return (
        dividends_per_share * (1 + stable_growth_rate) / spread
        + dividends_per_share
        * half_life
        * (high_growth_rate - stable_growth_rate)
        / spread
    )


def get_justified_price_to_earnings(
    payout_ratio: pd.Series | pd.DataFrame,
    rate_of_return: float | pd.DataFrame,
    growth_rate: pd.Series | pd.DataFrame,
    leading: bool = False,
) -> pd.Series | pd.DataFrame:
    """
    The justified Price-to-Earnings ratio is the P/E (PE in the formula) the Gordon Growth Model implies for a
    company that pays out a constant share of its earnings, which grow at a constant rate.

    The formula is as follows:

        - Justified Trailing PE = Payout Ratio * (1 + Growth Rate) / (Rate of Return - Growth
        Rate)
        - Justified Leading PE = Payout Ratio / (Rate of Return - Growth Rate)

    Args:
        payout_ratio (pd.Series | pd.DataFrame): The dividends as a share of the earnings.
        rate_of_return (float | pd.DataFrame): The required rate of return, one number or one
        per company and period.
        growth_rate (pd.Series | pd.DataFrame): The constant growth rate of the earnings and
        dividends.
        leading (bool, optional): Whether to return the leading P/E (on next year's earnings)
        instead of the trailing P/E (on the last year's earnings). Defaults to False.

    Returns:
        pd.Series | pd.DataFrame: The justified P/E. NaN where the growth rate is at or above
        the rate of return, where the model has no finite value.
    """
    payout_ratio, rate_of_return, growth_rate = align_inputs(
        payout_ratio, rate_of_return, growth_rate
    )
    spread = rate_of_return - growth_rate
    spread = spread.where(spread > 0)
    if leading:
        return payout_ratio / spread
    return payout_ratio * (1 + growth_rate) / spread


def get_justified_price_to_book(
    return_on_equity: pd.Series | pd.DataFrame,
    rate_of_return: float | pd.DataFrame,
    growth_rate: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    The justified Price-to-Book ratio is the P/B (PB in the formula) the residual income model implies for a
    company with a constant Return on Equity whose book value grows at a constant rate.

    The formula is as follows:

        - Justified PB = (Return on Equity - Growth Rate) / (Rate of Return - Growth Rate)

    Args:
        return_on_equity (pd.Series | pd.DataFrame): The Return on Equity, on the equity at the
        beginning of the period.
        rate_of_return (float | pd.DataFrame): The required rate of return, one number or one
        per company and period.
        growth_rate (pd.Series | pd.DataFrame): The constant growth rate of the book value.

    Returns:
        pd.Series | pd.DataFrame: The justified P/B. NaN where the growth rate is at or above
        the rate of return, where the model has no finite value.
    """
    return_on_equity, rate_of_return, growth_rate = align_inputs(
        return_on_equity, rate_of_return, growth_rate
    )
    spread = rate_of_return - growth_rate
    spread = spread.where(spread > 0)
    return (return_on_equity - growth_rate) / spread


def get_residual_income(
    net_income: float | pd.Series | pd.DataFrame,
    cost_of_equity: float | pd.Series | pd.DataFrame,
    book_value_of_equity: float | pd.Series | pd.DataFrame,
) -> float | pd.Series | pd.DataFrame:
    """
    Residual Income is a measure of the profit a company generates in excess of the return
    required by its equity holders.

    It is the equity-side counterpart to Economic Value Added (EVA): where EVA nets the cost
    of both debt and equity capital off of NOPAT, Residual Income nets only the cost of
    equity capital off of Net Income, since equity holders' claim is on Net Income (a profit
    already net of interest paid to debt holders). It underpins the Residual Income Model,
    an alternative equity valuation lens to a traditional Discounted Cash Flow (DCF) that is
    particularly useful when a company's free cash flows are negative or unpredictable but
    its accounting earnings are more stable.

    The formula is as follows:

        - Residual Income_t = Net Income_t - (Cost of Equity * Book Value of Equity(t-1))

    Also known as: RI, economic profit (equity variant), abnormal earnings.

    Args:
        net_income (float | pd.Series | pd.DataFrame): The net income (or loss) of a company
        for the period.
        cost_of_equity (float | pd.Series | pd.DataFrame): The cost of equity, i.e. the
        return required by the company's shareholders. See `get_cost_of_equity` in the WACC
        module.
        book_value_of_equity (float | pd.Series | pd.DataFrame): The book value of common
        equity of the company (Total Shareholder Equity, excluding preferred equity) at the
        beginning of the period, i.e. the capital the shareholders had invested while the Net
        Income was earned (Ohlson, 1995).

    Returns:
        float | pd.Series | pd.DataFrame: The Residual Income.

    Notes:
    - A positive Residual Income indicates that the company generated more profit than
    equity holders required given the capital they have invested, i.e. it created value for
    shareholders beyond their opportunity cost.
    - A negative Residual Income indicates the company failed to earn its equity holders'
    required return, even though it may still have reported a positive Net Income.
    - Unlike Economic Value Added, which is scaled by Invested Capital (debt + equity),
    Residual Income is scaled only by the Book Value of Equity, making it the natural
    equity-only analogue used together with a Residual Income valuation model, in the same
    way FCFE is the equity-only analogue of FCFF in a cash-flow-based valuation.

    References:
    - Ohlson, James A. "Earnings, Book Values, and Dividends in Equity Valuation."
    Contemporary Accounting Research, Vol. 11, No. 2, 1995, pp. 661-687.
    """
    if not isinstance(net_income, int | float | pd.Series | pd.DataFrame):
        raise TypeError(
            f"net_income must be a float, pd.Series or pd.DataFrame, not {type(net_income)}."
        )

    return net_income - (cost_of_equity * book_value_of_equity)


def _equity_value_per_share(
    cash_flow: float | np.ndarray,
    growth_rate: float | np.ndarray,
    perpetual_growth_rate: float | np.ndarray,
    weighted_average_cost_of_capital: float | np.ndarray,
    net_cash: float,
    shares_outstanding: float,
    periods: int,
) -> float | np.ndarray:
    """
    The DCF value per share of `get_intrinsic_value`, written so that every rate may also be
    an array of scenarios.
    """
    years = np.arange(1, periods + 1)
    growth = np.asarray(growth_rate, dtype=float)[..., None]
    perpetual = np.asarray(perpetual_growth_rate, dtype=float)
    wacc = np.asarray(weighted_average_cost_of_capital, dtype=float)
    projections = cash_flow * (1 + growth) ** years
    present_value = (projections / (1 + wacc[..., None]) ** years).sum(axis=-1)
    terminal = projections[..., -1] * (1 + perpetual) / (wacc - perpetual)
    enterprise_value = present_value + terminal / (1 + wacc) ** periods
    # Without shares (0 reported) there is no value per share rather than an infinite one.
    if not shares_outstanding > 0:
        return np.full(np.shape(enterprise_value), np.nan)

    return (enterprise_value + net_cash) / shares_outstanding


def get_implied_growth_rate(
    share_price: float,
    cash_flow: float,
    perpetual_growth_rate: float,
    weighted_average_cost_of_capital: float,
    cash_and_cash_equivalents: float,
    total_debt: float,
    shares_outstanding: float,
    periods: int = 5,
    short_term_investments: float = 0.0,
    minority_interest: float = 0.0,
    preferred_stock: float = 0.0,
) -> float:
    """
    The growth rate the share price implies (a reverse DCF).

    It is the yearly growth of the cash flow over the projection periods at which the
    Discounted Cash Flow value per share of `get_intrinsic_value` equals the share price.
    Rather than asking what a company is worth, it asks what the market expects, which can
    then be judged against the company's history and prospects.

    For more information, see the following book:

    - Rappaport, A. and Mauboussin, M.J. (2001). "Expectations Investing: Reading Stock
      Prices for Better Returns." Harvard Business School Press.

    Args:
        share_price (float): The current share price.
        cash_flow (float): The base cash flow, e.g. the latest Free Cash Flow.
        perpetual_growth_rate (float): The growth after the projection periods.
        weighted_average_cost_of_capital (float): The discount rate.
        cash_and_cash_equivalents (float): The cash and cash equivalents.
        total_debt (float): The total debt.
        shares_outstanding (float): The number of shares outstanding.
        periods (int, optional): The number of projection periods. Defaults to 5.
        short_term_investments (float, optional): The marketable securities that are not cash
            equivalents, added with the cash. Defaults to 0.0.
        minority_interest (float, optional): The minority interest, deducted with the debt.
            Defaults to 0.0.
        preferred_stock (float, optional): The preferred stock, deducted with the debt.
            Defaults to 0.0.

    Returns:
        float: The implied yearly growth rate, or NaN when no growth rate between -90% and
        +500% a year reproduces the share price (e.g. a negative cash flow).
    """
    if cash_flow <= 0 or weighted_average_cost_of_capital <= perpetual_growth_rate:
        return np.nan

    # The same net claims as get_intrinsic_value, so that the implied growth rate put back
    # into it returns the share price.
    net_cash = (
        cash_and_cash_equivalents
        + short_term_investments
        - total_debt
        - minority_interest
        - preferred_stock
    )

    def difference(growth: float) -> float:
        return (
            float(
                _equity_value_per_share(
                    cash_flow,
                    growth,
                    perpetual_growth_rate,
                    weighted_average_cost_of_capital,
                    net_cash,
                    shares_outstanding,
                    periods,
                )
            )
            - share_price
        )

    lower, upper = -0.9, 5.0
    # No sign change, or a missing input (NaN), means no growth rate gives the price.
    if not difference(lower) * difference(upper) <= 0:
        return np.nan

    return float(brentq(difference, lower, upper, maxiter=500))


def get_competitive_advantage_period(
    share_price: float,
    net_operating_profit_after_taxes: float,
    growth_rate: float,
    return_on_new_invested_capital: float,
    weighted_average_cost_of_capital: float,
    cash_and_cash_equivalents: float,
    total_debt: float,
    shares_outstanding: float,
    short_term_investments: float = 0.0,
    minority_interest: float = 0.0,
    preferred_stock: float = 0.0,
    maximum_years: int = 100,
) -> tuple[float, float]:
    """
    The market-implied competitive advantage period: the number of years of value-creating
    growth the share price implies.

    Mauboussin and Johnson (1997) split a company's value into the value of its current
    operations, its NOPAT as a perpetuity without growth, and the value its future investments
    create while it earns more than its cost of capital on them. The competitive advantage
    period is how many years of such investments the share price pays for:

        - Steady-State Value = NOPAT / WACC
        - Investment_t = NOPAT * (1 + g)^(t-1) * g / RONIC
        - Value Created_t = Investment_t * (RONIC - WACC) / (WACC * (1 + WACC)^t)
        - Value(T) = (Steady-State Value + Sum of Value Created_t for t = 1 to T + Cash + Short Term
          Investments - Total Debt - Minority Interest - Preferred Stock) / Shares Outstanding
        - Competitive Advantage Period = the T at which Value(T) equals the share price

    The period is interpolated within the year in which the value reaches the share price.

    - Mauboussin, M. J. and Johnson, P. (1997). "Competitive Advantage Period: The Neglected
      Value Driver." Financial Management, 26(2), 67-74.
    - Rappaport, A. and Mauboussin, M. J. (2001). "Expectations Investing." Harvard Business
      School Press, chapter 5.

    Args:
        share_price (float): The current share price.
        net_operating_profit_after_taxes (float): The NOPAT of the latest year.
        growth_rate (float): The yearly growth of the NOPAT during the period.
        return_on_new_invested_capital (float): The return on the new investments (RONIC).
        weighted_average_cost_of_capital (float): The discount rate.
        cash_and_cash_equivalents (float): The cash and cash equivalents.
        total_debt (float): The total debt.
        shares_outstanding (float): The number of shares outstanding.
        short_term_investments (float, optional): Added with the cash. Defaults to 0.0.
        minority_interest (float, optional): Deducted with the debt. Defaults to 0.0.
        preferred_stock (float, optional): Deducted with the debt. Defaults to 0.0.
        maximum_years (int, optional): The longest period searched. Defaults to 100.

    Returns:
        tuple[float, float]: The steady-state value per share and the competitive advantage
        period in years: 0 when the steady-state value alone reaches the share price, NaN when
        the growth creates no value (a RONIC at or below the WACC, or no growth) or the share
        price is not reached within the maximum years.
    """
    if not (
        shares_outstanding > 0
        and weighted_average_cost_of_capital > 0
        and return_on_new_invested_capital > 0
    ):
        return np.nan, np.nan

    net_cash = (
        cash_and_cash_equivalents
        + short_term_investments
        - total_debt
        - minority_interest
        - preferred_stock
    )
    wacc = weighted_average_cost_of_capital
    steady_state = (
        net_operating_profit_after_taxes / wacc + net_cash
    ) / shares_outstanding

    if steady_state >= share_price:
        return steady_state, 0.0

    years = np.arange(1, maximum_years + 1)
    investment = (
        net_operating_profit_after_taxes
        * (1 + growth_rate) ** (years - 1)
        * growth_rate
        / return_on_new_invested_capital
    )
    created = (
        investment
        * (return_on_new_invested_capital - wacc)
        / (wacc * (1 + wacc) ** years)
        / shares_outstanding
    )
    values = steady_state + np.cumsum(created)
    reached = np.flatnonzero(values >= share_price)

    if reached.size == 0 or created[reached[0]] <= 0:
        return steady_state, np.nan

    year = int(reached[0])
    before = steady_state if year == 0 else values[year - 1]

    return steady_state, float(year + (share_price - before) / created[year])


def get_earnings_power_value(
    revenue: pd.Series,
    operating_income: pd.Series,
    income_tax_expense: pd.Series,
    income_before_tax: pd.Series,
    weighted_average_cost_of_capital: float,
    cash_and_cash_equivalents: float,
    total_debt: float,
    shares_outstanding: float,
    short_term_investments: float = 0.0,
    minority_interest: float = 0.0,
    preferred_stock: float = 0.0,
) -> pd.Series:
    """
    The Earnings Power Value (Greenwald): the value of the company's current, sustainable
    earnings if they never grew, NOPAT / WACC.

    Earnings are normalized by applying the average operating margin over the given periods
    to the latest revenue, which smooths out a single good or bad year. Comparing it with
    the market value shows how much of the price rests on growth: a price far above the EPV
    requires growth that creates value. The NOPAT is capitalized as a yearly amount, so
    every period should cover a year (for quarterly statements, the sum of four quarters).

    For more information, see the following book:

    - Greenwald, B.C.N., Kahn, J., Sonkin, P.D. and van Biema, M. (2001). "Value
      Investing: From Graham to Buffett and Beyond." Wiley.

    Args:
        revenue (pd.Series): The revenue over the normalization periods, each a year.
        operating_income (pd.Series): The operating income over the same periods.
        income_tax_expense (pd.Series): The income tax expense over the same periods.
        income_before_tax (pd.Series): The income before tax over the same periods.
        weighted_average_cost_of_capital (float): The discount rate.
        cash_and_cash_equivalents (float): The latest cash and cash equivalents.
        total_debt (float): The latest total debt.
        shares_outstanding (float): The number of shares outstanding.
        short_term_investments (float, optional): The marketable securities that are not cash
            equivalents, added with the cash. Defaults to 0.0.
        minority_interest (float, optional): The minority interest, deducted with the debt.
            Defaults to 0.0.
        preferred_stock (float, optional): The preferred stock, deducted with the debt.
            Defaults to 0.0.

    Returns:
        pd.Series: The Average Operating Margin, Normalized Operating Income, Tax Rate,
        Normalized NOPAT, Earnings Power Value (of the firm), Equity Value and Earnings
        Power Value per Share.

    Notes:
    - Maintenance capital expenditure is assumed to equal depreciation, so operating income
      stands in for the cash the business can distribute without shrinking.
    """
    # A period without revenue has no margin and one without income before tax no tax
    # rate: left out of the averages rather than turning them infinite.
    margin = float((operating_income / revenue.where(revenue > 0)).mean())
    normalized_operating_income = margin * float(revenue.iloc[-1])
    tax_rate = float(
        np.clip(
            (
                income_tax_expense / income_before_tax.where(income_before_tax != 0)
            ).mean(),
            0,
            1,
        )
    )
    nopat = normalized_operating_income * (1 - tax_rate)
    earnings_power_value = (
        nopat / weighted_average_cost_of_capital
        if weighted_average_cost_of_capital > 0
        else np.nan
    )
    # The Equity Value as in get_intrinsic_value: the cash and marketable securities added,
    # the claims ahead of the common shareholders deducted.
    equity_value = (
        earnings_power_value
        + cash_and_cash_equivalents
        + short_term_investments
        - total_debt
        - minority_interest
        - preferred_stock
    )

    return pd.Series(
        {
            "Average Operating Margin": margin,
            "Normalized Operating Income": normalized_operating_income,
            "Tax Rate": tax_rate,
            "Normalized NOPAT": nopat,
            "Earnings Power Value": earnings_power_value,
            "Equity Value": equity_value,
            "Earnings Power Value per Share": (
                equity_value / shares_outstanding if shares_outstanding > 0 else np.nan
            ),
        }
    )


def get_monte_carlo_intrinsic_value(
    cash_flow: float,
    growth_rate: float,
    growth_rate_volatility: float,
    perpetual_growth_rate: float,
    perpetual_growth_rate_volatility: float,
    weighted_average_cost_of_capital: float,
    weighted_average_cost_of_capital_volatility: float,
    cash_and_cash_equivalents: float,
    total_debt: float,
    shares_outstanding: float,
    periods: int = 5,
    simulations: int = 10000,
    seed: int | None = 0,
    short_term_investments: float = 0.0,
    minority_interest: float = 0.0,
    preferred_stock: float = 0.0,
) -> np.ndarray:
    """
    The distribution of the Discounted Cash Flow value per share when the growth rate, the
    perpetual growth rate and the discount rate are uncertain.

    Each simulation draws the three rates from normal distributions around their expected
    values and calculates the value as in `get_intrinsic_value`. Draws in which the discount
    rate does not exceed the perpetual growth rate are redrawn, as the terminal value is
    undefined there.

    Args:
        cash_flow (float): The base cash flow, e.g. the latest Free Cash Flow.
        growth_rate (float): The expected yearly growth over the projection periods.
        growth_rate_volatility (float): The standard deviation of the growth rate.
        perpetual_growth_rate (float): The expected growth after the projection periods.
        perpetual_growth_rate_volatility (float): Its standard deviation.
        weighted_average_cost_of_capital (float): The expected discount rate.
        weighted_average_cost_of_capital_volatility (float): Its standard deviation.
        cash_and_cash_equivalents (float): The cash and cash equivalents.
        total_debt (float): The total debt.
        shares_outstanding (float): The number of shares outstanding.
        periods (int, optional): The number of projection periods. Defaults to 5.
        simulations (int, optional): The number of simulations. Defaults to 10,000.
        seed (int | None, optional): The seed of the random numbers, for reproducible
            results. Defaults to 0.
        short_term_investments (float, optional): The marketable securities that are not cash
            equivalents, added with the cash. Defaults to 0.0.
        minority_interest (float, optional): The minority interest, deducted with the debt.
            Defaults to 0.0.
        preferred_stock (float, optional): The preferred stock, deducted with the debt.
            Defaults to 0.0.

    Returns:
        np.ndarray: The simulated values per share.
    """
    rng = np.random.default_rng(seed)
    growth = rng.normal(growth_rate, growth_rate_volatility, simulations)
    perpetual = rng.normal(
        perpetual_growth_rate, perpetual_growth_rate_volatility, simulations
    )
    wacc = rng.normal(
        weighted_average_cost_of_capital,
        weighted_average_cost_of_capital_volatility,
        simulations,
    )

    # Redraw the discount rates that do not exceed the perpetual growth rate (with a small
    # margin, as a spread close to zero makes the terminal value explode).
    for _ in range(100):
        invalid = wacc <= perpetual + 0.005
        if not invalid.any():
            break
        wacc[invalid] = rng.normal(
            weighted_average_cost_of_capital,
            weighted_average_cost_of_capital_volatility,
            int(invalid.sum()),
        )
    else:
        # The rates of one company, which leave the simulations of the others as they are.
        raise ValueError(
            "The discount rate is too often below the perpetual growth rate; lower the "
            "volatilities or widen the gap between the two."
        )

    return _equity_value_per_share(
        cash_flow,
        growth,
        perpetual,
        wacc,
        cash_and_cash_equivalents
        + short_term_investments
        - total_debt
        - minority_interest
        - preferred_stock,
        shares_outstanding,
        periods,
    )


def get_owner_earnings(
    net_income: pd.Series | pd.DataFrame,
    depreciation_and_amortization: pd.Series | pd.DataFrame,
    maintenance_capital_expenditure: pd.Series | pd.DataFrame,
    change_in_working_capital: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Buffett's owner earnings: the cash a business could hand its owners while keeping its
    competitive position and unit volume, the earnings the owners of the business own.

    The formula is as follows:

        - Owner Earnings = Net Income + Depreciation and Amortization - Maintenance Capital
          Expenditure - Change in Working Capital

    Args:
        net_income (pd.Series | pd.DataFrame): The reported net income.
        depreciation_and_amortization (pd.Series | pd.DataFrame): The depreciation and
            amortization (Buffett also adds other non-cash charges).
        maintenance_capital_expenditure (pd.Series | pd.DataFrame): The capital expenditure
            needed to keep the business as it is, as a positive amount.
        change_in_working_capital (pd.Series | pd.DataFrame): The increase in working capital,
            positive when working capital grows.

    Returns:
        pd.Series | pd.DataFrame: The owner earnings.

    References:
    - Buffett, W. E. (1986). "Chairman's Letter." Berkshire Hathaway Inc. Annual Report 1986,
      appendix on purchase-price accounting adjustments and owner earnings.
    """
    return (
        net_income
        + depreciation_and_amortization
        - maintenance_capital_expenditure
        - change_in_working_capital
    )


def get_greenwald_maintenance_capital_expenditure(
    capital_expenditure: pd.Series | pd.DataFrame,
    property_plant_and_equipment_to_revenue: pd.Series | pd.DataFrame,
    change_in_revenue: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Greenwald's estimate of the maintenance capital expenditure.

    It is the capital expenditure minus the investment that the growth in revenue required
    at the company's ratio of fixed assets to revenue (the growth capital expenditure).

    A fall in revenue needs no growth capital expenditure, and the maintenance capital
    expenditure is at least 0.

    The formula is as follows:

        - Growth Capital Expenditure = PPE / Revenue * max(Change in Revenue, 0)
        - Maintenance Capital Expenditure = max(Capital Expenditure - Growth Capital Expenditure, 0)

    Args:
        capital_expenditure (pd.Series | pd.DataFrame): The capital expenditure, positive.
        property_plant_and_equipment_to_revenue (pd.Series | pd.DataFrame): The property, plant
            and equipment per unit of revenue.
        change_in_revenue (pd.Series | pd.DataFrame): The change in revenue over the period.

    Returns:
        pd.Series | pd.DataFrame: The maintenance capital expenditure.

    References:
    - Greenwald, B. C. N., Kahn, J., Sonkin, P. D. and van Biema, M. (2001). "Value Investing:
      From Graham to Buffett and Beyond." Wiley, chapter 6.
    """
    growth_capital_expenditure = property_plant_and_equipment_to_revenue * (
        change_in_revenue.clip(lower=0)
    )
    # Growth capital expenditure above the actual capital expenditure leaves no maintenance part, not a negative one.  # noqa: E501
    return (capital_expenditure - growth_capital_expenditure).clip(lower=0)


def get_present_value_of_tax_shields(
    total_debt: float,
    cost_of_debt: float,
    tax_rate: float,
    perpetual_growth_rate: float,
    periods: int = 5,
) -> float:
    """
    Calculate the present value of the interest tax shields of Myers (1974): the taxes a company
    saves because its interest is deductible, discounted at the cost of debt.

    The debt is kept at its current level over the projection periods and grows at the
    perpetual growth rate after them, with the firm. The tax shields are as risky as the
    debt that creates them, so Myers discounts them at the cost of debt.

    N is the number of projection periods (`periods`) and g the perpetual growth rate.

    The formula is as follows:

        - Tax Shield = Tax Rate * Cost of Debt * Total Debt
        - Present Value of Tax Shields = sum(t=1..N, Tax Shield / (1 + Cost of Debt)^t) +
          Tax Shield * (1 + g) / ((Cost of Debt - g) * (1 + Cost of Debt)^N)

    With g = 0 it is the Tax Rate × Total Debt of permanent debt (Modigliani and Miller, 1963).
    The rates are yearly rates, annually compounded.

    See: Myers, S. C. (1974). Interactions of Corporate Financing and Investment Decisions:
    Implications for Capital Budgeting. The Journal of Finance, 29(1), 1-25.

    Args:
        total_debt (float): The debt today.
        cost_of_debt (float): The cost of debt, a yearly rate.
        tax_rate (float): The tax rate at which the interest is deducted.
        perpetual_growth_rate (float): The growth of the debt after the projection periods (g).
        periods (int, optional): The number of projection periods. Defaults to 5.

    Returns:
        float: The present value of the tax shields, NaN where the cost of debt does not
            exceed the growth rate while there is debt.
    """
    tax_shield = tax_rate * cost_of_debt * total_debt
    if tax_shield == 0:
        return 0.0
    if not cost_of_debt > perpetual_growth_rate:
        return np.nan

    projection = fsum(
        tax_shield / (1 + cost_of_debt) ** period for period in range(1, periods + 1)
    )
    terminal = (
        tax_shield
        * (1 + perpetual_growth_rate)
        / ((cost_of_debt - perpetual_growth_rate) * (1 + cost_of_debt) ** periods)
    )
    return projection + terminal


def get_adjusted_present_value(
    cash_flow: float,
    growth_rate: float,
    perpetual_growth_rate: float,
    unlevered_cost_of_capital: float,
    cost_of_debt: float,
    tax_rate: float,
    cash_and_cash_equivalents: float,
    total_debt: float,
    shares_outstanding: float,
    periods: int = 5,
    short_term_investments: float = 0.0,
    minority_interest: float = 0.0,
    preferred_stock: float = 0.0,
) -> pd.DataFrame:
    """
    Calculate the Adjusted Present Value (APV) of Myers (1974): the value of the company as if
    it had no debt, plus the value its debt adds through the interest tax shields.

    Where a DCF at the WACC folds the tax benefit of debt into the discount rate, which assumes
    a constant debt ratio, the APV values the operations and the financing apart, so it suits
    companies whose leverage changes, such as leveraged buyouts.

    The Unlevered Firm Value is the DCF of the Free Cash Flow to Firm at the Unlevered Cost of
    Capital (as `get_intrinsic_value` calculates it), with N the number of projection periods
    (`periods`) and g the perpetual growth rate; the Present Value of Tax Shields is that of
    `get_present_value_of_tax_shields`.

    The formula is as follows:

        - Cash Flow Projection_t = Cash Flow * (1 + Growth Rate)^t
        - Unlevered Firm Value = sum(t=1..N, Cash Flow Projection_t / (1 + Unlevered Cost of Capital)^t) +
          Cash Flow Projection_N * (1 + g) / ((Unlevered Cost of Capital - g) * (1 + Unlevered Cost of Capital)^N)
        - Tax Shield = Tax Rate * Cost of Debt * Total Debt
        - Present Value of Tax Shields = sum(t=1..N, Tax Shield / (1 + Cost of Debt)^t) +
          Tax Shield * (1 + g) / ((Cost of Debt - g) * (1 + Cost of Debt)^N)
        - Adjusted Present Value = Unlevered Firm Value + Present Value of Tax Shields
        - Equity Value = Adjusted Present Value + Cash and Cash Equivalents + Short Term
          Investments - Total Debt - Minority Interest - Preferred Stock
        - Intrinsic Value = Equity Value / Shares Outstanding

    The rates are yearly rates, annually compounded.

    See: Myers, S. C. (1974). Interactions of Corporate Financing and Investment Decisions:
    Implications for Capital Budgeting. The Journal of Finance, 29(1), 1-25. Luehrman, T. A.
    (1997). Using APV: A Better Tool for Valuing Operations. Harvard Business Review, 75(3),
    145-154.

    Args:
        cash_flow (float): The base Free Cash Flow to Firm of the latest year.
        growth_rate (float): The yearly growth of the cash flow over the projection periods.
        perpetual_growth_rate (float): The growth after the projection periods, of the cash flow
            and of the debt.
        unlevered_cost_of_capital (float): The return required on the assets of the company
            without debt, which discounts the cash flows.
        cost_of_debt (float): The cost of debt, which discounts the tax shields.
        tax_rate (float): The tax rate at which the interest is deducted.
        cash_and_cash_equivalents (float): The cash.
        total_debt (float): The debt.
        shares_outstanding (float): The number of shares.
        periods (int, optional): The number of projection periods. Defaults to 5.
        short_term_investments (float, optional): The short term investments. Defaults to 0.0.
        minority_interest (float, optional): The minority interest. Defaults to 0.0.
        preferred_stock (float, optional): The preferred stock. Defaults to 0.0.

    Returns:
        pd.DataFrame: The Unlevered Firm Value, Present Value of Tax Shields, Adjusted Present
            Value, Equity Value and Intrinsic Value in one column.

    Notes:
    - The expected cost of financial distress, which Damodaran (Investment Valuation, chapter
    15) subtracts as the probability of default times the cost of bankruptcy, is left out: it
    rests on assumptions the statements do not give.
    """
    unlevered = get_intrinsic_value(
        cash_flow=cash_flow,
        growth_rate=growth_rate,
        perpetual_growth_rate=perpetual_growth_rate,
        weighted_average_cost_of_capital=unlevered_cost_of_capital,
        cash_and_cash_equivalents=0.0,
        total_debt=0.0,
        shares_outstanding=1.0,
        periods=periods,
    ).iloc[:, 0]
    unlevered_value = unlevered.loc["Enterprise Value"]
    tax_shields = get_present_value_of_tax_shields(
        total_debt=total_debt,
        cost_of_debt=cost_of_debt,
        tax_rate=tax_rate,
        perpetual_growth_rate=perpetual_growth_rate,
        periods=periods,
    )
    adjusted_present_value = unlevered_value + tax_shields
    equity_value = (
        adjusted_present_value
        + cash_and_cash_equivalents
        + short_term_investments
        - total_debt
        - minority_interest
        - preferred_stock
    )

    components = {
        "Unlevered Firm Value": unlevered_value,
        "Present Value of Tax Shields": tax_shields,
        "Adjusted Present Value": adjusted_present_value,
        "Equity Value": equity_value,
        "Intrinsic Value": (
            equity_value / shares_outstanding if shares_outstanding > 0 else np.nan
        ),
    }

    return pd.DataFrame.from_dict(
        components, orient="index", columns=[f"Periods = {periods}"]
    )


def get_frankel_lee_value(
    book_value_per_share: float | pd.Series | pd.DataFrame,
    earnings_per_share_one: float | pd.Series | pd.DataFrame,
    earnings_per_share_two: float | pd.Series | pd.DataFrame,
    earnings_per_share_three: float | pd.Series | pd.DataFrame,
    payout_ratio: float | pd.Series | pd.DataFrame,
    cost_of_equity: float | pd.Series | pd.DataFrame,
) -> float | pd.Series | pd.DataFrame:
    """
    Calculate the intrinsic value per share of Frankel and Lee (1998): the book value plus three
    years of residual income forecast from the analysts' earnings estimates, the third held as a
    perpetuity.

    Frankel and Lee show that this value over the share price (V/P) predicts returns better than
    the book-to-price ratio, as it adds the profitability analysts expect to the book value.

    The formula is as follows:

        - V = B_0 + (FROE_1 - r) * B_0 / (1 + r) + (FROE_2 - r) * B_1 / (1 + r)^2 + (FROE_3 - r) * B_2 /
          ((1 + r)^2 * r)
        - FROE_t = EPS_t / B(t-1)
        - B_t = B(t-1) + EPS_t * (1 - Payout Ratio)

    Where B₀ is the book value per share today, EPSₜ the expected earnings per share of year t
    and r the cost of equity, a yearly rate, annually compounded.

    See: Frankel, R. and Lee, C. M. C. (1998). Accounting Valuation, Market Expectation, and
    Cross-Sectional Stock Returns. Journal of Accounting and Economics, 25(3), 283-319.
    Ohlson, J. A. (1995). Earnings, Book Values, and Dividends in Equity Valuation. Contemporary
    Accounting Research, 11(2), 661-687.

    Args:
        book_value_per_share (float | pd.Series | pd.DataFrame): The book value of equity per
            share today (B₀).
        earnings_per_share_one (float | pd.Series | pd.DataFrame): The expected earnings per
            share of the next year (EPS₁).
        earnings_per_share_two (float | pd.Series | pd.DataFrame): Those of the second year.
        earnings_per_share_three (float | pd.Series | pd.DataFrame): Those of the third year.
        payout_ratio (float | pd.Series | pd.DataFrame): The share of the earnings paid out in
            every forecast year, within 0 and 1.
        cost_of_equity (float | pd.Series | pd.DataFrame): The cost of equity (r).

    Returns:
        float | pd.Series | pd.DataFrame: The intrinsic value per share, NaN where the book
            value is not positive or the cost of equity is not positive.
    """
    book_value_one = book_value_per_share + earnings_per_share_one * (1 - payout_ratio)
    book_value_two = book_value_one + earnings_per_share_two * (1 - payout_ratio)

    rate = cost_of_equity
    value = (
        book_value_per_share
        + (earnings_per_share_one - rate * book_value_per_share) / (1 + rate)
        + (earnings_per_share_two - rate * book_value_one) / (1 + rate) ** 2
        + (earnings_per_share_three - rate * book_value_two) / ((1 + rate) ** 2 * rate)
    )
    valid = (book_value_per_share > 0) & (rate > 0)

    if isinstance(value, pd.Series | pd.DataFrame):
        return value.where(valid)

    return float(value) if valid else np.nan


def get_equity_duration(
    return_on_equity: float | pd.Series | pd.DataFrame,
    sales_growth: float | pd.Series | pd.DataFrame,
    book_value_of_equity: float | pd.Series | pd.DataFrame,
    market_value_of_equity: float | pd.Series | pd.DataFrame,
    forecast_years: int = 10,
    cost_of_equity: float = 0.12,
    long_run_return_on_equity: float = 0.12,
    long_run_sales_growth: float = 0.06,
    return_on_equity_persistence: float = 0.57,
    sales_growth_persistence: float = 0.24,
) -> float | pd.Series | pd.DataFrame:
    """
    Calculate the equity duration of Dechow, Sloan and Soliman (2004): the weighted average time,
    in years, at which the shareholders receive the cash flows that make up the market value of
    equity.

    Like a bond's Macaulay duration, it measures how sensitive the value of the shares is to the
    discount rate: growth companies, whose value lies in cash flows far ahead, have a long
    duration, and value companies a short one. The cash flows to equity of the forecast years
    follow from a return on equity and a sales growth that revert to their long-run levels,
    with the book value growing at the sales growth. The part of the market value these cash
    flows do not explain is received as a perpetuity from the end of the forecast.

    The formula is as follows:

        - ROE_t = Long Run ROE + rho_ROE^t * (ROE_0 - Long Run ROE)
        - Growth_t = Long Run Growth + rho_Growth^t * (Growth_0 - Long Run Growth)
        - B_t = B(t-1) * (1 + Growth_t)
        - E_t = ROE_t * B(t-1)
        - CF_t = E_t - (B_t - B(t-1))
        - Duration = sum(t=1..T, t * CF_t / (1 + r)^t) / P + (T + (1 + r) / r) *
          (P - sum(t=1..T, CF_t / (1 + r)^t)) / P

    Where the sums run over the forecast years $$t = 1$$ to T, P is the market value of equity and r
    the cost of equity, a yearly rate, annually compounded. The defaults are those of Dechow,
    Sloan and Soliman: ten forecast years, a cost of equity of 12%, a return on equity reverting
    to 12% with an autoregressive coefficient of 0.57 and a sales growth reverting to 6% with
    one of 0.24.

    See: Dechow, P. M., Sloan, R. G. and Soliman, M. T. (2004). Implied Equity Duration: A New
    Measure of Equity Risk. Review of Accounting Studies, 9(2-3), 197-228. Weber, M. (2018).
    Cash Flow Duration and the Term Structure of Equity Returns. Journal of Financial Economics,
    128(3), 486-503.

    Args:
        return_on_equity (float | pd.Series | pd.DataFrame): The return on equity of the latest
            year (ROE₀), on the book value at its start.
        sales_growth (float | pd.Series | pd.DataFrame): The sales growth of the latest year
            (Growth₀).
        book_value_of_equity (float | pd.Series | pd.DataFrame): The book value of equity today
            (B₀).
        market_value_of_equity (float | pd.Series | pd.DataFrame): The market value of equity
            today (P).
        forecast_years (int, optional): The number of forecast years (T). Defaults to 10.
        cost_of_equity (float, optional): The cost of equity (r). Defaults to 0.12.
        long_run_return_on_equity (float, optional): The return on equity the forecast reverts
            to. Defaults to 0.12.
        long_run_sales_growth (float, optional): The sales growth the forecast reverts to.
            Defaults to 0.06.
        return_on_equity_persistence (float, optional): The yearly autoregressive coefficient of
            the return on equity (rho_ROE). Defaults to 0.57.
        sales_growth_persistence (float, optional): The yearly autoregressive coefficient of the
            sales growth (rho_Growth). Defaults to 0.24.

    Returns:
        float | pd.Series | pd.DataFrame: The equity duration in years, NaN where the book or
            market value of equity is not positive.
    """
    book_value = book_value_of_equity
    present_value = 0.0
    weighted_present_value = 0.0
    for year in range(1, forecast_years + 1):
        growth = long_run_sales_growth + sales_growth_persistence**year * (
            sales_growth - long_run_sales_growth
        )
        return_on_book = (
            long_run_return_on_equity
            + return_on_equity_persistence**year
            * (return_on_equity - long_run_return_on_equity)
        )
        next_book_value = book_value * (1 + growth)
        cash_flow = return_on_book * book_value - (next_book_value - book_value)
        discounted = cash_flow / (1 + cost_of_equity) ** year
        present_value = present_value + discounted
        weighted_present_value = weighted_present_value + year * discounted
        book_value = next_book_value

    duration = (
        weighted_present_value / market_value_of_equity
        + (forecast_years + (1 + cost_of_equity) / cost_of_equity)
        * (market_value_of_equity - present_value)
        / market_value_of_equity
    )
    valid = (book_value_of_equity > 0) & (market_value_of_equity > 0)

    if isinstance(duration, pd.Series | pd.DataFrame):
        return duration.where(valid)

    return float(duration) if valid else np.nan


def get_value_driver_terminal_value(
    net_operating_profit_after_taxes: float,
    perpetual_growth_rate: float,
    weighted_average_cost_of_capital: float,
    return_on_new_invested_capital: float,
) -> float:
    """
    The continuing value of the value driver formula of McKinsey (Koller, Goedhart and Wessels):
    growth costs the reinvestment it needs, $$g / RONIC$$ of the profit, so growth only adds value
    when the new capital earns more than its cost.

    $$NOPAT_{T+1}$$ is the NOPAT of the first year after the projection and g the perpetual growth
    rate.

    The formula is as follows:

        - Terminal Value = NOPAT_{T+1} * (1 - g / RONIC) / (WACC - g)

    With RONIC equal to the WACC the growth adds nothing and the value is $$NOPAT_{T+1} / WACC$$.

    - Koller, T., Goedhart, M. and Wessels, D. (2020). "Valuation: Measuring and Managing the
      Value of Companies." Wiley, 7th edition, chapter 14.

    Args:
        net_operating_profit_after_taxes (float): The NOPAT of the first year after the
            projection.
        perpetual_growth_rate (float): The growth of the NOPAT from then on.
        weighted_average_cost_of_capital (float): The discount rate.
        return_on_new_invested_capital (float): The return on the capital invested from then
            on.

    Returns:
        float: The terminal value at the end of the projection; NaN with a RONIC of zero or
        below, or a WACC at or below the growth.
    """
    if (
        return_on_new_invested_capital <= 0
        or weighted_average_cost_of_capital <= perpetual_growth_rate
    ):
        return np.nan

    return (
        net_operating_profit_after_taxes
        * (1 - perpetual_growth_rate / return_on_new_invested_capital)
        / (weighted_average_cost_of_capital - perpetual_growth_rate)
    )


def get_walter_value(
    dividends_per_share: float | pd.Series | pd.DataFrame,
    earnings_per_share: float | pd.Series | pd.DataFrame,
    return_on_equity: float | pd.Series | pd.DataFrame,
    rate_of_return: float | pd.Series | pd.DataFrame,
) -> float | pd.Series | pd.DataFrame:
    """
    The value of a share in Walter's (1956) dividend model: the dividend paid as a perpetuity,
    plus the earnings retained, which earn the company's return on equity forever.

    The formula is as follows:

        - Value = (D + (r / k) * (E - D)) / k

    With D the dividend per share, E the earnings per share, r the return on equity and k the
    rate of return. Retaining earnings adds value when r exceeds k and destroys it when r is
    below k; with $$r = k$$ the value is $$E / k$$ whatever the payout.

    - Walter, J. E. (1956). "Dividend Policies and Common Stock Prices." The Journal of Finance,
      11(1), 29-41.

    Args:
        dividends_per_share (float | pd.Series | pd.DataFrame): The dividend per share of a year.
        earnings_per_share (float | pd.Series | pd.DataFrame): The earnings per share of the year.
        return_on_equity (float | pd.Series | pd.DataFrame): The return the company earns on its
            retained earnings.
        rate_of_return (float | pd.Series | pd.DataFrame): The rate of return the shareholders
            require.

    Returns:
        float | pd.Series | pd.DataFrame: The value per share, NaN where the rate of return is not positive.
    """
    rate = (
        rate_of_return.where(rate_of_return > 0)
        if isinstance(rate_of_return, pd.Series | pd.DataFrame)
        else (rate_of_return if rate_of_return > 0 else np.nan)
    )

    return (
        dividends_per_share
        + return_on_equity / rate * (earnings_per_share - dividends_per_share)
    ) / rate
