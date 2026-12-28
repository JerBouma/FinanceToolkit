"""Quality and Earnings Manipulation Score Model"""

__docformat__ = "google"

import operator
from functools import reduce

import numpy as np
import pandas as pd
from scipy import stats

from financetoolkit.helpers import calendar_periods
from financetoolkit.models import helpers
from financetoolkit.utilities.error_model import InvalidArgumentError, check_option
from financetoolkit.utilities.statistics_model import shift_periods

# The coefficients of Model 1 of Dechow, Ge, Larson and Sloan (2011), and the share of firms
# with a misstatement in their sample, which scales the probability into the F-Score.
DECHOW_INTERCEPT = -7.893
DECHOW_COEFFICIENTS = {
    "RSST Accruals": 0.790,
    "Change in Receivables": 2.518,
    "Change in Inventory": 1.191,
    "Soft Assets": 1.979,
    "Change in Cash Sales": 0.171,
    "Change in Return on Assets": -0.932,
    "Actual Issuance": 1.029,
}
DECHOW_UNCONDITIONAL_PROBABILITY = 0.0037

# Montier counts total asset growth above ten percent as a warning sign.
MONTIER_ASSET_GROWTH = 0.10

# Mohanram measures the variability of the return on assets and of sales growth over the past
# five years and requires at least three of them.
MOHANRAM_VARIANCE_PERIODS = 5
MOHANRAM_MINIMUM_VARIANCE_PERIODS = 3

# The modified Jones model regresses the total accruals on these three terms, without an
# intercept as in Jones (1991) unless one is asked for (Kothari, Leone and Wasley, 2005), and
# Dechow, Sloan and Sweeney (1995) estimated it on at least ten years of each company's history.
JONES_REGRESSORS = [
    "Inverse of Beginning Assets",
    "Change in Revenue",
    "Property, Plant and Equipment",
]
JONES_MINIMUM_OBSERVATIONS = 10

# Z-scores of ranks need a spread of ranks, which three tickers are the fewest to give in a useful way.
QUALITY_MINIMUM_TICKERS = 3

# Every comparison below is made `lag` periods back. The models were estimated on yearly
# statements, so with quarterly flows summed over the trailing twelve months the lag is 4: a
# change is then year over year, between sums that do not overlap, instead of quarter over
# quarter, where three of the four quarters cancel out and the change is a quarter of its size.


def _previous(frame: pd.DataFrame, lag: int = 1) -> pd.DataFrame:
    """The value `lag` calendar periods back (frames are tickers by periods)."""
    return shift_periods(frame, lag)


def _change(frame: pd.DataFrame, lag: int = 1) -> pd.DataFrame:
    """The change from the value `lag` periods back."""
    return frame - _previous(frame, lag)


def _average(frame: pd.DataFrame, lag: int = 1) -> pd.DataFrame:
    """The average of the current value and the value `lag` periods back."""
    return (frame + _previous(frame, lag)) / 2


def _increased(frame: pd.DataFrame, lag: int = 1) -> pd.DataFrame:
    """1 where the value rose from `lag` periods back, 0 where not, NaN where unknown."""
    previous = _previous(frame, lag)
    return (frame > previous).astype(float).where(frame.notna() & previous.notna())


def _decreased(frame: pd.DataFrame, lag: int = 1) -> pd.DataFrame:
    """1 where the value fell from `lag` periods back, 0 where not, NaN where unknown."""
    previous = _previous(frame, lag)
    return (frame < previous).astype(float).where(frame.notna() & previous.notna())


def _variance(
    frame: pd.DataFrame, periods: int, lag: int, min_periods: int
) -> pd.DataFrame:
    """
    The variance of the latest `periods` values `lag` periods apart, NaN when fewer than
    `min_periods` of them are available. With a lag of 1 this is a rolling variance; with
    quarterly trailing-twelve-month values and a lag of 4 it takes one value per year.
    """
    observations = pd.concat(
        [_previous(frame, period * lag) for period in range(periods)],
        keys=range(periods),
    )
    grouped = observations.groupby(level=1, sort=False)
    return grouped.var().where(grouped.count() >= min_periods).reindex(frame.index)


def get_magic_formula(
    operating_income: pd.DataFrame,
    enterprise_value: pd.DataFrame,
    net_working_capital: pd.DataFrame,
    net_fixed_assets: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """
    Greenblatt's Magic Formula.

    Companies are ranked on their earnings yield (EBIT divided by enterprise value: how
    cheap they are) and their return on capital (EBIT divided by net working capital plus
    net fixed assets: how good they are), and the two ranks are added. The best combined
    rank buys good businesses at low prices.

    Args:
        operating_income (pd.DataFrame): EBIT per ticker (rows) and period (columns).
        enterprise_value (pd.DataFrame): The enterprise value.
        net_working_capital (pd.DataFrame): The net working capital (current assets
            without cash minus current liabilities without short-term debt).
        net_fixed_assets (pd.DataFrame): The net property, plant and equipment.

    Returns:
        dict[str, pd.DataFrame]: The Earnings Yield, Return on Capital, their ranks and the
        Magic Formula Rank (1 is best) per ticker and period.
    """
    earnings_yield = operating_income / enterprise_value
    invested = (net_working_capital + net_fixed_assets).where(
        lambda capital: capital > 0
    )
    return_on_capital = operating_income / invested

    earnings_yield_rank = earnings_yield.rank(axis=0, ascending=False)
    return_on_capital_rank = return_on_capital.rank(axis=0, ascending=False)
    combined = earnings_yield_rank + return_on_capital_rank

    return {
        "Earnings Yield": earnings_yield,
        "Return on Capital": return_on_capital,
        "Earnings Yield Rank": earnings_yield_rank,
        "Return on Capital Rank": return_on_capital_rank,
        "Magic Formula Rank": combined.rank(axis=0, method="min"),
    }


def get_mohanram_g_score(
    net_income: pd.DataFrame,
    operating_cash_flow: pd.DataFrame,
    total_assets: pd.DataFrame,
    revenue: pd.DataFrame,
    research_and_development: pd.DataFrame,
    capital_expenditure: pd.DataFrame,
    selling_and_marketing: pd.DataFrame,
    variance_periods: int = MOHANRAM_VARIANCE_PERIODS,
    lag: int = 1,
) -> dict[str, pd.DataFrame]:
    """
    Mohanram's G-Score for growth (low book-to-market) companies: eight signals, each 1
    when the company beats the median of its peers (the tickers given) and 0 otherwise.

    - G1: return on assets above the median.
    - G2: cash flow from operations to assets above the median.
    - G3: cash flow from operations above net income (earnings quality).
    - G4: variance of the return on assets below the median (stable earnings).
    - G5: variance of revenue growth below the median (stable growth).
    - G6: research and development to assets above the median.
    - G7: capital expenditure to assets above the median.
    - G8: advertising (selling and marketing) to assets above the median.

    As in the paper, net income, cash flow from operations, research and development,
    capital expenditure and advertising are scaled by the total assets at the beginning of
    the period, the variances use the past five yearly values of which at least three must
    be available, and a signal that cannot be calculated for a company (a missing item, or
    too short a history for the variances) scores 0 rather than leaving the G-Score empty.

    Args:
        net_income (pd.DataFrame): Net income per ticker (rows) and period (columns).
        operating_cash_flow (pd.DataFrame): Cash flow from operations.
        total_assets (pd.DataFrame): Total assets.
        revenue (pd.DataFrame): Revenue.
        research_and_development (pd.DataFrame): Research and development expenses.
        capital_expenditure (pd.DataFrame): Capital expenditure (the sign is ignored).
        selling_and_marketing (pd.DataFrame): Selling and marketing expenses.
        variance_periods (int, optional): The number of values, `lag` periods apart, the
            variances of G4 and G5 are calculated over. At least three of them must be
            available (all of them when fewer than three are asked for). Defaults to 5.
        lag (int, optional): The number of periods back that a comparison is made, one
            year: 1 for yearly statements and 4 for quarterly flows summed over the trailing
            twelve months. The beginning assets, the revenue growth and the values in the
            variances are this many periods apart. Defaults to 1.

    Returns:
        dict[str, pd.DataFrame]: The eight signals and the G-Score (0 to 8).

    Raises:
        ValueError: When variance_periods is below 2, as a variance needs two values.
    """
    if variance_periods <= 1:
        raise InvalidArgumentError("The variances need at least two periods.")

    beginning_assets = _previous(total_assets, lag)
    return_on_assets = net_income / beginning_assets
    revenue_growth = revenue / _previous(revenue, lag) - 1
    minimum_periods = min(MOHANRAM_MINIMUM_VARIANCE_PERIODS, variance_periods)

    # A missing value compares as False, which gives the 0 the paper assigns to a signal that
    # cannot be calculated; the median is that of the tickers with a value.
    def above_median(frame: pd.DataFrame) -> pd.DataFrame:
        return (frame > frame.median(axis=0)).astype(float)

    def below_median(frame: pd.DataFrame) -> pd.DataFrame:
        return (frame < frame.median(axis=0)).astype(float)

    signals = {
        "G1 Return on Assets": above_median(return_on_assets),
        "G2 Cash Flow Return on Assets": above_median(
            operating_cash_flow / beginning_assets
        ),
        "G3 Cash Flow above Net Income": (operating_cash_flow - net_income > 0).astype(
            float
        ),
        "G4 Earnings Variability": below_median(
            _variance(return_on_assets, variance_periods, lag, minimum_periods)
        ),
        "G5 Growth Variability": below_median(
            _variance(revenue_growth, variance_periods, lag, minimum_periods)
        ),
        "G6 Research and Development Intensity": above_median(
            research_and_development / beginning_assets
        ),
        "G7 Capital Expenditure Intensity": above_median(
            capital_expenditure.abs() / beginning_assets
        ),
        "G8 Advertising Intensity": above_median(
            selling_and_marketing / beginning_assets
        ),
    }
    # Only a period without a balance sheet has no score at all.
    reported = total_assets.notna()
    signals = {name: signal.where(reported) for name, signal in signals.items()}
    signals["G-Score"] = sum(signals.values())

    return signals


def get_dechow_f_score(
    total_assets: pd.DataFrame,
    current_assets: pd.DataFrame,
    current_liabilities: pd.DataFrame,
    total_liabilities: pd.DataFrame,
    cash_and_short_term_investments: pd.DataFrame,
    short_term_investments: pd.DataFrame,
    long_term_investments: pd.DataFrame,
    short_term_debt: pd.DataFrame,
    long_term_debt: pd.DataFrame,
    preferred_stock: pd.DataFrame,
    accounts_receivable: pd.DataFrame,
    inventory: pd.DataFrame,
    property_plant_and_equipment: pd.DataFrame,
    revenue: pd.DataFrame,
    net_income: pd.DataFrame,
    debt_issued: pd.DataFrame,
    stock_issued: pd.DataFrame,
    lag: int = 1,
) -> dict[str, pd.DataFrame]:
    """
    The Dechow F-Score (Model 1 of Dechow, Ge, Larson and Sloan, 2011), the probability of
    an accounting misstatement relative to the average firm.

    It combines accrual quality (RSST accruals, changes in receivables and inventory, the
    share of soft assets), performance (the change in cash sales and in return on assets)
    and the market incentive to look good (issuing debt or equity). Delta is the change over
    the year (for the cash sales, the relative change) and F Score the F-Score.

    The formula is as follows:

        - Predicted Value = -7.893 + 0.790 * RSST Accruals + 2.518 * Delta Receivables +
          1.191 * Delta Inventory + 1.979 * Soft Assets + 0.171 * Delta Cash Sales -
          0.932 * Delta ROA + 1.029 * Issuance
        - Probability = exp(Predicted Value) / (1 + exp(Predicted Value))
        - F Score = Probability / 0.0037

    The accruals and changes are scaled by average total assets, soft assets are total
    assets minus net property, plant and equipment and cash and short-term investments
    (Compustat AT - PPENT - CHE) as a share of total assets, and Issuance is 1 when the
    company issued long-term debt or stock during the period (DLTIS > 0 or SSTK > 0).

    An F-Score above 1 means a higher than average risk of misstatement; above 2.45 the
    risk is high.

    Args:
        total_assets (pd.DataFrame): Total assets per ticker (rows) and period (columns).
        current_assets (pd.DataFrame): Total current assets.
        current_liabilities (pd.DataFrame): Total current liabilities.
        total_liabilities (pd.DataFrame): Total liabilities.
        cash_and_short_term_investments (pd.DataFrame): Cash and short-term investments.
        short_term_investments (pd.DataFrame): Short-term investments.
        long_term_investments (pd.DataFrame): Long-term investments.
        short_term_debt (pd.DataFrame): Short-term debt.
        long_term_debt (pd.DataFrame): Long-term debt.
        preferred_stock (pd.DataFrame): Preferred stock.
        accounts_receivable (pd.DataFrame): Accounts receivable.
        inventory (pd.DataFrame): Inventory.
        property_plant_and_equipment (pd.DataFrame): Net property, plant and equipment.
        revenue (pd.DataFrame): Revenue.
        net_income (pd.DataFrame): Net income.
        debt_issued (pd.DataFrame): Long-term debt issued, gross of repayments. When only
            the net issuance (issuance minus repayments) is available, a company that
            issued debt but repaid more counts as not issuing.
        stock_issued (pd.DataFrame): Stock issued, gross of repurchases.
        lag (int, optional): The number of periods back that a change and the average
            total assets are measured, one year: 1 for yearly statements and 4 for
            quarterly flows summed over the trailing twelve months. Defaults to 1.

    Returns:
        dict[str, pd.DataFrame]: The seven inputs, the Predicted Value, the Probability and
        the F-Score.
    """
    average_assets = _average(total_assets, lag)
    fill = lambda frame: frame.fillna(0)  # noqa: E731

    working_capital = (current_assets - cash_and_short_term_investments) - (
        current_liabilities - fill(short_term_debt)
    )
    non_current_operating = (
        total_assets - current_assets - fill(long_term_investments)
    ) - (total_liabilities - current_liabilities - fill(long_term_debt))
    financial = (fill(short_term_investments) + fill(long_term_investments)) - (
        fill(long_term_debt) + fill(short_term_debt) + fill(preferred_stock)
    )

    cash_sales = revenue - _change(accounts_receivable, lag)
    return_on_assets = net_income / average_assets

    inputs = {
        "RSST Accruals": (
            _change(working_capital, lag)
            + _change(non_current_operating, lag)
            + _change(financial, lag)
        )
        / average_assets,
        "Change in Receivables": _change(accounts_receivable, lag) / average_assets,
        "Change in Inventory": _change(fill(inventory), lag) / average_assets,
        # The paper's "cash and cash equivalent" is Compustat item 1, which is cash and
        # short-term investments (CHE), as in its working capital definition.
        "Soft Assets": (
            total_assets
            - property_plant_and_equipment
            - cash_and_short_term_investments
        )
        / total_assets,
        "Change in Cash Sales": cash_sales / _previous(cash_sales, lag) - 1,
        "Change in Return on Assets": _change(return_on_assets, lag),
        "Actual Issuance": ((fill(debt_issued) > 0) | (fill(stock_issued) > 0))
        .astype(float)
        .where(total_assets.notna()),
    }

    predicted = DECHOW_INTERCEPT + sum(
        coefficient * inputs[name] for name, coefficient in DECHOW_COEFFICIENTS.items()
    )
    probability = 1 / (1 + np.exp(-predicted))

    return {
        **inputs,
        "Predicted Value": predicted,
        "Probability of Misstatement": probability,
        "F-Score": probability / DECHOW_UNCONDITIONAL_PROBABILITY,
    }


def get_montier_c_score(
    net_income: pd.DataFrame,
    operating_cash_flow: pd.DataFrame,
    accounts_receivable: pd.DataFrame,
    revenue: pd.DataFrame,
    inventory: pd.DataFrame,
    cost_of_goods_sold: pd.DataFrame,
    other_current_assets: pd.DataFrame,
    depreciation_and_amortization: pd.DataFrame,
    property_plant_and_equipment: pd.DataFrame,
    total_assets: pd.DataFrame,
    lag: int = 1,
) -> dict[str, pd.DataFrame]:
    """
    Montier's C-Score ("cooking the books"): six warning signs of earnings manipulation,
    each 1 when present, summed into a score from 0 to 6.

    - A growing gap between net income and cash flow from operations.
    - Rising days sales outstanding (receivables growing faster than sales).
    - Rising days sales of inventory (inventory growing faster than cost of sales).
    - Rising other current assets relative to revenue.
    - Falling depreciation relative to gross property, plant and equipment.
    - Total asset growth above 10% (acquisitive growth).

    Args:
        net_income (pd.DataFrame): Net income per ticker (rows) and period (columns).
        operating_cash_flow (pd.DataFrame): Cash flow from operations.
        accounts_receivable (pd.DataFrame): Accounts receivable.
        revenue (pd.DataFrame): Revenue.
        inventory (pd.DataFrame): Inventory.
        cost_of_goods_sold (pd.DataFrame): Cost of goods sold.
        other_current_assets (pd.DataFrame): Other current assets.
        depreciation_and_amortization (pd.DataFrame): Depreciation and amortization.
        property_plant_and_equipment (pd.DataFrame): Gross property, plant and equipment,
            Montier's measure. Net property, plant and equipment can stand in when the gross
            amount is not reported, although the ratio to the net amount also rises as the
            assets age, which can hide a decline in the depreciation rate.
        total_assets (pd.DataFrame): Total assets.
        lag (int, optional): The number of periods back that every sign compares with,
            one year: 1 for yearly statements and 4 for quarterly flows summed over the
            trailing twelve months. Defaults to 1.

    Returns:
        dict[str, pd.DataFrame]: The six signals and the C-Score.
    """
    previous_assets = _previous(total_assets, lag)
    signals = {
        "Net Income to Cash Flow Gap": _increased(
            net_income - operating_cash_flow, lag
        ),
        "Days Sales Outstanding": _increased(accounts_receivable / revenue, lag),
        "Days Sales of Inventory": _increased(
            inventory.where(inventory > 0) / cost_of_goods_sold, lag
        ),
        "Other Current Assets to Revenue": _increased(
            other_current_assets / revenue, lag
        ),
        "Depreciation to Fixed Assets": _decreased(
            depreciation_and_amortization / property_plant_and_equipment, lag
        ),
        "Total Asset Growth": (
            total_assets / previous_assets - 1 > MONTIER_ASSET_GROWTH
        )
        .astype(float)
        .where(total_assets.notna() & previous_assets.notna()),
    }
    # Inventory-free companies cannot raise their inventory days.
    signals["Days Sales of Inventory"] = (
        signals["Days Sales of Inventory"]
        .where(inventory.fillna(0) > 0, 0.0)
        .where(revenue.notna())
    )
    signals["C-Score"] = sum(signals.values())

    return signals


def get_balance_sheet_accruals(
    current_assets: pd.DataFrame,
    cash_and_cash_equivalents: pd.DataFrame,
    current_liabilities: pd.DataFrame,
    short_term_debt: pd.DataFrame,
    tax_payables: pd.DataFrame,
    depreciation_and_amortization: pd.DataFrame,
    lag: int = 1,
) -> pd.DataFrame:
    """
    The accruals from the balance sheet (Sloan, 1996): the change in non-cash working capital,
    without the debt and taxes in current liabilities, minus depreciation. Delta is the change
    over `lag` periods.

    The formula is as follows:

    - Accruals = (Delta Current Assets - Delta Cash) - (Delta Current Liabilities -
      Delta Short Term Debt - Delta Taxes Payable) - Depreciation and Amortization

    Args:
        current_assets (pd.DataFrame): The total current assets per ticker (rows) and period
            (columns).
        cash_and_cash_equivalents (pd.DataFrame): The cash and cash equivalents.
        current_liabilities (pd.DataFrame): The total current liabilities.
        short_term_debt (pd.DataFrame): The short term debt.
        tax_payables (pd.DataFrame): The taxes payable.
        depreciation_and_amortization (pd.DataFrame): The depreciation and amortization.
        lag (int, optional): The number of periods to compare with. Defaults to 1.

    Returns:
        pd.DataFrame: The accruals in the reporting currency; a missing item counts as none.
    """
    changes = [
        _change(frame.fillna(0), lag)
        for frame in (
            current_assets,
            cash_and_cash_equivalents,
            current_liabilities,
            short_term_debt,
            tax_payables,
        )
    ]

    return (
        (changes[0] - changes[1])
        - (changes[2] - changes[3] - changes[4])
        - depreciation_and_amortization
    )


def get_accruals_ratios(
    current_assets: pd.DataFrame,
    cash_and_cash_equivalents: pd.DataFrame,
    current_liabilities: pd.DataFrame,
    short_term_debt: pd.DataFrame,
    tax_payables: pd.DataFrame,
    depreciation_and_amortization: pd.DataFrame,
    net_income: pd.DataFrame,
    operating_cash_flow: pd.DataFrame,
    investing_cash_flow: pd.DataFrame,
    total_assets: pd.DataFrame,
    lag: int = 1,
) -> dict[str, pd.DataFrame]:
    """
    The accruals ratios: the part of earnings that is not backed by cash, scaled by the
    average of the total assets at the start and the end of the period.

    Sloan (1996) showed that companies with high accruals have less persistent earnings and
    lower future returns. The balance sheet accruals ratio is that of Sloan (1996), with
    Delta the change over `lag` periods. The cash flow accruals ratio is earnings minus free
    cash flow, taken from the cash flow statement.

    The formula is as follows:

    - Balance Sheet Accruals Ratio = ((Delta Current Assets - Delta Cash) - (Delta Current
      Liabilities - Delta Short Term Debt - Delta Taxes Payable) - Depreciation) / Average Total
      Assets
    - Cash Flow Accruals Ratio = (Net Income - Cash Flow from Operations - Cash Flow from
      Investing) / Average Total Assets

    Hribar and Collins (2002) showed that accruals derived from balance
      sheet changes contain errors when a company acquires, divests or discontinues
      operations; they measure accruals as earnings before extraordinary items minus cash
      flow from operations. Subtracting the investing cash flow as well also counts the
      investment in long-term operating assets as an accrual, as the broad accruals of
      Richardson, Sloan, Soliman and Tuna (2005) do.

    Args:
        current_assets (pd.DataFrame): Total current assets per ticker (rows) and period.
        cash_and_cash_equivalents (pd.DataFrame): Cash and cash equivalents.
        current_liabilities (pd.DataFrame): Total current liabilities.
        short_term_debt (pd.DataFrame): Short-term debt.
        tax_payables (pd.DataFrame): Taxes payable.
        depreciation_and_amortization (pd.DataFrame): Depreciation and amortization.
        net_income (pd.DataFrame): Net income.
        operating_cash_flow (pd.DataFrame): Cash flow from operations.
        investing_cash_flow (pd.DataFrame): Cash flow from investing.
        total_assets (pd.DataFrame): Total assets.
        lag (int, optional): The number of periods back that the balance sheet changes and
            the average total assets are measured, one year: 1 for yearly statements and 4
            for quarterly flows summed over the trailing twelve months. Defaults to 1.

    Returns:
        dict[str, pd.DataFrame]: The Balance Sheet Accruals Ratio and the Cash Flow Accruals
        Ratio.
    """
    average_assets = _average(total_assets, lag)
    balance_sheet_accruals = get_balance_sheet_accruals(
        current_assets,
        cash_and_cash_equivalents,
        current_liabilities,
        short_term_debt,
        tax_payables,
        depreciation_and_amortization,
        lag,
    )
    cash_flow_accruals = net_income - operating_cash_flow - investing_cash_flow

    return {
        "Balance Sheet Accruals Ratio": balance_sheet_accruals / average_assets,
        "Cash Flow Accruals Ratio": cash_flow_accruals / average_assets,
    }


def get_modified_jones_accruals(
    net_income: pd.DataFrame,
    operating_cash_flow: pd.DataFrame,
    total_assets: pd.DataFrame,
    revenue: pd.DataFrame,
    accounts_receivable: pd.DataFrame,
    property_plant_and_equipment: pd.DataFrame,
    lag: int = 1,
    method: str = "time_series",
    min_observations: int = JONES_MINIMUM_OBSERVATIONS,
    intercept: bool = False,
) -> dict[str, pd.DataFrame]:
    """
    The discretionary accruals of the modified Jones model (Dechow, Sloan and Sweeney,
    1995).

    It is the part of the total accruals that the change in revenues and the fixed assets do
    not explain.

    Every term is scaled by the total assets at the start of the period, $$A(t-1)$$. Delta REV and
    Delta REC are the changes in revenue and receivables. The second line is the estimation
    (Jones, 1991), without an intercept.

    The formula is as follows:

    - Total Accruals = (Net Income - Cash Flow from Operations) / Total Assets(t-1)
    - Total Accruals = a_1 * 1 / A(t-1) + a_2 * Delta REV / A(t-1) + a_3 * PPE / A(t-1) + e
    - Non Discretionary Accruals = a_1 * 1 / A(t-1) + a_2 * (Delta REV - Delta REC) / A(t-1) +
      a_3 * PPE / A(t-1)
    - Discretionary Accruals = Total Accruals - Non Discretionary Accruals

    With an intercept a constant $$a_0$$ is added to the estimation and to the non-discretionary
    accruals (Kothari, Leone and Wasley, 2005).

    In the time series method the coefficients of every period are estimated on the
    ticker's own earlier periods (`lag` periods apart, so that quarterly trailing twelve
    months do not overlap), with the change in revenues as in Jones (1991), and the change in
    receivables is subtracted only for the period itself, as in Dechow, Sloan and Sweeney
    (1995). In the cross-section method they are estimated per period across the tickers,
    with the change in revenues minus the change in receivables in the estimation as well,
    as in the cross-sectional modified Jones model of the later literature.

    Referenced against:
    - statsmodels, OLS (time series): https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.OLS.html
    - statsmodels, OLS (with an intercept): https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.OLS.html

    Args:
        net_income (pd.DataFrame): Net income per ticker (rows) and period (columns).
        operating_cash_flow (pd.DataFrame): Cash flow from operations.
        total_assets (pd.DataFrame): Total assets.
        revenue (pd.DataFrame): Revenue.
        accounts_receivable (pd.DataFrame): Accounts receivable.
        property_plant_and_equipment (pd.DataFrame): Property, plant and equipment (gross in
            Jones, 1991).
        lag (int, optional): The number of periods back that the changes and the beginning
            assets are taken, one year: 1 for yearly statements and 4 for quarterly flows
            summed over the trailing twelve months. Defaults to 1.
        method (str, optional): Options are: "time_series" (each ticker's earlier periods),
            "cross_section" (the tickers of each period). Defaults to "time_series".
        min_observations (int, optional): The fewest observations a regression is estimated
            on, earlier periods or tickers. Defaults to 10.
        intercept (bool, optional): Whether to add a constant to the regression (Kothari,
            Leone and Wasley, 2005), which then needs one observation more. Defaults to False,
            the formulation of Jones (1991) and Dechow, Sloan and Sweeney (1995).

    Raises:
        ValueError: If the method is not "time_series" or "cross_section", or fewer
            observations than the coefficients (three, or four with the intercept) are asked for.

    Returns:
        dict[str, pd.DataFrame]: The Total Accruals, Non-Discretionary Accruals and
        Discretionary Accruals, scaled by the beginning total assets; the last two NaN where
        fewer than `min_observations` observations are available.
    """
    check_option("method", method, ("cross_section", "time_series"))
    coefficient_count = len(JONES_REGRESSORS) + intercept
    if min_observations < coefficient_count:
        raise InvalidArgumentError(
            f"The model estimates {coefficient_count} coefficients and needs at least "
            f"as many observations, not {min_observations}."
        )

    # A company with no or negative assets at the start of the period has no scale.
    beginning_assets = _previous(total_assets, lag)
    beginning_assets = beginning_assets.where(beginning_assets > 0)

    total_accruals = (net_income - operating_cash_flow) / beginning_assets
    inverse_assets = 1 / beginning_assets
    revenue_change = _change(revenue, lag) / beginning_assets
    cash_revenue_change = (
        revenue_change - _change(accounts_receivable, lag) / beginning_assets
    )
    fixed_assets = property_plant_and_equipment / beginning_assets

    # Observations (tickers by periods) by regressor, in the order of JONES_REGRESSORS and
    # followed by a column of ones for the intercept, which enters the estimation and the
    # non-discretionary accruals alike.
    constant = [np.ones(inverse_assets.shape)] if intercept else []
    estimation = np.stack(
        [
            inverse_assets.to_numpy(float),
            (
                revenue_change if method == "time_series" else cash_revenue_change
            ).to_numpy(float),
            fixed_assets.to_numpy(float),
            *constant,
        ],
        axis=-1,
    )
    event = np.stack(
        [
            inverse_assets.to_numpy(float),
            cash_revenue_change.to_numpy(float),
            fixed_assets.to_numpy(float),
            *constant,
        ],
        axis=-1,
    )
    dependent = total_accruals.to_numpy(float)

    non_discretionary = np.full(dependent.shape, np.nan)
    tickers, periods = dependent.shape
    for period in range(periods):
        if method == "cross_section":
            coefficients = helpers.least_squares_coefficients(
                dependent[:, period], estimation[:, period], min_observations
            )
            non_discretionary[:, period] = event[:, period] @ coefficients
            continue
        # Only the periods before, one year apart, so the estimate uses what was known
        # at the start of the period and quarterly trailing sums do not overlap.
        earlier = np.arange(period - lag, -1, -lag)
        for ticker in range(tickers):
            coefficients = helpers.least_squares_coefficients(
                dependent[ticker, earlier],
                estimation[ticker, earlier],
                min_observations,
            )
            non_discretionary[ticker, period] = event[ticker, period] @ coefficients

    non_discretionary_accruals = pd.DataFrame(
        non_discretionary, index=total_accruals.index, columns=total_accruals.columns
    )

    return {
        "Total Accruals": total_accruals,
        "Non-Discretionary Accruals": non_discretionary_accruals,
        "Discretionary Accruals": total_accruals - non_discretionary_accruals,
    }


def get_rank_z_score(frame: pd.DataFrame) -> pd.DataFrame:
    """
    The cross-sectional z-score of the ranks of a ticker by period frame.

    In every period the tickers are ranked (the average rank for ties) and the ranks are
    standardized to a mean of 0 and a standard deviation of 1 (with $$n - 1$$ in the denominator) across the tickers
    with a value. Ranks make the score robust to outliers, as in Asness, Frazzini and
    Pedersen (2019).

    Args:
        frame (pd.DataFrame): the values with the tickers as the index and the periods as the columns.

    Returns:
        pd.DataFrame: the rank z-scores in the same shape as the input, NaN where a ticker has no value.
    """
    ranks = frame.rank(axis=0)
    return (ranks - ranks.mean(axis=0)) / ranks.std(axis=0)


def get_quality_minus_junk(
    components: dict[str, dict[str, pd.DataFrame]],
) -> dict[str, pd.DataFrame]:
    """
    The Quality Minus Junk score of Asness, Frazzini and Pedersen (2019) from its measures,
    each a ticker by period frame in which a higher value means a higher quality.

    Every measure is turned into the cross-sectional z-score of its ranks, each component is
    the z-score of the average of its measures, and the Quality Score is the z-score of the
    sum of the components. A measure that is missing for a ticker is left out of that
    ticker's average.

    Args:
        components (dict[str, dict[str, pd.DataFrame]]): The measures per component, e.g.
            {"Profitability": {"Gross Profits to Assets": ..., ...}, "Safety": {...}}.

    Returns:
        dict[str, pd.DataFrame]: The z-score of every component and the Quality Score, each a
        ticker by period frame.
    """
    scores: dict[str, pd.DataFrame] = {}
    for component, measures in components.items():
        z_scores = [get_rank_z_score(measure) for measure in measures.values()]
        average = pd.concat(z_scores).groupby(level=0, sort=False).mean()
        scores[component] = get_rank_z_score(average.reindex(z_scores[0].index))

    # A ticker without every component has no Quality Score, rather than one from fewer components.  # noqa: E501
    total = reduce(operator.add, scores.values())
    scores["Quality Score"] = get_rank_z_score(total)
    return scores


def get_value_composite(yields: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """
    A value composite from valuation yields, each a ticker by period frame in which a higher
    value means a cheaper company, in the manner of O'Shaughnessy's (2012) Value Composite and
    the rank z-scores of Asness, Frazzini and Pedersen (2019).

    Every yield is turned into the cross-sectional z-score of its ranks and the Value Score is
    the z-score of the ranks of their average. A yield that is missing for a ticker is left out
    of that ticker's average.

    Args:
        yields (dict[str, pd.DataFrame]): The yields, e.g. {"Earnings Yield": ..., "Book to
            Price": ...}.

    Returns:
        dict[str, pd.DataFrame]: The rank z-score of every yield and the Value Score, each a
        ticker by period frame.
    """
    scores = {name: get_rank_z_score(frame) for name, frame in yields.items()}
    average = pd.concat(scores.values()).groupby(level=0, sort=False).mean()
    first = next(iter(scores.values()))
    scores["Value Score"] = get_rank_z_score(average.reindex(first.index))
    return scores


def get_accrual_quality(
    working_capital_accruals: pd.DataFrame,
    operating_cash_flow: pd.DataFrame,
    window: int = 8,
    lag: int = 1,
    change_in_revenue: pd.DataFrame | None = None,
    property_plant_and_equipment: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    The accrual quality of Dechow and Dichev (2002).

    It is the standard deviation of the residuals of a regression of each company's working
    capital accruals on its past, present and future operating cash flows. Accruals that do
    not map into cash flows (large residuals) are of low quality, so a higher value means
    lower quality. With the change in revenue and the property, plant and equipment it is
    the model of McNichols (2002).

    The regression is estimated per company over the `window` years before the period; the
    second line, with the change in revenue and the property, plant and equipment, is the
    model of McNichols (2002). The Accrual Quality is the standard deviation of the residuals
    $$e_t$$ (with $$n - 1$$ in the denominator).

    The formula is as follows:

        - Delta WC = b_0 + b_1 * CFO(t-1) + b_2 * CFO + b_3 * CFO(t+1) + e_t
        - Delta WC = b_0 + b_1 * CFO(t-1) + b_2 * CFO + b_3 * CFO(t+1) + b_4 * Delta Revenue +
          b_5 * PPE + e_t
        - Accrual Quality = std(e_t)

    Every variable is scaled by the average total assets of its year before it is passed in.

    Args:
        working_capital_accruals (pd.DataFrame): The increase in working capital (ΔWC) per ticker
            (rows) and period (columns), scaled by the average total assets.
        operating_cash_flow (pd.DataFrame): The cash flow from operations, scaled likewise.
        window (int, optional): The number of years in every regression; Dechow and Dichev
            required at least 8. Defaults to 8.
        lag (int, optional): The number of columns in a year: 1 for yearly statements and 4 for
            quarterly flows summed over the trailing twelve months. Defaults to 1.
        change_in_revenue (pd.DataFrame | None, optional): The change in revenue, scaled, for the
            McNichols model. Defaults to None.
        property_plant_and_equipment (pd.DataFrame | None, optional): The property, plant and
            equipment, scaled, for the McNichols model. Defaults to None.

    Returns:
        pd.DataFrame: The accrual quality per ticker and period: the regression of period T uses
        the accruals of the `window` years up to T - 1 (whose future cash flow, that of T at the
        latest, is known at T), so it never looks ahead. NaN with fewer complete years.

    References:
    - Dechow, P. M. and Dichev, I. D. (2002). "The Quality of Accruals and Earnings: The Role
      of Accrual Estimation Errors." The Accounting Review, 77(Supplement), 35-59.
    - McNichols, M. F. (2002). "Discussion of The Quality of Accruals and Earnings."
      The Accounting Review, 77(Supplement), 61-69.
    """
    regressors = [
        _previous(operating_cash_flow, lag),
        operating_cash_flow,
        _previous(operating_cash_flow, -lag),
    ]
    if change_in_revenue is not None and property_plant_and_equipment is not None:
        regressors += [change_in_revenue, property_plant_and_equipment]
    coefficient_count = len(regressors) + 1
    if window <= coefficient_count:
        raise InvalidArgumentError(
            f"The regression estimates {coefficient_count} coefficients and needs a window of "
            f"more years, not {window}."
        )

    design = np.stack(
        [np.ones(working_capital_accruals.shape)]
        + [frame.to_numpy(float) for frame in regressors],
        axis=-1,
    )
    dependent = working_capital_accruals.to_numpy(float)
    quality = np.full(dependent.shape, np.nan)
    tickers, periods = dependent.shape

    for period in range(periods):
        # The years T - 1, T - 2, ... of the window: their future cash flows are known at T.
        years = np.arange(period - lag, period - lag * (window + 1), -lag)
        if years.min() < 0:
            continue
        for ticker in range(tickers):
            y, x = dependent[ticker, years], design[ticker, years]
            if not (np.isfinite(y).all() and np.isfinite(x).all()):
                continue
            coefficients = helpers.least_squares_coefficients(y, x, window)
            if np.isnan(coefficients).any():
                continue
            quality[ticker, period] = np.std(y - x @ coefficients, ddof=1)

    return pd.DataFrame(
        quality,
        index=working_capital_accruals.index,
        columns=working_capital_accruals.columns,
    )


def get_earnings_attributes(
    earnings_per_share: pd.DataFrame,
    earnings_to_assets: pd.DataFrame,
    cash_flow_to_assets: pd.DataFrame,
    window: int = 10,
    lag: int = 1,
) -> dict[str, pd.DataFrame]:
    """
    The accounting-based earnings attributes of Francis, LaFond, Olsson and Schipper (2004),
    each over the N = `window` years up to the period.

    The Persistence is the slope $$phi_1$$ of the regression in the first line, estimated per
    company, the Predictability the square root of the error variance of that regression, and
    the standard deviations std are taken with $$n - 1$$ in the denominator. EPS(t-1) is the EPS a year earlier.

    The formula is as follows:

        - EPS = phi_0 + phi_1 * EPS(t-1) + nu_t
        - Persistence = phi_1
        - Predictability = sqrt(sum(t=1..N, nu_t^2) / (N - 2))
        - Smoothness = std(Earnings / Total Assets(t-1)) / std(Cash Flow from Operations /
          Total Assets(t-1))

    Higher persistence means more persistent earnings; higher predictability and smoothness
    values mean less predictable and less smooth earnings (as in the paper, larger values are
    less desirable).

    Args:
        earnings_per_share (pd.DataFrame): The earnings before extraordinary items per share, per
            ticker (rows) and period (columns).
        earnings_to_assets (pd.DataFrame): The earnings over the total assets at the start of the
            year.
        cash_flow_to_assets (pd.DataFrame): The cash flow from operations over the total assets
            at the start of the year.
        window (int, optional): The number of years in every window (Francis et al. use 10).
            Defaults to 10.
        lag (int, optional): The number of columns in a year: 1 for yearly statements and 4 for
            quarterly flows summed over the trailing twelve months. Defaults to 1.

    Returns:
        dict[str, pd.DataFrame]: The Persistence, Predictability and Smoothness per ticker and
        period, NaN unless every year of the window (and the year before it for the
        persistence regression) is available.

    References:
    - Francis, J., LaFond, R., Olsson, P. M. and Schipper, K. (2004). "Costs of Equity and
      Earnings Attributes." The Accounting Review, 79(4), 967-1010.
    """
    if window < 3:  # noqa: PLR2004
        raise InvalidArgumentError(
            "The window needs at least 3 years for a regression."
        )

    earnings = earnings_per_share.to_numpy(float)
    previous_earnings = _previous(earnings_per_share, lag).to_numpy(float)
    scaled_earnings = earnings_to_assets.to_numpy(float)
    scaled_cash_flow = cash_flow_to_assets.to_numpy(float)
    tickers, periods = earnings.shape
    persistence = np.full(earnings.shape, np.nan)
    predictability = np.full(earnings.shape, np.nan)
    smoothness = np.full(earnings.shape, np.nan)

    for period in range(periods):
        years = np.arange(period, period - lag * window, -lag)
        if years.min() < 0:
            continue
        for ticker in range(tickers):
            y, x = earnings[ticker, years], previous_earnings[ticker, years]
            if np.isfinite(y).all() and np.isfinite(x).all():
                design = np.column_stack([np.ones(window), x])
                coefficients = helpers.least_squares_coefficients(y, design, window)
                if np.isfinite(coefficients).all():
                    residuals = y - design @ coefficients
                    persistence[ticker, period] = coefficients[1]
                    predictability[ticker, period] = np.sqrt(
                        (residuals**2).sum() / (window - 2)
                    )
            income, cash = (
                scaled_earnings[ticker, years],
                scaled_cash_flow[ticker, years],
            )
            if np.isfinite(income).all() and np.isfinite(cash).all():
                cash_deviation = np.std(cash, ddof=1)
                if cash_deviation > 0:
                    smoothness[ticker, period] = np.std(income, ddof=1) / cash_deviation

    def frame(values: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(
            values, index=earnings_per_share.index, columns=earnings_per_share.columns
        )

    return {
        "Persistence": frame(persistence),
        "Predictability": frame(predictability),
        "Smoothness": frame(smoothness),
    }


def get_graham_criteria(
    revenue: pd.DataFrame,
    total_current_assets: pd.DataFrame,
    total_current_liabilities: pd.DataFrame,
    long_term_debt: pd.DataFrame,
    net_income: pd.DataFrame,
    dividends_paid: pd.DataFrame,
    earnings_per_share: pd.DataFrame,
    share_price: pd.DataFrame,
    book_value_per_share: pd.DataFrame,
    minimum_revenue: float = 800_000_000,
    lag: int = 1,
) -> dict[str, pd.DataFrame]:
    """
    The seven criteria Benjamin Graham sets for the stocks of the defensive investor,
    whether each is met.

    The criteria come from The Intelligent Investor (1973, chapter 14), each 1 when the
    condition of its line holds, 0 when not and NaN when the data does not reach back far
    enough. Recent EPS is the average EPS of the last 3 years and Past EPS that of the 3 years
    ending ten years earlier, (t-j) is j years earlier, and the minimum runs over the past 10
    years ($$j = 0$$ to 9) for the earnings stability and the past 20 years ($$j = 0$$ to 19) for the
    dividend record. The strong financial condition asks for current assets of at least twice
    the current liabilities and long term debt of at most the net current assets, the earnings
    growth for a recent EPS at least a third above the past one, and the moderate price to
    assets for a positive recent EPS and book value.

    The formula is as follows:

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

    Args:
        revenue (pd.DataFrame): The yearly revenue per ticker (rows) and period (columns).
        total_current_assets (pd.DataFrame): The current assets.
        total_current_liabilities (pd.DataFrame): The current liabilities.
        long_term_debt (pd.DataFrame): The long-term debt.
        net_income (pd.DataFrame): The yearly net income.
        dividends_paid (pd.DataFrame): The yearly dividends paid (any sign).
        earnings_per_share (pd.DataFrame): The yearly earnings per share.
        share_price (pd.DataFrame): The share price at the end of the period.
        book_value_per_share (pd.DataFrame): The book value per share.
        minimum_revenue (float, optional): The revenue of the size criterion. Defaults to
            800 million, Graham's $100 million of 1971 in 2025 prices.
        lag (int, optional): The number of columns in a year: 1 for yearly statements and 4 for
            quarterly flows summed over the trailing twelve months. Defaults to 1.

    Returns:
        dict[str, pd.DataFrame]: Every criterion per ticker and period.

    References:
    - Graham, B. (1973). "The Intelligent Investor." Harper & Row, 4th revised edition,
      chapter 14.
    """

    def known(condition: pd.DataFrame, *frames: pd.DataFrame) -> pd.DataFrame:
        # 1 or 0 where every input is known, NaN otherwise.
        mask = reduce(operator.and_, [frame.notna() for frame in frames])
        return condition.astype(float).where(mask)

    def years(frame: pd.DataFrame, count: int, start: int = 0) -> list[pd.DataFrame]:
        return [_previous(frame, (start + year) * lag) for year in range(count)]

    def every_year(frames: list[pd.DataFrame], test) -> pd.DataFrame:
        passed = reduce(operator.and_, [test(frame) for frame in frames])
        return known(passed, *frames)

    working_capital = total_current_assets - total_current_liabilities
    recent_earnings = sum(years(earnings_per_share, 3)) / 3
    past_earnings = sum(years(earnings_per_share, 3, start=10)) / 3
    price_to_earnings = share_price / recent_earnings.where(recent_earnings > 0)
    price_to_book = share_price / book_value_per_share.where(book_value_per_share > 0)

    return {
        "Adequate Size": known(revenue >= minimum_revenue, revenue),
        "Strong Financial Condition": known(
            (total_current_assets - 2 * total_current_liabilities >= 0)
            & (working_capital - long_term_debt >= 0),
            total_current_assets,
            total_current_liabilities,
            long_term_debt,
        ),
        "Earnings Stability": every_year(
            years(net_income, 10), lambda frame: frame > 0
        ),
        "Dividend Record": every_year(
            years(dividends_paid, 20), lambda frame: frame != 0
        ),
        "Earnings Growth": known(
            recent_earnings - (past_earnings + abs(past_earnings) / 3) >= 0,
            recent_earnings,
            past_earnings,
        ),
        "Moderate Price to Earnings": known(
            (price_to_earnings <= 15) & (recent_earnings > 0),  # noqa: PLR2004
            share_price,
            recent_earnings,
        ),
        "Moderate Price to Assets": known(
            (price_to_earnings * price_to_book <= 22.5)  # noqa: PLR2004
            & (recent_earnings > 0)
            & (book_value_per_share > 0),
            share_price,
            recent_earnings,
            book_value_per_share,
        ),
    }


# Benford (1938): the share of numbers whose first digit is d is log10(1 + 1/d).
BENFORD_FIRST_DIGITS = np.log10(1 + 1 / np.arange(1, 10))

# The Kolmogorov-Smirnov critical value at the 5% level is this constant over the square root
# of the number of items (Amiram, Bozanic and Rouen, 2015).
BENFORD_CRITICAL_CONSTANT = 1.36


def get_accrual_components(
    total_assets: pd.DataFrame,
    current_assets: pd.DataFrame,
    current_liabilities: pd.DataFrame,
    total_liabilities: pd.DataFrame,
    cash_and_short_term_investments: pd.DataFrame,
    short_term_investments: pd.DataFrame,
    long_term_investments: pd.DataFrame,
    short_term_debt: pd.DataFrame,
    long_term_debt: pd.DataFrame,
    preferred_stock: pd.DataFrame,
    lag: int = 1,
) -> dict[str, pd.DataFrame]:
    """
    The accrual components of Richardson, Sloan, Soliman and Tuna (2005): the change of every
    non-cash part of the balance sheet, which together make up the total accruals, each over
    the average total assets.

    The balance sheet is split into current operating (COA, COL), non-current operating
    (NCOA, NCOL) and financial assets and liabilities (FINL), with Delta the change over `lag`
    periods.

    The formula is as follows:

    - COA = Current Assets - Cash and Short Term Investments
    - COL = Current Liabilities - Short Term Debt
    - NCOA = Total Assets - Current Assets - Long Term Investments
    - NCOL = Total Liabilities - Current Liabilities - Long Term Debt
    - FINL = Short Term Debt + Long Term Debt + Preferred Stock
    - Change in Working Capital = Delta COA - Delta COL
    - Change in Net Non Current Operating Assets = Delta NCOA - Delta NCOL
    - Change in Net Financial Assets = Delta Short Term Investments + Delta Long Term Investments -
      Delta FINL
    - Total Accruals = Change in Working Capital + Change in Net Non Current Operating Assets +
      Change in Net Financial Assets

    so the total accruals are the change in the common equity that is not cash, the change of
    Total Assets - Total Liabilities - Preferred Stock - Cash, with Cash the cash and short term investments
    minus the short term investments. Each component predicts lower future returns when it
    is high, the working capital and non-current operating parts the most, as they are the
    least reliable (Richardson et al., 2005).

    - Richardson, S.A., Sloan, R.G., Soliman, M.T. and Tuna, I. (2005). "Accrual Reliability,
      Earnings Persistence and Stock Prices." Journal of Accounting and Economics, 39(3),
      437-485.

    Args:
        total_assets (pd.DataFrame): The total assets per ticker (rows) and period (columns).
        current_assets (pd.DataFrame): The total current assets.
        current_liabilities (pd.DataFrame): The total current liabilities.
        total_liabilities (pd.DataFrame): The total liabilities.
        cash_and_short_term_investments (pd.DataFrame): The cash and short term investments.
        short_term_investments (pd.DataFrame): The short term investments.
        long_term_investments (pd.DataFrame): The long term investments.
        short_term_debt (pd.DataFrame): The short term debt.
        long_term_debt (pd.DataFrame): The long term debt.
        preferred_stock (pd.DataFrame): The preferred stock.
        lag (int, optional): The number of periods to compare with (4 for quarterly data, a
            year). Defaults to 1.

    Returns:
        dict[str, pd.DataFrame]: The changes in Current Operating Assets, Current Operating
        Liabilities, Working Capital, Non-Current Operating Assets, Non-Current Operating
        Liabilities, Net Non-Current Operating Assets, Short Term Investments, Long Term
        Investments, Financial Liabilities and Net Financial Assets, and the Total Accruals,
        each over the average total assets. A missing investment, debt or preferred stock
        counts as none.
    """
    average_assets = _average(total_assets, lag)
    short_term_investments = short_term_investments.fillna(0)
    long_term_investments = long_term_investments.fillna(0)
    short_term_debt = short_term_debt.fillna(0)
    long_term_debt = long_term_debt.fillna(0)

    current_operating_assets = current_assets - cash_and_short_term_investments.fillna(
        0
    )
    current_operating_liabilities = current_liabilities - short_term_debt
    non_current_operating_assets = total_assets - current_assets - long_term_investments
    non_current_operating_liabilities = (
        total_liabilities - current_liabilities - long_term_debt
    )
    financial_liabilities = short_term_debt + long_term_debt + preferred_stock.fillna(0)

    changes = {
        "Change in Current Operating Assets": _change(current_operating_assets, lag),
        "Change in Current Operating Liabilities": _change(
            current_operating_liabilities, lag
        ),
        "Change in Non-Current Operating Assets": _change(
            non_current_operating_assets, lag
        ),
        "Change in Non-Current Operating Liabilities": _change(
            non_current_operating_liabilities, lag
        ),
        "Change in Short Term Investments": _change(short_term_investments, lag),
        "Change in Long Term Investments": _change(long_term_investments, lag),
        "Change in Financial Liabilities": _change(financial_liabilities, lag),
    }
    working_capital = (
        changes["Change in Current Operating Assets"]
        - changes["Change in Current Operating Liabilities"]
    )
    net_non_current = (
        changes["Change in Non-Current Operating Assets"]
        - changes["Change in Non-Current Operating Liabilities"]
    )
    net_financial = (
        changes["Change in Short Term Investments"]
        + changes["Change in Long Term Investments"]
        - changes["Change in Financial Liabilities"]
    )

    components = {
        "Change in Current Operating Assets": changes[
            "Change in Current Operating Assets"
        ],
        "Change in Current Operating Liabilities": changes[
            "Change in Current Operating Liabilities"
        ],
        "Change in Working Capital": working_capital,
        "Change in Non-Current Operating Assets": changes[
            "Change in Non-Current Operating Assets"
        ],
        "Change in Non-Current Operating Liabilities": changes[
            "Change in Non-Current Operating Liabilities"
        ],
        "Change in Net Non-Current Operating Assets": net_non_current,
        "Change in Short Term Investments": changes["Change in Short Term Investments"],
        "Change in Long Term Investments": changes["Change in Long Term Investments"],
        "Change in Financial Liabilities": changes["Change in Financial Liabilities"],
        "Change in Net Financial Assets": net_financial,
        "Total Accruals": working_capital + net_non_current + net_financial,
    }

    return {name: value / average_assets for name, value in components.items()}


def get_benford_statistics(values: np.ndarray | pd.Series) -> pd.Series:
    """
    How far the first digits of a set of reported numbers are from Benford's law: in
    naturally occurring numbers a first digit d appears with a share of log10(1 + 1/d), so
    30.1% start with a 1 and 4.6% with a 9, and numbers that were made up or adjusted tend
    to depart from it.

    The formulas are as follows:

    - Expected Share_d = ln(1 + 1 / d) / ln(10)
    - Mean Absolute Deviation = sum(d=1..9, abs(Actual Share_d - Expected Share_d)) / 9
    - Kolmogorov Smirnov Statistic = max(abs(sum(j=1..d, Actual Share_j) -
      sum(j=1..d, Expected Share_j)))
    - Critical Value = 1.36 / sqrt(N)

    The first digit d runs from 1 to 9, the maximum runs over d and N is the number of items.
    The Critical Value is the statistic above which the digits depart from the law at the 5%
    level.

    The first digit is that of the absolute value; zeros and values below 1 (per-share
    figures in cents, ratios) are left out. Amiram, Bozanic and Rouen (2015) call the mean
    absolute deviation of a company's financial statements its FSD score, which is higher
    for companies with restatements and lower-quality earnings.

    - Nigrini, M.J. (2012). Benford's Law: Applications for Forensic Accounting, Auditing, and
      Fraud Detection. Wiley.
    - Amiram, D., Bozanic, Z. and Rouen, E. (2015). "Financial Statement Errors: Evidence from
      the Distributional Properties of Financial Statement Numbers." Review of Accounting
      Studies, 20(4), 1540-1593.

    Args:
        values (np.ndarray | pd.Series): The reported numbers.

    Returns:
        pd.Series: The number of Items used, the Mean Absolute Deviation (the FSD score), the
        Kolmogorov-Smirnov Statistic and its Critical Value; NaN without any number of at
        least 1.
    """
    numbers = np.abs(np.asarray(values, dtype=float))
    numbers = numbers[np.isfinite(numbers) & (numbers >= 1)]
    result = pd.Series(
        {
            "Items": float(len(numbers)),
            "Mean Absolute Deviation": np.nan,
            "Kolmogorov-Smirnov Statistic": np.nan,
            "Critical Value": np.nan,
        }
    )

    if not len(numbers):
        return result

    first_digits = (numbers / 10 ** np.floor(np.log10(numbers))).astype(int)
    # A value such as 9.9999999 can round to 10 in floating point; its first digit is 9.
    first_digits = np.clip(first_digits, 1, 9)
    shares = np.bincount(first_digits, minlength=10)[1:] / len(numbers)
    deviation = float(np.mean(np.abs(shares - BENFORD_FIRST_DIGITS)))

    result["Mean Absolute Deviation"] = deviation
    result["Kolmogorov-Smirnov Statistic"] = float(
        np.max(np.abs(np.cumsum(shares) - np.cumsum(BENFORD_FIRST_DIGITS)))
    )
    result["Critical Value"] = BENFORD_CRITICAL_CONSTANT / np.sqrt(len(numbers))

    return result


def get_earnings_management_measures(
    operating_income_to_assets: pd.DataFrame,
    cash_flow_to_assets: pd.DataFrame,
    accruals_to_assets: pd.DataFrame,
    window: int = 5,
    lag: int = 1,
) -> dict[str, pd.DataFrame]:
    """
    The earnings management measures of Leuz, Nanda and Wysocki (2003), for one company over
    the `window` years up to each period. The Operating Earnings Smoothness (EM1, standard
    deviations with $$n - 1$$ in the denominator) is below 1 when reported earnings vary less than the cash flows
    they come from. The Accruals and Cash Flow Correlation (EM2, Spearman the rank
    correlation, Delta the change from the year before) is strongly negative when accruals
    offset cash flow shocks. The Accruals Magnitude (EM3, Median the median over the years)
    shows how much of the earnings is accruals.

    The formula is as follows:

    - Operating Earnings Smoothness = std(Operating Income / Total Assets(t-1)) /
      std(Cash Flow from Operations / Total Assets(t-1))
    - Accruals and Cash Flow Correlation = Spearman(Delta Accruals / Total Assets(t-1),
      Delta Cash Flow from Operations / Total Assets(t-1))
    - Accruals Magnitude = Median(abs(Accruals) / abs(Cash Flow from Operations))

    The paper measures them per country over its companies; per company they are computed
    over the years of the window, as in the studies that use them for single companies. The
    accruals are those of the balance sheet (Sloan, 1996), as in the paper. The fourth
    measure of the paper, the frequency of small profits against small losses, needs many
    companies and is left out.

    - Leuz, C., Nanda, D. and Wysocki, P.D. (2003). "Earnings Management and Investor
      Protection: An International Comparison." Journal of Financial Economics, 69(3),
      505-527.

    Args:
        operating_income_to_assets (pd.DataFrame): The operating income over the total assets
            at the start of the year, per ticker (rows) and period (columns).
        cash_flow_to_assets (pd.DataFrame): The cash flow from operations over the same
            assets.
        accruals_to_assets (pd.DataFrame): The accruals over the same assets.
        window (int, optional): The number of years in every window. Defaults to 5.
        lag (int, optional): The number of columns in a year: 1 for yearly statements and 4
            for quarterly flows summed over the trailing twelve months. Defaults to 1.

    Returns:
        dict[str, pd.DataFrame]: The Operating Earnings Smoothness, Accruals and Cash Flow
        Correlation and Accruals Magnitude per ticker and period, NaN unless every year of the
        window (and the year before it for the changes) is available.

    Raises:
        ValueError: When the window holds fewer than 3 years.
    """
    if window < 3:  # noqa: PLR2004
        raise InvalidArgumentError(
            "The window needs at least 3 years for a correlation."
        )

    income = operating_income_to_assets.to_numpy(float)
    cash = cash_flow_to_assets.to_numpy(float)
    accruals = accruals_to_assets.to_numpy(float)
    cash_changes = (cash_flow_to_assets - _previous(cash_flow_to_assets, lag)).to_numpy(
        float
    )
    accrual_changes = (
        accruals_to_assets - _previous(accruals_to_assets, lag)
    ).to_numpy(float)
    smoothness = np.full(income.shape, np.nan)
    correlation = np.full(income.shape, np.nan)
    magnitude = np.full(income.shape, np.nan)

    for period in range(income.shape[1]):
        years = np.arange(period, period - lag * window, -lag)
        if years.min() < 0:
            continue
        for ticker in range(income.shape[0]):
            window_income, window_cash = income[ticker, years], cash[ticker, years]
            if np.isfinite(window_income).all() and np.isfinite(window_cash).all():
                cash_deviation = np.std(window_cash, ddof=1)
                if cash_deviation > 0:
                    smoothness[ticker, period] = (
                        np.std(window_income, ddof=1) / cash_deviation
                    )
                window_accruals = accruals[ticker, years]
                if np.isfinite(window_accruals).all() and (window_cash != 0).all():
                    magnitude[ticker, period] = np.median(
                        np.abs(window_accruals) / np.abs(window_cash)
                    )
            changes = (accrual_changes[ticker, years], cash_changes[ticker, years])
            if all(np.isfinite(change).all() for change in changes):
                correlation[ticker, period] = stats.spearmanr(*changes).statistic

    columns = operating_income_to_assets.columns
    index = operating_income_to_assets.index

    return {
        "Operating Earnings Smoothness": pd.DataFrame(
            smoothness, index=index, columns=columns
        ),
        "Accruals and Cash Flow Correlation": pd.DataFrame(
            correlation, index=index, columns=columns
        ),
        "Accruals Magnitude": pd.DataFrame(magnitude, index=index, columns=columns),
    }


def get_conservatism(
    net_income: pd.DataFrame,
    depreciation_and_amortization: pd.DataFrame,
    operating_cash_flow: pd.DataFrame,
    accounts_receivable: pd.DataFrame,
    inventory: pd.DataFrame,
    prepaids: pd.DataFrame,
    accounts_payable: pd.DataFrame,
    tax_payables: pd.DataFrame,
    total_assets: pd.DataFrame,
    years: int = 3,
    lag: int = 1,
) -> pd.DataFrame:
    """
    The accounting conservatism of Givoly and Hayn (2000): the negative of the non-operating
    accruals accumulated over three years, over the average total assets. Conservative
    accounting recognizes losses early (write-downs, provisions), which shows up as lasting
    negative accruals outside the working capital.

    The formula is as follows:

    - Total Accruals = Net Income + Depreciation and Amortization - Cash Flow from Operations
    - Operating Accruals = Delta Accounts Receivable + Delta Inventory + Delta Prepaids -
      Delta Accounts Payable - Delta Tax Payables
    - Non Operating Accruals = Total Accruals - Operating Accruals
    - Conservatism = -sum(j=0..Y-1, Non Operating Accruals(t-j)) / Average Total Assets
    - Average Total Assets = sum(j=0..Y-1, Total Assets(t-j)) / Y

    Delta is the change over the year, (t-j) j years earlier and Y = `years` (3 by default) the
    number of years accumulated.

    A higher value means more conservative accounting.

    - Givoly, D. and Hayn, C. (2000). "The Changing Time-Series Properties of Earnings, Cash
      Flows and Accruals: Has Financial Reporting Become More Conservative?" Journal of
      Accounting and Economics, 29(3), 287-320.

    Args:
        net_income (pd.DataFrame): The net income per ticker (rows) and period (columns).
        depreciation_and_amortization (pd.DataFrame): The depreciation and amortization.
        operating_cash_flow (pd.DataFrame): The cash flow from operations.
        accounts_receivable (pd.DataFrame): The accounts receivable.
        inventory (pd.DataFrame): The inventory.
        prepaids (pd.DataFrame): The prepaid expenses.
        accounts_payable (pd.DataFrame): The accounts payable.
        tax_payables (pd.DataFrame): The taxes payable.
        total_assets (pd.DataFrame): The total assets.
        years (int, optional): The number of years accumulated. Defaults to 3.
        lag (int, optional): The number of columns in a year: 1 for yearly statements and 4
            for quarterly flows summed over the trailing twelve months. Defaults to 1.

    Returns:
        pd.DataFrame: The conservatism per ticker and period; a missing working capital item
        counts as none, a missing year makes it NaN.
    """
    total_accruals = net_income + depreciation_and_amortization - operating_cash_flow
    operating_accruals = (
        _change(accounts_receivable.fillna(0).where(total_assets.notna()), lag)
        + _change(inventory.fillna(0).where(total_assets.notna()), lag)
        + _change(prepaids.fillna(0).where(total_assets.notna()), lag)
        - _change(accounts_payable.fillna(0).where(total_assets.notna()), lag)
        - _change(tax_payables.fillna(0).where(total_assets.notna()), lag)
    )
    non_operating_accruals = total_accruals - operating_accruals
    accumulated = sum(
        _previous(non_operating_accruals, lag * year) for year in range(years)
    )
    average_assets = (
        sum(_previous(total_assets, lag * year) for year in range(years)) / years
    )

    return -accumulated / average_assets


def get_earnings_consistency(
    earnings_per_share: pd.DataFrame,
    window: int = 4,
    lag: int = 1,
    longest_streak: int = 8,
) -> dict[str, pd.DataFrame]:
    """
    How steadily a company's earnings per share grow: the number of periods in a row they
    rose against the same period a year earlier (Loh and Warachka, 2012), and the average
    change over its average absolute change (Alwathainani, 2009).

    The formulas are as follows:

    - Delta EPS = EPS - EPS(t-lag)
    - Earnings Increase Streak = min(Earnings Increase Streak(t-1) + 1, `longest_streak`) if Delta EPS > 0
    - Earnings Increase Streak = 0 if Delta EPS <= 0
    - Earnings Consistency = mean(Delta EPS) / mean(abs(Delta EPS))

    EPS(t-lag) is the EPS a year earlier, so the streak counts the consecutive periods up to t
    with a rise, at most `longest_streak` (8 by default); a period with an unknown change is NaN
    and starts the count again. The means run over the `window` years up to t, so the
    consistency runs from -1 (every change a decline) to 1 (every change an increase).

    Companies with long streaks and consistent growth earn higher returns afterwards, as
    investors underreact to a gradual series of good news.

    - Loh, R.K. and Warachka, M. (2012). "Streaks in Earnings Surprises and the Cross-Section
      of Stock Returns." Management Science, 58(7), 1305-1321.
    - Alwathainani, A.M. (2009). "Consistency of Firms' Past Financial Performance Measures
      and Future Returns." The British Accounting Review, 41(3), 184-196.

    Args:
        earnings_per_share (pd.DataFrame): The earnings per share per ticker (rows) and period
            (columns).
        window (int, optional): The number of years of changes in the consistency. Defaults
            to 4 (48 months, as Alwathainani).
        lag (int, optional): The number of columns in a year: 1 for yearly and 4 for
            quarterly statements. Defaults to 1.
        longest_streak (int, optional): The streak counted at most. Defaults to 8, as Loh and
            Warachka count up to eight quarters.

    Returns:
        dict[str, pd.DataFrame]: The Earnings Increase Streak and Earnings Consistency per
        ticker and period; NaN where the change is unknown.
    """
    # On every calendar period, so that the streak and the window do not run over a period
    # that is not reported.
    reported = earnings_per_share.columns
    change = _change(calendar_periods(earnings_per_share), lag)
    increased = (change > 0).astype(float).where(change.notna())

    streak = pd.DataFrame(np.nan, index=change.index, columns=change.columns)
    for ticker in change.index:
        count = 0.0
        for column in change.columns:
            value = increased.loc[ticker, column]
            if np.isnan(value):
                count = 0.0
                continue
            count = min(count + 1, longest_streak) if value else 0.0
            streak.loc[ticker, column] = count

    periods = window * lag
    rolling_change = change.T.rolling(periods, min_periods=periods).mean().T
    rolling_size = change.abs().T.rolling(periods, min_periods=periods).mean().T

    return {
        "Earnings Increase Streak": streak.reindex(columns=reported),
        "Earnings Consistency": (
            rolling_change / rolling_size.where(rolling_size > 0)
        ).reindex(columns=reported),
    }
