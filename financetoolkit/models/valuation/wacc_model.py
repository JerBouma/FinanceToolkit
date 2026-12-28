"""Weighted Average Cost of Capital Module"""

__docformat__ = "google"


import numpy as np
import pandas as pd

from financetoolkit.models.helpers import broadcast_scalar, least_squares_coefficients
from financetoolkit.performance import performance_model
from financetoolkit.ratios import profitability_model, valuation_model
from financetoolkit.utilities.dataframe_model import concat_frames
from financetoolkit.utilities.logger_model import get_logger

logger = get_logger()


def get_cost_of_equity(
    risk_free_rate: pd.Series,
    beta: pd.Series | pd.DataFrame,
    benchmark_returns: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    The cost of equity represents the return required by investors (shareholders) for
    holding shares of a company's common stock.

    It is a key component of the Weighted Average Cost of Capital (WACC) and is used to
    discount future cash flows in financial analysis. There are several methods to calculate
    the cost of equity, but one common approach is to use the Capital Asset Pricing Model
    (CAPM).

    The formula is as follows, with Re the cost of equity, Rf the risk-free rate, beta the
    beta and Rm the market return:

        - Re = Rf + beta * (Rm - Rf)

    Args:
        risk_free_rate (float or pd.Series): The risk-free rate is the rate of return of a
        hypothetical investment with no risk of financial loss.
        beta (pd.Series | pd.DataFrame): Beta is a measure of the volatility, or systematic risk,
        of a security or portfolio compared to the market as a whole.
        benchmark_returns (float, pd.Series or pd.DataFrame): The expected market return, e.g.
        that of a chosen benchmark such as the S&P 500, or one column per company.

    Returns:
        pd.Series | pd.DataFrame: The Cost of Equity, shaped like `beta`.
    """
    cost_of_equity = performance_model.get_capital_asset_pricing_model(
        risk_free_rate=risk_free_rate, beta=beta, benchmark_returns=benchmark_returns
    )

    return cost_of_equity


def get_cost_of_debt(
    interest_expense: pd.Series,
    total_debt: pd.Series,
) -> pd.DataFrame:
    """
    The cost of debt shows the interest rate a company pays on its debt.

    The debt includes bonds, loans, or other forms of borrowed capital. It's a crucial
    component of the Weighted Average Cost of Capital (WACC) and is used in various
    financial analyses. Calculating the cost of debt is relatively straightforward.

    The formula is as follows, with Rd the cost of debt:

        - Rd = Annual Interest Expense / Total Debt

    An interest expense of 0 next to outstanding debt is not a cost of debt of 0%: the
    financial statements of some companies, such as those with the interest included in
    another line item, report no interest expense although the debt carries interest. The cost
    of debt of such a period is unknown, so it is returned as NaN.

    Args:
        interest_expense (float or pd.Series): Interest expense of the company.
        total_debt (float or pd.Series): Total debt of the company.

    Returns:
        pd.DataFrame: A DataFrame containing Cost of Debt, NaN where there is debt but no
            interest expense.
    """
    # A reported interest expense of 0 against outstanding debt means the interest is not reported (or reported elsewhere), not that the debt is free. Without debt the ratio is 0 / 0 either way, which the WACC treats as debt-free.  # noqa: E501
    if isinstance(interest_expense, pd.Series | pd.DataFrame):
        return interest_expense.where(interest_expense != 0) / total_debt

    return np.nan if interest_expense == 0 else interest_expense / total_debt


def get_corporate_tax_rate(
    income_tax_expense: pd.Series | pd.DataFrame | float,
    income_before_tax: pd.Series | pd.DataFrame | float,
) -> pd.Series | pd.DataFrame | float:
    """
    The Corporate Tax Rate is the effective tax rate (Income Tax Expense / Income Before
    Tax) kept within 0 and 1, and set to 0 for a period without a pre-tax profit.

    It is the tax rate the Weighted Average Cost of Capital applies to the tax shield on
    debt and the rate the Net Operating Profit After Taxes (Economic Value Added, Free Cash
    Flow to Firm and the Intrinsic Valuation built on it) taxes EBIT with, so that these
    models share one tax rate.

    The formula is as follows:

        - Corporate Tax Rate = min(max(Income Tax Expense / Income Before Tax, 0), 1) if Income Before Tax > 0
        - Corporate Tax Rate = 0 if Income Before Tax <= 0

    Args:
        income_tax_expense (float, pd.Series or pd.DataFrame): Income tax expense of the company.
        income_before_tax (float, pd.Series or pd.DataFrame): Income before taxes of the company.

    Returns:
        float, pd.Series or pd.DataFrame: The Corporate Tax Rate as a decimal.

    Notes:
    - A tax benefit on a profit gives an effective rate below 0, which would turn the tax shield on
    debt into a tax penalty and raise NOPAT above EBIT; a rate above 1 would shield more than the
    interest itself and turn NOPAT negative on a positive EBIT. The rate is therefore kept within
    0 and 1.
    - Without a pre-tax profit there is no taxable income, so no tax is due on the operating
    profit nor shielded by the interest (Damodaran, Investment Valuation). The rate is 0 rather
    than the undefined or sign-flipped ratio of a tax benefit to a loss.
    """
    if np.isscalar(income_before_tax) and not np.isscalar(income_tax_expense):
        income_before_tax = broadcast_scalar(income_before_tax, income_tax_expense)

    # Clip the effective tax rate to [0, 1]: a negative rate (a tax benefit on a profit) or a rate above 1 (tax above the profit) is not a marginal rate a tax shield or NOPAT can use.  # noqa: E501
    corporate_tax_rate = np.clip(
        profitability_model.get_effective_tax_rate(
            income_tax_expense, income_before_tax
        ),
        0,
        1,
    )

    # Without a pre-tax profit there is no taxable income, so the rate is 0 (Damodaran) rather than the ratio of a tax benefit to a loss.  # noqa: E501
    if isinstance(corporate_tax_rate, pd.Series | pd.DataFrame):
        corporate_tax_rate = corporate_tax_rate.mask(income_before_tax <= 0, 0)
    elif income_before_tax <= 0:
        corporate_tax_rate = 0.0

    return corporate_tax_rate


def get_weighted_average_cost_of_capital(
    share_price: float | pd.Series,
    total_shares_outstanding: float | pd.Series,
    interest_expense: float | pd.Series,
    total_debt: float | pd.Series,
    risk_free_rate: float | pd.Series,
    beta: float | pd.Series | pd.DataFrame,
    benchmark_returns: float | pd.Series | pd.DataFrame,
    income_tax_expense: float | pd.Series,
    income_before_tax: float | pd.Series,
    market_value_debt: float | pd.Series | pd.DataFrame | None = None,
    cost_of_debt: float | pd.Series | pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    The Weighted Average Cost of Capital (WACC) is a financial metric used to estimate the
    cost of capital for a company.

    It represents the average rate of return a company must pay to its investors for using
    their capital. WACC takes into account the cost of both equity and debt, weighted by
    their respective proportions in the company's capital structure.

    The formula is as follows:

        - WACC = (Market Value of Equity / Total Market Value) * Cost of Equity +
          (Market Value of Debt / Total Market Value) * Cost of Debt * (1 - Corporate Tax Rate)

    Args:
        share_price (float or pd.Series): The price of a single share of a company's stock.
        total_shares_outstanding (float or pd.Series): The total number of shares of a company's stock.
        interest_expense (float or pd.Series): Interest expense of the company.
        total_debt (float or pd.Series): Total debt of the company.
        risk_free_rate (float or pd.Series): The risk-free rate is the rate of return of a
        hypothetical investment with no risk of financial loss.
        beta (pd.Series | pd.DataFrame): Beta is a measure of the volatility, or systematic risk,
        of a security or portfolio compared to the market as a whole.
        benchmark_returns (float, pd.Series or pd.DataFrame): The expected market return, e.g.
        that of a chosen benchmark such as the S&P 500, or one column per company.
        income_tax_expense (float or pd.Series): Income tax expense of the company.
        income_before_tax (float or pd.Series): Income before taxes of the company.
        market_value_debt (float | pd.Series | pd.DataFrame | None, optional): The market value of the debt
            (see get_market_value_of_debt). Defaults to None, which is the total debt.
        cost_of_debt (float | pd.Series | pd.DataFrame | None, optional): The pre-tax cost of debt, such as
            the risk free rate plus the default spread of the company's rating. Defaults to None, which is
            the interest expense over the total debt.

    Returns:
        pd.DataFrame: A DataFrame containing the Weighted Average Cost of Capital and the components
        it is built from (Market Value Equity, Market Value Debt, Cost of Equity, Cost of Debt and
        the Corporate Tax Rate). All-scalar inputs return one period in column 0.

    Notes:
    - The market value of equity is calculated as the share price multiplied by the total shares outstanding.
    - The market value of debt is the total debt unless it is given. This is a simplification, as the market value
    of debt is the present value of all future cash flows of the debt (see `get_market_value_of_debt`).
    - The cost of equity is calculated using the Capital Asset Pricing Model (CAPM).
    - The cost of debt is calculated as the interest expense divided by the total debt at the end of
    the period. Debt that is raised or repaid during the period makes this differ from the rate on the
    average debt outstanding.
    - A period with debt but an interest expense of 0 has an unknown cost of debt (see
    `get_cost_of_debt`), so its Cost of Debt and Weighted Average Cost of Capital are NaN rather
    than a WACC that treats the debt as free. Without any debt the WACC is the cost of equity.
    - The corporate tax rate is calculated as the income tax expense divided by the income before taxes,
    kept within 0 and 1, and 0 when there is no pre-tax profit (no taxable income for the interest to
    shield).
    """
    inputs = (
        share_price,
        total_shares_outstanding,
        interest_expense,
        total_debt,
        risk_free_rate,
        beta,
        benchmark_returns,
        income_tax_expense,
        income_before_tax,
    )
    if all(np.isscalar(value) for value in inputs):
        # Reuse the labelled path, including its debt-free and tax-rate handling.
        return get_weighted_average_cost_of_capital(
            *(pd.Series([value]) for value in inputs),
            market_value_debt=(
                None if market_value_debt is None else pd.Series([market_value_debt])
            ),
            cost_of_debt=None if cost_of_debt is None else pd.Series([cost_of_debt]),
        )

    cost_of_equity = get_cost_of_equity(risk_free_rate, beta, benchmark_returns)
    if not np.isscalar(cost_of_equity):
        cost_of_equity = cost_of_equity.T
    market_value_debt = total_debt if market_value_debt is None else market_value_debt

    # Every constant takes the labels of the companies and periods here, once, so what follows
    # works the same whichever inputs are a single number.
    company_inputs = (
        share_price,
        total_shares_outstanding,
        interest_expense,
        total_debt,
        income_tax_expense,
        income_before_tax,
        market_value_debt,
        cost_of_debt,
    )
    labelled = [
        value
        for value in (*company_inputs, cost_of_equity)
        if isinstance(value, pd.Series | pd.DataFrame)
    ]
    reference = next(
        (value for value in labelled if isinstance(value, pd.DataFrame)), labelled[0]
    )
    (
        share_price,
        total_shares_outstanding,
        interest_expense,
        total_debt,
        income_tax_expense,
        income_before_tax,
        market_value_debt,
        cost_of_debt,
    ) = (
        (
            broadcast_scalar(value, reference)
            if value is not None and np.isscalar(value)
            else value
        )
        for value in company_inputs
    )
    if np.isscalar(cost_of_equity) or (
        isinstance(reference, pd.DataFrame) and isinstance(cost_of_equity, pd.Series)
    ):
        # A cost of equity without companies (one beta) holds for each of them.
        cost_of_equity = broadcast_scalar(1.0, reference) * cost_of_equity

    # Calculate the Market Value of Equity
    market_value_equity = valuation_model.get_market_cap(
        share_price, total_shares_outstanding
    )

    # Calculate the Total Market Value
    market_value_total = market_value_equity + market_value_debt

    # Calculate Equity and Debt weights
    equity_weight = market_value_equity / market_value_total
    debt_weight = market_value_debt / market_value_total

    # Calculate the Cost of Debt
    if cost_of_debt is None:
        cost_of_debt = get_cost_of_debt(interest_expense, total_debt)

    # If the cost of debt is infinite, change it to 0; note that a negative infinity is just as possible as a positive one (a net interest income against zero debt) and must be caught too, which a membership test against np.inf alone would miss  # noqa: E501
    if np.isinf(cost_of_debt.to_numpy()).any():
        logger.info(
            "Please note that the Cost of Debt contains Inf. This is due to Total Debt being 0, "
            "therefore Cost of Debt is adjusted to 0 for those periods."
        )
        cost_of_debt = cost_of_debt.replace([np.inf, -np.inf], 0)

    # Calculate the Corporate Tax Rate, kept within 0 and 1 and 0 without a pre-tax profit (see get_corporate_tax_rate).  # noqa: E501
    corporate_tax_rate = get_corporate_tax_rate(income_tax_expense, income_before_tax)

    # Without debt there is no cost of debt (0 / 0 interest over debt) and the debt
    # carries no weight, so the WACC is the cost of equity rather than missing.
    # A period the balance sheet lacks compares as missing, not as debt-free.
    without_debt = (market_value_debt == 0).astype(bool)
    if isinstance(cost_of_debt, pd.DataFrame | pd.Series):
        without_debt = (
            without_debt.reindex_like(cost_of_debt).fillna(False).astype(bool)
        )
    cost_of_debt = cost_of_debt.mask(without_debt & cost_of_debt.isna(), 0)
    after_tax_cost_of_debt = (
        debt_weight * cost_of_debt * (1 - corporate_tax_rate)
    ).mask(without_debt, 0)

    # Calculate the Weighted Average Cost of Capital
    weighted_average_cost_of_capital = (
        equity_weight * cost_of_equity + after_tax_cost_of_debt
    )

    # Create a dictionary with the WACC components
    components = {
        "Market Value Equity": market_value_equity,
        "Market Value Debt": market_value_debt,
        "Cost of Equity": cost_of_equity,
        "Cost of Debt": cost_of_debt,
        "Corporate Tax Rate": corporate_tax_rate,
        "Weighted Average Cost of Capital": weighted_average_cost_of_capital,
    }

    if isinstance(market_value_equity, pd.DataFrame):
        return (
            concat_frames(components)
            .swaplevel(1, 0)
            .sort_index(level=0, sort_remaining=False)
        )

    return pd.DataFrame.from_dict(components, orient="index")


def get_unlevered_beta(
    levered_beta: float | pd.Series | pd.DataFrame,
    debt_to_equity: float | pd.Series | pd.DataFrame,
    tax_rate: float | pd.Series | pd.DataFrame,
    method: str = "hamada",
    debt_beta: float | pd.Series | pd.DataFrame = 0.0,
    cost_of_debt: float | pd.Series | pd.DataFrame | None = None,
) -> float | pd.Series | pd.DataFrame:
    """
    The unlevered (asset) beta: the beta the equity would have without debt, the business risk
    of the company apart from its financial leverage, under the debt policy each method assumes.

    The formulas are as follows, with $$D / E$$ the debt over the equity, T the tax rate, $$beta_L$$
    the levered beta, $$beta_D$$ the beta of the debt and $$k_d$$ the cost of debt:

        - Hamada Beta = (beta_L + beta_D * (1 - T) * D / E) / (1 + (1 - T) * D / E)
        - Harris Pringle Beta = (beta_L + beta_D * D / E) / (1 + D / E)
        - Miles Ezzell Beta = (beta_L + beta_D * x * D / E) / (1 + x * D / E)
        - x = 1 - T * k_d / (1 + k_d)

    Each line is the Unlevered Beta of one method. Hamada (1972) assumes a fixed amount of debt
    whose tax shields are as risky as the debt; with $$beta_D = 0$$ it is
    $$beta_L / (1 + (1 - T) * D / E)$$. Harris and Pringle (1985) keep the debt at a fixed share of the firm's value, so
    its tax shields are as risky as the assets; with $$beta_D = 0$$ this is the "practitioners'"
    $$beta_L / (1 + D / E)$$ of Fernandez (2004). Miles and Ezzell (1985) rebalance the debt once a
    year, so the tax shield of the coming year is as risky as the debt.

    Args:
        levered_beta (float | pd.Series | pd.DataFrame): The (regression) beta of the equity.
        debt_to_equity (float | pd.Series | pd.DataFrame): The debt over the equity, both at
            market values.
        tax_rate (float | pd.Series | pd.DataFrame): The marginal (or effective) tax rate.
        method (str, optional): "hamada", "harris_pringle" or "miles_ezzell". Defaults to
            "hamada".
        debt_beta (float | pd.Series | pd.DataFrame, optional): The beta of the debt. Defaults
            to 0, debt without market risk.
        cost_of_debt (float | pd.Series | pd.DataFrame | None, optional): The cost of debt,
            needed for "miles_ezzell". Defaults to None.

    Returns:
        float | pd.Series | pd.DataFrame: The unlevered beta.

    Raises:
        ValueError: When "miles_ezzell" has no cost of debt.

    References:
    - Hamada, R. S. (1972). "The Effect of the Firm's Capital Structure on the Systematic Risk
    of Common Stocks." The Journal of Finance, 27(2), 435-452.
    - Harris, R. S. and Pringle, J. J. (1985). "Risk-Adjusted Discount Rates: Extensions from
    the Average-Risk Case." Journal of Financial Research, 8(3), 237-244.
    - Miles, J. A. and Ezzell, J. R. (1985). "Reformulating Tax Shield Valuation: A Note." The
    Journal of Finance, 40(5), 1485-1492.
    - Fernandez, P. (2004). "The Value of Tax Shields Is NOT Equal to the Present Value of Tax
    Shields." Journal of Financial Economics, 73(1), 145-165.
    - Damodaran, A. (2012). "Investment Valuation." Wiley, 3rd edition, chapter 8.
    """
    if method == "hamada":
        weight = 1 - tax_rate
    elif method == "harris_pringle":
        weight = 1
    else:
        if cost_of_debt is None:
            raise ValueError("The Miles-Ezzell unlevered beta needs the cost of debt.")
        weight = 1 - tax_rate * cost_of_debt / (1 + cost_of_debt)

    return (levered_beta + debt_beta * weight * debt_to_equity) / (
        1 + weight * debt_to_equity
    )


def get_relevered_beta(
    unlevered_beta: float | pd.Series | pd.DataFrame,
    debt_to_equity: float | pd.Series | pd.DataFrame,
    tax_rate: float | pd.Series | pd.DataFrame,
) -> float | pd.Series | pd.DataFrame:
    """
    Relevers an unlevered (asset) beta at a debt-to-equity ratio (Hamada, 1972).

    An example is the unlevered beta of an industry at a company's own leverage, the
    bottom-up beta of Damodaran.

    The formula is as follows:

        - Levered Beta = Unlevered Beta * (1 + (1 - Tax Rate) * Debt / Equity)

    Args:
        unlevered_beta (float | pd.Series | pd.DataFrame): The unlevered beta.
        debt_to_equity (float | pd.Series | pd.DataFrame): The debt over the equity, both at
            market values.
        tax_rate (float | pd.Series | pd.DataFrame): The marginal (or effective) tax rate.

    Returns:
        float | pd.Series | pd.DataFrame: The levered beta.

    References:
    - Hamada, R. S. (1972). "The Effect of the Firm's Capital Structure on the Systematic Risk
    of Common Stocks." The Journal of Finance, 27(2), 435-452.
    - Damodaran, A. (2012). "Investment Valuation." Wiley, 3rd edition, chapter 8.
    """
    return unlevered_beta * (1 + (1 - tax_rate) * debt_to_equity)


def get_fama_french_cost_of_equity(
    excess_returns: pd.Series,
    factor_returns: pd.DataFrame,
    factor_premiums: pd.Series,
    risk_free_rate: float,
    min_observations: int = 24,
) -> pd.Series:
    """
    Calculate the cost of equity of the Fama and French (1993) three-factor model as Fama and
    French (1997) estimate it: the risk-free rate plus the stock's loadings on the market, size
    and value factors times the long-run premium of each factor.

    The loadings are the slopes of an ordinary least squares regression (with an intercept) of
    the stock's excess returns on the factor returns over the same periods.

    The formula is as follows:

        - R_i - R_f = alpha + beta_M * (R_M - R_f) + beta_SMB * SMB + beta_HML * HML + epsilon
        - Cost of Equity = Risk Free Rate + beta_M * lambda_M + beta_SMB * lambda_SMB + beta_HML * lambda_HML

    Where lambda is the yearly premium of each factor. The cost of equity is a yearly rate, in the
    compounding of the risk-free rate and the premiums given.

    See: Fama, E. F. and French, K. R. (1993). Common Risk Factors in the Returns on Stocks and
    Bonds. Journal of Financial Economics, 33(1), 3-56. Fama, E. F. and French, K. R. (1997).
    Industry Costs of Equity. Journal of Financial Economics, 43(2), 153-193.

    Args:
        excess_returns (pd.Series): The stock's returns minus the risk-free rate per period.
        factor_returns (pd.DataFrame): The factor returns per period, a column per factor, on
            the same index as the excess returns.
        factor_premiums (pd.Series): The yearly premium of each factor, indexed like the factor
            columns.
        risk_free_rate (float): The yearly risk-free rate.
        min_observations (int, optional): The fewest periods with every return to estimate on.
            Defaults to 24.

    Returns:
        pd.Series: The beta and the premium of every factor ("<factor> Beta", "<factor>
        Premium"), the Risk Free Rate and the Cost of Equity; the betas and the cost of equity
        are NaN with fewer than `min_observations` complete periods.
    """
    factors = list(factor_returns.columns)
    aligned = factor_returns.reindex(excess_returns.index)
    regressors = np.column_stack([np.ones(len(aligned)), aligned.to_numpy(dtype=float)])
    coefficients = least_squares_coefficients(
        excess_returns.to_numpy(dtype=float), regressors, min_observations
    )
    betas = pd.Series(coefficients[1:], index=factors)
    premiums = factor_premiums.reindex(factors).astype(float)

    result = {}
    for factor in factors:
        result[f"{factor} Beta"] = betas[factor]
    for factor in factors:
        result[f"{factor} Premium"] = premiums[factor]
    result["Risk Free Rate"] = risk_free_rate
    result["Cost of Equity"] = risk_free_rate + float(
        (betas * premiums).sum(min_count=len(factors))
    )

    return pd.Series(result, dtype=float)


def get_market_value_of_debt(
    interest_expense: float | pd.Series | pd.DataFrame,
    total_debt: float | pd.Series | pd.DataFrame,
    cost_of_debt: float | pd.Series | pd.DataFrame,
    maturity: float = 5.0,
) -> float | pd.Series | pd.DataFrame:
    """
    The market value of a company's debt, valued as one coupon bond: the interest as its
    coupon and the book debt as its face value, discounted at today's pre-tax cost of debt.

    Damodaran (2012, chapter 8) converts the book value of debt into a market value this way,
    as most debt is not traded. Debt taken on when rates were lower is worth less than its
    book value once rates have risen, which lowers its weight in the WACC.

    The formula is as follows:

        - Market Value of Debt = Interest Expense * (1 - (1 + k_d)^-T) / k_d + Total Debt /
          (1 + k_d)^T

    with $$k_d$$ the pre-tax cost of debt (annually compounded) and T the average maturity of the
    debt in years.

    Args:
        interest_expense (float | pd.Series | pd.DataFrame): The interest expense of a year.
        total_debt (float | pd.Series | pd.DataFrame): The book value of the debt.
        cost_of_debt (float | pd.Series | pd.DataFrame): The pre-tax cost of debt, a yearly rate.
        maturity (float, optional): The average maturity of the debt in years. Defaults to 5.0.

    Returns:
        float | pd.Series | pd.DataFrame: The market value of the debt; the book value where
        the cost of debt is not positive.

    References:
    - Damodaran, A. (2012). "Investment Valuation." Wiley, 3rd edition, chapter 8.
    """
    rate = (
        cost_of_debt.where(cost_of_debt > 0)
        if isinstance(cost_of_debt, pd.Series | pd.DataFrame)
        else (cost_of_debt if cost_of_debt > 0 else np.nan)
    )
    discount = (1 + rate) ** -maturity
    value = interest_expense * (1 - discount) / rate + total_debt * discount

    if isinstance(value, pd.Series | pd.DataFrame):
        return value.fillna(total_debt)

    return total_debt if np.isnan(value) else value


def get_optimal_capital_structure(
    ebit: float,
    market_value_equity: float,
    market_value_debt: float,
    levered_beta: float,
    tax_rate: float,
    risk_free_rate: float,
    equity_risk_premium: float,
    rating_table: pd.DataFrame,
    debt_ratios: list[float] | np.ndarray | None = None,
) -> pd.DataFrame:
    """
    The cost of capital at each debt ratio, and the debt ratio at which it is lowest: the
    optimal capital structure of Damodaran's cost of capital approach.

    Borrowing more replaces equity with cheaper, tax-deductible debt, but raises the beta of
    the equity and, as the interest coverage falls, the rating and the cost of the debt. At
    each debt ratio the firm value stays that of today and:

        - Unlevered Beta = Levered Beta / (1 + (1 - Tax Rate) * D / E) at today's debt and equity
        - Beta = Unlevered Beta * (1 + (1 - Tax Rate) * D / E) at the debt ratio
        - Cost of Equity = Risk Free Rate + Beta * Equity Risk Premium
        - Interest Expense = Debt * Pre-tax Cost of Debt, with the Pre-tax Cost of Debt the risk
          free rate plus the default spread of the rating of the Interest Coverage Ratio = EBIT /
          Interest Expense, found by iterating from the best rating until the rating holds
        - Tax Rate on the interest = Tax Rate * min(1, EBIT / Interest Expense), as interest above
          the EBIT has no income to shield
        - WACC = E / V * Cost of Equity + D / V * Pre-tax Cost of Debt * (1 - Tax Rate on the
          interest)

    Args:
        ebit (float): The operating income of a year.
        market_value_equity (float): The market value of the equity today.
        market_value_debt (float): The value of the debt today.
        levered_beta (float): The beta of the equity today.
        tax_rate (float): The tax rate.
        risk_free_rate (float): The risk free rate, a yearly rate.
        equity_risk_premium (float): The equity risk premium, a yearly rate.
        rating_table (pd.DataFrame): The synthetic rating table of one firm type, with the
            Lower and Upper bound of the interest coverage ratio, the Rating and the Default
            Spread per rating (see damodaran_model.get_synthetic_rating_table).
        debt_ratios (list[float] | np.ndarray | None, optional): The debt ratios, D / (D + E).
            Defaults to None, which is 0% to 90% in steps of 10%.

    Returns:
        pd.DataFrame: Per debt ratio (rows) the Beta, Cost of Equity, Interest Expense, Interest
        Coverage Ratio, Rating, Pre-tax Cost of Debt, Tax Rate, After-tax Cost of Debt and
        Weighted Average Cost of Capital, and whether it is the Optimal ratio (the lowest WACC).

    References:
    - Damodaran, A. (2014). "Applied Corporate Finance." Wiley, 4th edition, chapter 8.
    """
    ratios = np.round(np.arange(0, 1, 0.1), 2) if debt_ratios is None else debt_ratios
    table = rating_table.sort_values("Lower")
    best_spread = float(table["Default Spread"].min())
    firm_value = market_value_equity + market_value_debt
    unlevered_beta = levered_beta / (
        1 + (1 - tax_rate) * market_value_debt / market_value_equity
    )

    rows = {}
    for ratio in ratios:
        debt, equity = ratio * firm_value, (1 - ratio) * firm_value
        beta = unlevered_beta * (1 + (1 - tax_rate) * debt / equity)
        rating, spread = "", 0.0
        coverage = np.inf
        if debt > 0:
            spread = best_spread
            # The rating sets the interest, which sets the coverage and so the rating: from the best rating, until it holds.  # noqa: E501
            # A rating that flips between two neighbours ends on the last one, with its own spread.
            for _ in range(len(table)):
                coverage = ebit / (debt * (risk_free_rate + spread))
                bounded = float(
                    np.clip(coverage, table["Lower"].min(), table["Upper"].max())
                )
                match = table[table["Lower"] <= bounded].iloc[-1]
                rating, previous = str(match["Rating"]), spread
                spread = float(match["Default Spread"])
                if spread == previous:
                    break
            coverage = ebit / (debt * (risk_free_rate + spread))
        cost_of_debt = risk_free_rate + spread
        interest = debt * cost_of_debt
        shielded = (
            tax_rate * min(1.0, max(ebit, 0) / interest) if interest > 0 else tax_rate
        )
        after_tax = cost_of_debt * (1 - shielded)
        cost_of_equity = risk_free_rate + beta * equity_risk_premium
        rows[ratio] = {
            "Beta": beta,
            "Cost of Equity": cost_of_equity,
            "Interest Expense": interest,
            "Interest Coverage Ratio": coverage if debt > 0 else np.nan,
            "Rating": rating,
            "Pre-tax Cost of Debt": cost_of_debt if debt > 0 else np.nan,
            "Tax Rate": shielded,
            "After-tax Cost of Debt": after_tax if debt > 0 else np.nan,
            "Weighted Average Cost of Capital": (1 - ratio) * cost_of_equity
            + ratio * after_tax,
        }

    result = pd.DataFrame.from_dict(rows, orient="index")
    result.index.name = "Debt Ratio"
    wacc = result["Weighted Average Cost of Capital"]
    result["Optimal"] = wacc.notna() & (wacc == wacc.min())

    return result
