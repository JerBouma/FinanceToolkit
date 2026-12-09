"""Profitability Module"""

__docformat__ = "google"


import pandas as pd


def get_gross_margin(
    revenue: pd.Series | pd.DataFrame, cost_of_goods_sold: pd.Series | pd.DataFrame
) -> pd.Series | pd.DataFrame:
    """
    Calculate the gross margin, a profitability ratio that measures the percentage of
    revenue that exceeds the cost of goods sold.

    Args:
        revenue (float or pd.Series): Total revenue of the company.
        cost_of_goods_sold (float or pd.Series): Total cost of goods sold of the company.

    Returns:
        float | pd.Series: The gross margin percentage value.
    """
    return (revenue - cost_of_goods_sold) / revenue


def get_operating_margin(
    operating_income: pd.Series | pd.DataFrame, revenue: pd.Series | pd.DataFrame
) -> pd.Series | pd.DataFrame:
    """
    Calculate the operating margin, a profitability ratio that measures the percentage of
    revenue that remains after deducting operating expenses.

    Args:
        operating_income (float or pd.Series): Operating income of the company.
        revenue (float or pd.Series): Total revenue of the company.

    Returns:
        float | pd.Series: The operating margin percentage value.
    """
    return operating_income / revenue


def get_net_profit_margin(
    net_income: pd.Series | pd.DataFrame, revenue: pd.Series | pd.DataFrame
) -> pd.Series | pd.DataFrame:
    """
    Calculate the net profit margin, a profitability ratio that measures the percentage
    of profit a company earns per dollar of revenue.

    Args:
        net_income (float or pd.Series): Net income of the company.
        revenue (float or pd.Series): Revenue of the company.

    Returns:
        float | pd.Series: The net profit margin value as a percentage.
    """
    return net_income / revenue


def get_ebitda_margin(
    operating_income: pd.Series | pd.DataFrame,
    depreciation_and_amortization: pd.Series | pd.DataFrame,
    revenue: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the EBITDA margin, a profitability ratio that measures the percentage of revenue that remains as
    earnings before interest, taxes, depreciation and amortization (EBITDA).

    EBITDA margin approximates a company's core operating profitability before the
    effects of financing decisions (interest), tax jurisdictions, and non-cash
    accounting choices around fixed and intangible assets (depreciation and
    amortization). This makes it a commonly used metric to compare operating
    performance across companies with different capital structures, tax regimes, and
    depreciation policies.

    The formula is as follows:

    - EBITDA Margin = (Operating Income + Depreciation and Amortization) / Revenue

    Also known as: EBITDA-to-revenue ratio.

    Args:
        operating_income (float or pd.Series): Operating income of the company.
        depreciation_and_amortization (float or pd.Series): Depreciation and amortization of the company.
        revenue (float or pd.Series): Total revenue of the company.

    Returns:
        float | pd.Series: The EBITDA margin percentage value.
    """
    return (operating_income + depreciation_and_amortization) / revenue


def get_interest_burden_ratio(
    income_before_tax: pd.Series | pd.DataFrame,
    operating_income: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the interest burden ratio: the share of operating profit that is left after interest, the component of
    the five-step DuPont decomposition that isolates the drag of interest expense.

    It divides earnings before tax (EBT) by earnings before interest and taxes (EBIT,
    proxied by operating income), so it expresses the share of operating profit that
    survives interest expense. For a company with debt it sits between 0 and 1, where a
    value close to 1 means interest barely dents operating profit and a low value
    signals a heavy interest load. Values slightly above 1 occur when non-operating
    income (e.g. interest income) exceeds interest expense.

    It should not be confused with the interest coverage ratio, which divides operating
    profit by interest expense and is unbounded above.

    The formula is as follows:

    - Interest Burden Ratio = Income Before Tax / Operating Income

    Also known as: EBT to EBIT ratio.

    Args:
        income_before_tax (float or pd.Series): Income before tax of the company.
        operating_income (float or pd.Series): Operating income of the company.

    Returns:
        float | pd.Series: The Interest Burden Ratio
    """
    return income_before_tax / operating_income


def get_income_before_tax_profit_margin(
    income_before_tax: pd.Series | pd.DataFrame, revenue: pd.Series | pd.DataFrame
) -> pd.Series | pd.DataFrame:
    """
    Calculate the pretax profit margin: the share of revenue a company keeps as profit before paying taxes.

    Args:
        income_before_tax (float or pd.Series): Income before tax of the company.
        revenue (float or pd.Series): Revenue of the company.

    Returns:
        float | pd.Series: The Pretax Profit Margin value.
    """
    return income_before_tax / revenue


def get_effective_tax_rate(
    income_tax_expense: pd.Series | pd.DataFrame,
    income_before_tax: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the effective tax rate, a financial ratio that measures the percentage of pretax income
    that is paid as taxes.

    The rate is only meaningful for a positive income before tax: with a pre-tax loss the
    ratio of a tax charge (or benefit) to the loss flips sign. The Ratios module passes
    NaN for those periods; this function divides the inputs as given.

    Args:
        income_tax_expense (float or pd.Series): The income tax expense of the company.
        income_before_tax (float or pd.Series): The company's income before taxes.

    Returns:
        float | pd.Series: The effective tax rate value.
    """
    return income_tax_expense / income_before_tax


def get_return_on_assets(
    net_income: pd.Series | pd.DataFrame, average_total_assets: pd.Series | pd.DataFrame
) -> pd.Series | pd.DataFrame:
    """
    Calculate the return on assets (ROA), a profitability ratio that measures how
    efficiently a company uses its assets to generate profits.

    Args:
        net_income (float or pd.Series): Net income of the company.
        average_total_assets (float or pd.Series): Average total assets of the company.
            This is typically calculated as (beginning total assets + ending total assets) / 2.

    Returns:
        float | pd.Series: The ROA percentage value.
    """
    return net_income / average_total_assets


def get_cash_return_on_assets(
    operating_cash_flow: pd.Series | pd.DataFrame,
    average_total_assets: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the cash return on assets (Cash ROA), a profitability ratio that measures
    how efficiently a company uses its assets to generate operating cash flow.

    Unlike the return on assets, which uses accrual-based net income, the cash return
    on assets uses operating cash flow, making it less sensitive to non-cash accounting
    choices (e.g. depreciation method, revenue recognition timing, working capital
    accruals). Comparing cash ROA to ROA is a useful earnings-quality cross-check: a
    cash ROA that persistently trails ROA can indicate that reported profits are not
    being converted into cash.

    The formula is as follows:

    - Cash Return on Assets = Operating Cash Flow / Average Total Assets

    Also known as: cash ROA.

    Args:
        operating_cash_flow (float or pd.Series): Operating cash flow of the company.
        average_total_assets (float or pd.Series): Average total assets of the company.
            This is typically calculated as (beginning total assets + ending total assets) / 2.

    Returns:
        float | pd.Series: The cash return on assets percentage value.
    """
    return operating_cash_flow / average_total_assets


def get_return_on_equity(
    net_income: pd.Series | pd.DataFrame, average_total_equity: pd.Series | pd.DataFrame
) -> pd.Series | pd.DataFrame:
    """
    Calculate the return on equity (ROE), a profitability ratio that measures how
    efficiently a company generates profits using its shareholders' equity.

    Args:
        net_income (float or pd.Series): Net income of the company.
        average_total_equity (float or pd.Series): Average equity of the shareholders of the
            parent (Total Shareholder Equity, without minority interest), typically
            (beginning equity + ending equity) / 2.

    Returns:
        float | pd.Series: The ROE percentage value.
    """
    return net_income / average_total_equity


def get_return_on_invested_capital(
    operating_income: pd.Series | pd.DataFrame,
    income_tax_expense: pd.Series | pd.DataFrame,
    income_before_tax: pd.Series | pd.DataFrame,
    average_total_equity: pd.Series | pd.DataFrame,
    average_total_debt: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the return on invested capital, a financial ratio that measures the company's
    after-tax operating return on the capital invested in it, including both equity and debt.

    The numerator is the net operating profit after taxes (NOPAT): operating income (EBIT)
    taxed at the effective tax rate (Damodaran). Because EBIT is before interest, the
    return does not depend on how the capital is financed. The effective tax rate is
    Income Tax Expense / Income Before Tax, bounded to [0, 1]; with a pre-tax loss it is
    undefined and set to 0, so an operating loss is not offset by a tax credit. A missing
    tax expense or income before tax gives NaN.

    The formula is as follows:

    - Return on Invested Capital = Operating Income * (1 - Effective Tax Rate) / (Average Total Equity + Average Total
      Debt)

    Also known as: ROIC, return on capital (ROC).

    Args:
        operating_income (float or pd.Series): The company's operating income (EBIT).
        income_tax_expense (float or pd.Series): The company's income tax expense.
        income_before_tax (float or pd.Series): The company's income before taxes.
        average_total_equity (float or pd.Series): Average total equity of the company.
            This is typically calculated as (beginning total equity + ending total equity) / 2.
        average_total_debt (float or pd.Series): Average total debt of the company.
            This is typically calculated as (beginning total debt + ending total debt) / 2.

    Returns:
        float | pd.Series: The return on invested capital value.
    """
    # Only a pre-tax loss (or zero) sets the rate to 0; a missing tax expense or income before
    # tax stays NaN, so an unreported figure is not read as a tax-free year.
    effective_tax_rate = (
        income_tax_expense / income_before_tax.where(income_before_tax > 0)
    ).clip(lower=0, upper=1)
    effective_tax_rate = effective_tax_rate.mask(income_before_tax <= 0, 0)

    net_operating_profit_after_taxes = operating_income * (1 - effective_tax_rate)

    return net_operating_profit_after_taxes / (
        average_total_equity + average_total_debt
    )


def get_net_financial_obligations(
    total_debt: pd.Series | pd.DataFrame,
    preferred_stock: pd.Series | pd.DataFrame,
    cash_and_short_term_investments: pd.Series | pd.DataFrame,
    long_term_investments: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the net financial obligations (NFO) of Nissim and Penman (2001): the financial obligations minus the
    financial assets.

    A negative value means the company holds more financial assets than it owes (net financial assets).

    The financial obligations are the debt, including the lease obligations that the Total
    Debt of the statements holds, and the preferred stock, which Nissim and Penman count as
    a financial claim rather than common equity. The financial assets are the cash, the
    short term investments and the long term investments, as Nissim and Penman treat the
    marketable securities as financial.

    The formula is as follows:

    - Net Financial Obligations = Total Debt + Preferred Stock -
      Cash and Short Term Investments - Long Term Investments

    Also known as: NFO, net debt (Nissim-Penman).

    Args:
        total_debt (float or pd.Series): The short and long term debt and lease obligations.
        preferred_stock (float or pd.Series): The preferred stock.
        cash_and_short_term_investments (float or pd.Series): The cash and cash equivalents
            plus the short term investments.
        long_term_investments (float or pd.Series): The long term investments.

    Returns:
        float | pd.Series: The net financial obligations.
    """
    return (
        total_debt
        + preferred_stock
        - cash_and_short_term_investments
        - long_term_investments
    )


def get_net_financial_expense(
    interest_expense: pd.Series | pd.DataFrame,
    interest_income: pd.Series | pd.DataFrame,
    income_tax_expense: pd.Series | pd.DataFrame,
    income_before_tax: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the net financial expense (NFE) of Nissim and Penman (2001): the interest
    expense minus the interest income, after the tax the interest saves.

    Nissim and Penman tax the net interest at the marginal statutory rate; here it is taxed
    at the effective tax rate, Income Tax Expense / Income Before Tax bounded to [0, 1] and
    set to 0 for a period with a pre-tax loss, the same rate as the net operating profit
    after taxes of the return on invested capital. A negative value is net financial income.

    The formula is as follows:

    - Net Financial Expense = (Interest Expense - Interest Income) * (1 - Effective Tax Rate)

    Also known as: NFE, after-tax net interest expense.

    Args:
        interest_expense (float or pd.Series): The interest expense.
        interest_income (float or pd.Series): The interest income.
        income_tax_expense (float or pd.Series): The income tax expense.
        income_before_tax (float or pd.Series): The income before taxes.

    Returns:
        float | pd.Series: The net financial expense.
    """
    # As in the return on invested capital: only a pre-tax loss (or zero) sets the rate to 0,
    # a missing tax expense or income before tax stays NaN.
    effective_tax_rate = (
        income_tax_expense / income_before_tax.where(income_before_tax > 0)
    ).clip(lower=0, upper=1)
    effective_tax_rate = effective_tax_rate.mask(income_before_tax <= 0, 0)

    return (interest_expense - interest_income) * (1 - effective_tax_rate)


def get_return_on_net_operating_assets(
    net_income: pd.Series | pd.DataFrame,
    net_financial_expense: pd.Series | pd.DataFrame,
    average_net_financial_obligations: pd.Series | pd.DataFrame,
    average_common_equity: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the return on net operating assets (RNOA) of Nissim and Penman (2001): the
    operating income after tax over the average net operating assets.

    The operating income after tax is the net income with the net financial expense added
    back, so everything that is not financing (including other income and one-off items)
    counts as operating, as in Nissim and Penman. The net operating assets are the net
    financial obligations plus the common equity, which by the balance sheet identity equal
    the operating assets minus the operating liabilities (less the minority interest, see
    `get_nissim_penman_decomposition`).

    The formula is as follows:

    - Return on Net Operating Assets = (Net Income + Net Financial Expense) /
      (Average Net Financial Obligations + Average Common Equity)

    Also known as: RNOA, return on operating assets.

    Args:
        net_income (float or pd.Series): The net income attributable to the shareholders.
        net_financial_expense (float or pd.Series): The after-tax net interest expense.
        average_net_financial_obligations (float or pd.Series): The average net financial
            obligations.
        average_common_equity (float or pd.Series): The average common equity.

    Returns:
        float | pd.Series: The return on net operating assets.
    """
    return (net_income + net_financial_expense) / (
        average_net_financial_obligations + average_common_equity
    )


def get_net_borrowing_cost(
    net_financial_expense: pd.Series | pd.DataFrame,
    average_net_financial_obligations: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the net borrowing cost (NBC) of Nissim and Penman (2001): the after-tax net interest expense over the
    average net financial obligations.

    With net financial assets (negative obligations) and net interest income, both are negative and the ratio is the
    after-tax return on the net financial assets. With net financial assets and a net interest expense (or net
    obligations and net interest income) the signs differ and the ratio is negative.

    The formula is as follows:

    - Net Borrowing Cost = Net Financial Expense / Average Net Financial Obligations

    Also known as: NBC, after-tax cost of net debt.

    Args:
        net_financial_expense (float or pd.Series): The after-tax net interest expense.
        average_net_financial_obligations (float or pd.Series): The average net financial
            obligations.

    Returns:
        float | pd.Series: The net borrowing cost.
    """
    return net_financial_expense / average_net_financial_obligations


def get_pre_tax_cost_of_borrowing(
    interest_expense: pd.Series | pd.DataFrame,
    average_total_debt: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the pre-tax cost of borrowing: the interest expense over the average debt, the
    interest rate a company pays on its debt before the tax deduction.

    The formula is as follows:

        Pre-tax Cost of Borrowing = Interest Expense / Average Total Debt

    Also known as: effective interest rate, average cost of debt, pre-tax interest rate.

    Args:
        interest_expense (float or pd.Series): The interest expense.
        average_total_debt (float or pd.Series): The average total debt.

    Returns:
        float | pd.Series: The pre-tax cost of borrowing, NaN where the average debt is not
        positive.
    """
    return interest_expense / average_total_debt.where(average_total_debt > 0)


def get_financial_leverage(
    average_net_financial_obligations: pd.Series | pd.DataFrame,
    average_common_equity: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the financial leverage (FLEV) of Nissim and Penman (2001): the average net financial obligations over
    the average common equity.

    It is negative for a company with net financial assets.

    The formula is as follows:

    - Financial Leverage = Average Net Financial Obligations / Average Common Equity

    Also known as: FLEV, net financial leverage.

    Args:
        average_net_financial_obligations (float or pd.Series): The average net financial
            obligations.
        average_common_equity (float or pd.Series): The average common equity.

    Returns:
        float | pd.Series: The financial leverage.
    """
    return average_net_financial_obligations / average_common_equity


def get_income_quality_ratio(
    cash_flow_from_operating_activities: pd.Series | pd.DataFrame,
    net_income: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the income quality ratio: the cash flow from operations against the net income, how much of the reported
    profit comes in as cash.

    Args:
        cash_flow_from_operating_activities (float or pd.Series): Cash flow from operating activities
            of the company.
        net_income (float or pd.Series): Net income of the company.

    Returns:
        float | pd.Series: The income quality ratio.
    """
    return cash_flow_from_operating_activities / net_income


def get_return_on_tangible_assets(
    net_income: pd.Series | pd.DataFrame,
    average_total_assets: pd.Series | pd.DataFrame,
    average_goodwill_and_intangible_assets: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the return on tangible assets, which measures the amount of profit generated relative to a company's
    tangible assets: total assets minus goodwill and other intangible assets.

    Liabilities are not deducted, so the ratio measures the return on the whole tangible
    asset base, however it is financed, and stays comparable between companies with
    different leverage. `get_tangible_asset_value` in the valuation module makes the same
    deduction of goodwill and intangible assets but also deducts the liabilities.

    The formula is as follows:

    - Return on Tangible Assets = Net Income / (Average Total Assets -
      Average Goodwill and Intangible Assets)

    Args:
        net_income (float or pd.Series): The net income of the company.
        average_total_assets (float or pd.Series): Average total assets of the company.
            This is typically calculated as (beginning total assets + ending total assets) / 2.
        average_goodwill_and_intangible_assets (float or pd.Series): Average goodwill and
            other intangible assets of the company.

    Returns:
        float | pd.Series: The return on tangible assets value.
    """
    average_tangible_assets = (
        average_total_assets - average_goodwill_and_intangible_assets
    )

    return net_income / average_tangible_assets


def get_return_on_capital_employed(
    operating_income: pd.Series | pd.DataFrame,
    total_assets: pd.Series | pd.DataFrame,
    total_current_liabilities: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the return on capital employed (ROCE), a profitability ratio that measures
    the amount of return a company generates from the capital it has invested in the business.

    The formula is as follows:

    - Return on Capital Employed = EBIT / (Total Assets - Total Current Liabilities)

    Operating income is used as EBIT, so non-operating income and expenses do not enter
    the return.

    Args:
        operating_income (float or pd.Series): Operating income (EBIT) of the company.
        total_assets (float or pd.Series): Total assets of the company.
        total_current_liabilities (float or pd.Series): Total current liabilities of the company.

    Returns:
        float | pd.Series: The ROCE value.
    """
    return operating_income / (total_assets - total_current_liabilities)


def get_free_cash_flow_operating_cash_flow_ratio(
    free_cash_flow: pd.Series | pd.DataFrame,
    operating_cash_flow: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the free cash flow to operating cash flow ratio, a profitability ratio that measures the amount of free
    cash flow a company generates for every dollar of operating cash flow.

    Args:
        free_cash_flow (float or pd.Series): Free cash flow of the company.
        operating_cash_flow (float or pd.Series): Operating cash flow of the company.

    Returns:
        float | pd.Series: The free cash flow to operating cash flow ratio value.
    """
    return free_cash_flow / operating_cash_flow


def get_free_cash_flow_margin(
    free_cash_flow: pd.Series | pd.DataFrame, revenue: pd.Series | pd.DataFrame
) -> pd.Series | pd.DataFrame:
    """
    Calculate the free cash flow margin, a profitability ratio that measures the
    percentage of revenue that is converted into free cash flow.

    Unlike the net profit margin, which can be distorted by non-cash accounting items
    (e.g. depreciation, stock-based compensation, deferred taxes) and by working
    capital timing, the free cash flow margin reflects the cash a company actually
    generates, after capital expenditures, for every dollar of revenue. A persistently
    low or declining free cash flow margin relative to the net profit margin can be a
    quality-of-earnings warning sign.

    The formula is as follows:

    - Free Cash Flow Margin = Free Cash Flow / Revenue

    Args:
        free_cash_flow (float or pd.Series): Free cash flow of the company.
        revenue (float or pd.Series): Total revenue of the company.

    Returns:
        float | pd.Series: The free cash flow margin percentage value.
    """
    return free_cash_flow / revenue


def get_tax_burden_ratio(
    net_income: pd.Series | pd.DataFrame, income_before_tax: pd.Series | pd.DataFrame
) -> pd.Series | pd.DataFrame:
    """
    Calculate the tax burden ratio, which is the ratio of a company's net income to its income before tax, indicating
    how much of a company's income is retained after taxes.

    Args:
        net_income (float or pd.Series): Net income of the company.
        income_before_tax (float or pd.Series): Income before tax of the company.

    Returns:
        float | pd.Series: The tax burden ratio value.
    """
    return net_income / income_before_tax


def get_cash_tax_rate(
    income_taxes_paid: pd.Series | pd.DataFrame,
    income_before_tax: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the cash tax rate, which measures the percentage of pretax income that is actually paid out in cash
    taxes, as opposed to the accrual-based effective tax rate.

    As for the effective tax rate, the rate is only meaningful for a positive income before
    tax. The Ratios module passes NaN for periods with a pre-tax loss; this function divides
    the inputs as given.

    Args:
        income_taxes_paid (float or pd.Series): Income taxes paid by the company, as
            reported in the Cash Flow Statement.
        income_before_tax (float or pd.Series): The company's income before taxes.

    Returns:
        float | pd.Series: The cash tax rate value.
    """
    return income_taxes_paid / income_before_tax


def get_tax_rate_divergence(
    cash_tax_rate: pd.Series | pd.DataFrame,
    effective_tax_rate: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the tax rate divergence, which measures the difference between the cash
    tax rate and the accrual-based effective tax rate.

    A persistently positive divergence indicates the company is paying more in cash
    taxes than it is recognizing as tax expense (e.g. due to the reversal of deferred
    tax liabilities), while a persistently negative divergence indicates the opposite
    and can be a quality-of-earnings red flag if it stems from aggressive tax
    deferral rather than timing differences.

    Args:
        cash_tax_rate (float or pd.Series): The cash tax rate of the company.
        effective_tax_rate (float or pd.Series): The effective (accrual-based) tax rate
            of the company.

    Returns:
        float | pd.Series: The tax rate divergence value.
    """
    return cash_tax_rate - effective_tax_rate


def get_gross_profitability(
    revenue: pd.Series | pd.DataFrame,
    cost_of_goods_sold: pd.Series | pd.DataFrame,
    total_assets: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the gross profitability of Novy-Marx (2013): the gross profit a company earns on its assets.

    Gross profit is the cleanest accounting measure of economic profitability, as everything below it (selling,
    research and administrative expenses, interest, taxes) is partly investment or financing, and it predicts returns
    as well as book-to-market does.

    The formula is as follows:

    - Gross Profitability = (Revenue - Cost of Goods Sold) / Total Assets

    The paper takes the total assets at the end of the fiscal year, the same date as
    the gross profit, so the assets are given as a point in time and not averaged.

    Also known as: GP/A, gross profits to assets.

    Args:
        revenue (float or pd.Series): Total revenue of the company.
        cost_of_goods_sold (float or pd.Series): Total cost of goods sold of the company.
        total_assets (float or pd.Series): Total assets at the end of the period.

    Returns:
        float | pd.Series: The gross profitability value.
    """
    return (revenue - cost_of_goods_sold) / total_assets


def get_operating_profitability(
    revenue: pd.Series | pd.DataFrame,
    cost_of_goods_sold: pd.Series | pd.DataFrame,
    selling_general_and_administrative_expenses: pd.Series | pd.DataFrame,
    research_and_development_expenses: pd.Series | pd.DataFrame,
    interest_expense: pd.Series | pd.DataFrame,
    total_shareholder_equity: pd.Series | pd.DataFrame,
    deferred_tax_liabilities: pd.Series | pd.DataFrame,
    preferred_stock: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the operating profitability of Fama and French (2015): the operating profit after interest a company
    earns on its book equity, the measure behind their RMW (robust minus weak) factor.

    SGA Expenses and RD Expenses are the selling, general and administrative expenses and the research and
    development expenses.

    The formula is as follows:

    - Operating Profitability = (Revenue - Cost of Goods Sold - SGA Expenses - RD Expenses - Interest Expense) /
      Book Equity
    - Book Equity = Total Shareholder Equity + Deferred Tax Liabilities - Preferred Stock

    The selling, general and administrative expenses of Compustat (XSGA), which Fama
    and French use, include research and development, while the statements here report
    research and development separately, so both are deducted. Book equity follows
    Fama and French: the stockholders' equity (without minority interest) plus the
    balance sheet deferred taxes, minus the preferred stock, at the end of the fiscal
    year (a point in time, not averaged). A company with a book equity of zero or less
    is left out by Fama and French and has no value (NaN).

    Also known as: OP, RMW profitability, Fama-French profitability.

    Args:
        revenue (float or pd.Series): Total revenue of the company.
        cost_of_goods_sold (float or pd.Series): Total cost of goods sold of the company.
        selling_general_and_administrative_expenses (float or pd.Series): Selling,
            general and administrative expenses, without research and development.
        research_and_development_expenses (float or pd.Series): Research and development
            expenses.
        interest_expense (float or pd.Series): Interest expense of the company.
        total_shareholder_equity (float or pd.Series): Stockholders' equity without
            minority interest, at the end of the period.
        deferred_tax_liabilities (float or pd.Series): Balance sheet deferred tax
            liabilities, at the end of the period.
        preferred_stock (float or pd.Series): Preferred stock, at the end of the period.

    Returns:
        float | pd.Series: The operating profitability value.
    """
    book_equity = total_shareholder_equity + deferred_tax_liabilities - preferred_stock

    operating_profit = (
        revenue
        - cost_of_goods_sold
        - selling_general_and_administrative_expenses
        - research_and_development_expenses
        - interest_expense
    )

    return operating_profit / book_equity.where(book_equity > 0)


def get_cash_based_operating_profitability(
    revenue: pd.Series | pd.DataFrame,
    cost_of_goods_sold: pd.Series | pd.DataFrame,
    selling_general_and_administrative_expenses: pd.Series | pd.DataFrame,
    change_in_receivables: pd.Series | pd.DataFrame,
    change_in_inventory: pd.Series | pd.DataFrame,
    change_in_prepaids: pd.Series | pd.DataFrame,
    change_in_deferred_revenue: pd.Series | pd.DataFrame,
    change_in_accounts_payable: pd.Series | pd.DataFrame,
    change_in_accrued_expenses: pd.Series | pd.DataFrame,
    beginning_total_assets: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the cash-based operating profitability of Ball, Gerakos, Linnainmaa and Nikolaev (2016): the operating
    profit a company receives in cash, with the working capital accruals taken out.

    It subsumes accruals in predicting returns and predicts them better than the measures that include accruals.

    The formula is as follows:

    - Cash Based Operating Profitability = (Revenue - Cost of Goods Sold - SGA Expenses - Delta Receivables -
      Delta Inventory - Delta Prepaids + Delta Deferred Revenue + Delta Accounts Payable + Delta Accrued Expenses) /
      Beginning Total Assets

    SGA Expenses are the selling, general and administrative expenses without research and development and Delta
    is the change of a balance. Research and development is not deducted, as the paper adds it back (XSGA - XRD in
    Compustat): it is an investment rather than an expense of the period. The changes
    are those of the balances over the window of the flows, and the total assets are
    those at the start of it (the end of the period before), as in Ball et al. (2016).

    Also known as: CbOP, cash operating profitability, cash-based profitability.

    Args:
        revenue (float or pd.Series): Total revenue of the company.
        cost_of_goods_sold (float or pd.Series): Total cost of goods sold of the company.
        selling_general_and_administrative_expenses (float or pd.Series): Selling,
            general and administrative expenses, without research and development.
        change_in_receivables (float or pd.Series): The change in the total receivables.
        change_in_inventory (float or pd.Series): The change in the inventory.
        change_in_prepaids (float or pd.Series): The change in the prepaid expenses.
        change_in_deferred_revenue (float or pd.Series): The change in the current and
            non-current deferred revenue.
        change_in_accounts_payable (float or pd.Series): The change in the accounts payable.
        change_in_accrued_expenses (float or pd.Series): The change in the accrued expenses.
        beginning_total_assets (float or pd.Series): Total assets at the start of the
            window of the flows.

    Returns:
        float | pd.Series: The cash-based operating profitability value.
    """
    operating_profit = (
        revenue - cost_of_goods_sold - selling_general_and_administrative_expenses
    )

    cash_based_operating_profit = (
        operating_profit
        - change_in_receivables
        - change_in_inventory
        - change_in_prepaids
        + change_in_deferred_revenue
        + change_in_accounts_payable
        + change_in_accrued_expenses
    )

    return cash_based_operating_profit / beginning_total_assets


def get_cash_return_on_invested_capital(
    free_cash_flow: pd.Series | pd.DataFrame,
    average_total_equity: pd.Series | pd.DataFrame,
    average_total_debt: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the cash return on invested capital (CROIC), the free cash flow a company
    generates on the capital invested in it by shareholders and lenders.

    The formula is as follows:

    - Cash Return on Invested Capital = Free Cash Flow / (Average Total Equity +
      Average Total Debt)

    The invested capital is the same as in the return on invested capital, so the two
    can be compared directly: a CROIC well below the ROIC means the operating profit is
    not turned into free cash flow.

    Also known as: CROIC, cash ROIC, free cash flow return on invested capital.

    Args:
        free_cash_flow (float or pd.Series): Free cash flow of the company.
        average_total_equity (float or pd.Series): Average total equity of the company.
        average_total_debt (float or pd.Series): Average total debt of the company.

    Returns:
        float | pd.Series: The cash return on invested capital value.
    """
    return free_cash_flow / (average_total_equity + average_total_debt)


def get_free_cash_flow_conversion(
    free_cash_flow: pd.Series | pd.DataFrame, net_income: pd.Series | pd.DataFrame
) -> pd.Series | pd.DataFrame:
    """
    Calculate the free cash flow conversion, the share of net income that turns into
    free cash flow.

    The formula is as follows:

    - Free Cash Flow Conversion = Free Cash Flow / Net Income

    With a loss the ratio has no meaning (it flips sign), so a net income of zero or
    less gives NaN.

    Also known as: FCF conversion, cash conversion ratio, FCF to net income.

    Args:
        free_cash_flow (float or pd.Series): Free cash flow of the company.
        net_income (float or pd.Series): Net income of the company.

    Returns:
        float | pd.Series: The free cash flow conversion value.
    """
    return free_cash_flow / net_income.where(net_income > 0)


def get_free_cash_flow_to_ebitda_ratio(
    free_cash_flow: pd.Series | pd.DataFrame,
    operating_income: pd.Series | pd.DataFrame,
    depreciation_and_amortization: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the free cash flow to EBITDA ratio, the share of EBITDA that remains as
    free cash flow after interest, taxes, working capital and capital expenditure.

    The formula is as follows:

    - Free Cash Flow to EBITDA = Free Cash Flow / (Operating Income + Depreciation
      and Amortization)

    A non-positive EBITDA gives NaN, as the ratio flips sign.

    Also known as: FCF/EBITDA, EBITDA cash conversion, cash conversion of EBITDA.

    Args:
        free_cash_flow (float or pd.Series): Free cash flow of the company.
        operating_income (float or pd.Series): Operating income (EBIT) of the company.
        depreciation_and_amortization (float or pd.Series): Depreciation and
            amortization of the company.

    Returns:
        float | pd.Series: The free cash flow to EBITDA value.
    """
    ebitda = operating_income + depreciation_and_amortization

    return free_cash_flow / ebitda.where(ebitda > 0)


def get_percent_accruals(
    net_income: pd.Series | pd.DataFrame,
    operating_cash_flow: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the percent accruals of Hafzalla, Lundholm and Van Winkle (2011): the accruals (the part of earnings not
    received in cash) relative to the size of the earnings rather than to total assets.

    It separates the companies whose earnings are mostly accruals, which go on to underperform, better than accruals
    scaled by total assets do.

    The formula is as follows:

    - Percent Accruals = (Net Income - Cash Flow from Operations) / abs(Net Income)

    A net income of zero gives NaN.

    Also known as: percent operating accruals, PctAcc, accruals to earnings.

    Args:
        net_income (float or pd.Series): Net income of the company.
        operating_cash_flow (float or pd.Series): Cash flow from operations of the company.

    Returns:
        float | pd.Series: The percent accruals value.
    """
    return (net_income - operating_cash_flow) / net_income.abs().where(net_income != 0)


def get_operating_return_on_assets(
    operating_income: pd.Series | pd.DataFrame,
    average_total_assets: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the operating return on assets, the operating income (before interest and
    taxes) against the average total assets.

    The formula is as follows:

    - Operating Return on Assets = Operating Income / Average Total Assets

    Args:
        operating_income (float or pd.Series): Operating income of the company.
        average_total_assets (float or pd.Series): Average total assets of the company.

    Returns:
        float | pd.Series: The operating return on assets.
    """
    return operating_income / average_total_assets


def get_continuing_operations_profit_margin(
    net_income_from_continuing_operations: pd.Series | pd.DataFrame,
    revenue: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the continuing operations profit margin, the net income from continuing
    operations (without the result of discontinued operations) as a share of revenue.

    The formula is as follows:

    - Continuing Operations Profit Margin = Net Income from Continuing Operations / Revenue

    Args:
        net_income_from_continuing_operations (float or pd.Series): Net income from
            continuing operations of the company.
        revenue (float or pd.Series): Revenue of the company.

    Returns:
        float | pd.Series: The continuing operations profit margin.
    """
    return net_income_from_continuing_operations / revenue


def get_cash_return_on_equity(
    operating_cash_flow: pd.Series | pd.DataFrame,
    average_total_equity: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the cash return on equity: the cash flow from operations a company earns per unit of shareholder
    equity.

    It is the cash flow counterpart of the return on equity in the cash flow ratios of
    the CFA Institute: a cash return on equity that persistently trails the return on
    equity shows profits that are not turned into cash.

    The formula is as follows:

    - Cash Return on Equity = Cash Flow from Operations / Average Total Equity

    Also known as: cash ROE, cash flow return on equity.

    Args:
        operating_cash_flow (float or pd.Series): Cash flow from operations.
        average_total_equity (float or pd.Series): Average shareholder equity over the
            period.

    Returns:
        float | pd.Series: The cash return on equity.
    """
    return operating_cash_flow / average_total_equity


def get_tax_to_book_income_ratio(
    income_tax_expense: pd.Series | pd.DataFrame,
    deferred_income_tax: pd.Series | pd.DataFrame,
    net_income: pd.Series | pd.DataFrame,
    statutory_tax_rate: float = 0.21,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the taxable income to book income ratio of Lev and Nissim (2004): the income on the tax return,
    estimated from the current tax expense, against the net income of the income statement.

    The formula is as follows:

    - Taxable Income = (Income Tax Expense - Deferred Income Tax) / Statutory Tax Rate
    - Tax to Book Income = Taxable Income / Net Income

    The current tax expense is the income tax expense less its deferred part. A net income
    of zero or less gives NaN.

    Also known as: tax-to-book income ratio, taxable income to book income, Tax.

    Args:
        income_tax_expense (float or pd.Series): Income tax expense.
        deferred_income_tax (float or pd.Series): The deferred part of the income tax
            expense (the cash flow statement adjustment).
        net_income (float or pd.Series): Net income.
        statutory_tax_rate (float, optional): The statutory tax rate. Defaults to 0.21.

    Returns:
        float | pd.Series: The tax to book income ratio.
    """
    taxable_income = (income_tax_expense - deferred_income_tax) / statutory_tax_rate

    return taxable_income / net_income.where(net_income > 0)


def get_tax_expense_surprise(
    income_tax_expense: pd.Series | pd.DataFrame,
    previous_income_tax_expense: pd.Series | pd.DataFrame,
    previous_total_assets: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the tax expense surprise of Thomas and Zhang (2011): the change in the income tax expense against the
    same period a year earlier, scaled by the total assets then.

    The formula is as follows:

    - Tax Expense Surprise = (Income Tax Expense - Income Tax Expense(t-1)) / Total Assets(t-1)

    Income Tax Expense(t-1) and Total Assets(t-1) are those of a year earlier. Total assets of zero or less
    give NaN.

    Also known as: tax expense surprise, ΔTax, ChTax.

    Args:
        income_tax_expense (float or pd.Series): Income tax expense of the period.
        previous_income_tax_expense (float or pd.Series): Income tax expense of the same
            period a year earlier.
        previous_total_assets (float or pd.Series): Total assets a year earlier.

    Returns:
        float | pd.Series: The tax expense surprise.
    """
    return (income_tax_expense - previous_income_tax_expense) / (
        previous_total_assets.where(previous_total_assets > 0)
    )


def get_dirty_surplus(
    change_in_book_equity: pd.Series | pd.DataFrame,
    net_income: pd.Series | pd.DataFrame,
    dividends: pd.Series | pd.DataFrame,
    net_stock_issued: pd.Series | pd.DataFrame,
    previous_book_equity: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the dirty surplus: the change in book equity that neither the net income nor the transactions with
    shareholders explain, relative to the book equity at the start of the period.

    Under clean surplus accounting the book equity grows by the net income less the net
    payout to shareholders; the rest passes through other comprehensive income (currency
    translation, pension and hedge remeasurements) or other direct equity entries.

    The formula is as follows:

    - Dirty Surplus = (Delta Book Equity - (Net Income - abs(Dividends Paid) + Net Stock Issued)) /
      Book Equity(t-1)

    Delta Book Equity is the change in book equity over the period and Book Equity(t-1) the book equity at its
    start.

    Passing the change in accumulated other comprehensive income as `change_in_book_equity`,
    with zero net income, dividends and stock issued, gives the other comprehensive income
    of the period. A book equity of zero or less gives NaN.

    Also known as: dirty surplus accounting, other comprehensive income to equity, RDS.

    Args:
        change_in_book_equity (float or pd.Series): The change in book equity over the period.
        net_income (float or pd.Series): Net income.
        dividends (float or pd.Series): Dividends paid as reported (negative), of which the
            magnitude is used.
        net_stock_issued (float or pd.Series): Stock issued minus stock repurchased.
        previous_book_equity (float or pd.Series): Book equity at the start of the period.

    Returns:
        float | pd.Series: The dirty surplus as a share of the starting book equity.
    """
    clean_surplus = net_income - abs(dividends) + net_stock_issued

    return (change_in_book_equity - clean_surplus) / previous_book_equity.where(
        previous_book_equity > 0
    )


def get_research_and_development_adjusted_operating_profitability(
    revenue: pd.Series | pd.DataFrame,
    cost_of_goods_sold: pd.Series | pd.DataFrame,
    selling_general_and_administrative_expenses: pd.Series | pd.DataFrame,
    total_assets: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the operating profitability of Ball, Gerakos, Linnainmaa and Nikolaev (2015): the operating profit
    before research and development over the total assets.

    The formula is as follows:

    - Operating Profitability = (Revenue - Cost of Goods Sold - SGA Expenses) / Total Assets

    The selling, general and administrative expenses of Compustat include research and
    development, which Ball et al. add back (XSGA - XRD). The statements here report it separately, so
    only the selling, general and administrative expenses without it (SGA Expenses) are deducted. Total
    assets of zero or less give NaN.

    Also known as: Ball operating profitability, R&D-adjusted operating profitability.

    Args:
        revenue (float or pd.Series): Revenue.
        cost_of_goods_sold (float or pd.Series): Cost of goods sold.
        selling_general_and_administrative_expenses (float or pd.Series): Selling, general
            and administrative expenses without research and development.
        total_assets (float or pd.Series): Total assets.

    Returns:
        float | pd.Series: The operating profitability.
    """
    operating_profit = (
        revenue - cost_of_goods_sold - selling_general_and_administrative_expenses
    )

    return operating_profit / total_assets.where(total_assets > 0)
