"""Efficiency Module"""

__docformat__ = "google"


import pandas as pd

from financetoolkit.ratios.helpers import expected_change
from financetoolkit.utilities.statistics_model import shift_periods


def get_asset_turnover_ratio(
    sales: pd.Series | pd.DataFrame, average_total_assets: pd.Series | pd.DataFrame
) -> pd.Series | pd.DataFrame:
    """
    Calculate the asset turnover ratio, an efficiency ratio that measures how
    efficiently a company uses its assets to generate sales.

    Args:
        sales (float or pd.Series): Total sales of the company.
        average_total_assets (float or pd.Series): Average total assets of the company.
        This is typically calculated as (beginning total assets + ending total assets) / 2.

    Returns:
        float | pd.Series: The asset turnover ratio value.
    """
    return sales / average_total_assets


def get_inventory_turnover_ratio(
    cost_of_goods_sold: pd.Series | pd.DataFrame,
    average_inventory: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the inventory turnover ratio, an efficiency ratio that measures
    how quickly a company sells its inventory.

    Args:
        cost_of_goods_sold (float or pd.Series): Total cost of goods sold of the company.
        average_inventory (float or pd.Series): Average inventory of the company.
        This is typically calculated as (beginning inventory + ending inventory) / 2.

    Returns:
        float | pd.Series: The inventory turnover ratio value.
    """
    return cost_of_goods_sold / average_inventory


def get_days_of_inventory_outstanding(
    average_inventory: pd.Series | pd.DataFrame,
    cost_of_goods_sold: pd.Series | pd.DataFrame,
    days: int | float = 365,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the days sales in inventory ratio, an efficiency ratio that measures
    how long it takes a company to sell its inventory.

    Args:
        average_inventory (float or pd.Series): Average inventory of the company.
        This is typically calculated as (beginning inventory + ending inventory) / 2.
        cost_of_goods_sold (float or pd.Series): Total cost of goods sold of the company.
        days (int | float, optional): Number of days the cost of goods sold or revenue covers
            (365 for a year of flows). Defaults to 365.

    Returns:
        float | pd.Series: The days sales in inventory ratio value.
    """
    return average_inventory / cost_of_goods_sold * days


def get_days_of_sales_outstanding(
    average_accounts_receivable: pd.Series | pd.DataFrame,
    net_credit_sales: pd.Series | pd.DataFrame,
    days: int | float = 365,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the days of sales outstanding, an efficiency ratio that measures the average number of days it takes a
    company to collect payment on its credit sales.

    Args:
        average_accounts_receivable (float or pd.Series): Average accounts receivable of the company.
        This is typically calculated as (beginning accounts receivable + ending accounts receivable) / 2.
        net_credit_sales (float or pd.Series): Net credit sales of the company.
        days (int | float, optional): Number of days the cost of goods sold or revenue covers
            (365 for a year of flows). Defaults to 365.

    Returns:
        float | pd.Series: The days of sales outstanding value.
    """
    return average_accounts_receivable / net_credit_sales * days


def get_operating_cycle(
    days_of_inventory: pd.Series | pd.DataFrame,
    days_of_sales_outstanding: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the operating cycle, an efficiency ratio that measures the average
    number of days it takes a company to turn its inventory into cash.

    Args:
        days_of_inventory (float or pd.Series): Days of inventory of the company.
        days_of_sales_outstanding (float or pd.Series): Days of sales outstanding of the company.

    Returns:
        float | pd.Series: The operating cycle value.
    """
    return days_of_inventory + days_of_sales_outstanding


def get_accounts_payables_turnover_ratio(
    cost_of_goods_sold: pd.Series | pd.DataFrame,
    average_accounts_payable: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the accounts payable turnover ratio, an efficiency ratio that measures how quickly a company pays its
    suppliers.

    Args:
        cost_of_goods_sold (float or pd.Series): Total Costs of Goods Sold of the company.
        average_accounts_payable (float or pd.Series): Average accounts payable of the company.

    Returns:
        float | pd.Series: The payables turnover ratio value.
    """
    return cost_of_goods_sold / average_accounts_payable


def get_days_of_accounts_payable_outstanding(
    cost_of_goods_sold: pd.Series | pd.DataFrame,
    average_accounts_payable: pd.Series | pd.DataFrame,
    days: int | float = 365,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the days payables outstanding, an efficiency ratio that measures the
    number of days it takes a company to pay its suppliers.

    Args:
        cost_of_goods_sold (float or pd.Series): Total Costs of Goods Sold of the company.
        average_accounts_payable (float or pd.Series): Average accounts payable of the company.
        This is typically calculated as (beginning accounts payable + ending accounts payable) / 2.
        days (int | float, optional): Number of days the cost of goods sold or revenue covers
            (365 for a year of flows). Defaults to 365.

    Returns:
        float | pd.Series: The days payables outstanding value.
    """
    return average_accounts_payable / cost_of_goods_sold * days


def get_cash_conversion_cycle(
    days_inventory: pd.Series | pd.DataFrame,
    days_sales_outstanding: pd.Series | pd.DataFrame,
    days_payables_outstanding: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the cash conversion cycle: the number of days a company's cash is tied up in inventory and receivables,
    less the days it takes to pay its suppliers.

    Args:
        days_inventory (float or pd.Series): Average number of days that inventory is held before being sold.
        days_sales_outstanding (float or pd.Series): Average number of days it takes to collect accounts receivable.
        days_payables_outstanding (float or pd.Series): Average number of days it takes to pay accounts payable.

    Returns:
        float | pd.Series: The Cash Conversion Cycle value.
    """
    return days_inventory + days_sales_outstanding - days_payables_outstanding


def get_receivables_turnover(
    average_accounts_receivable: pd.Series | pd.DataFrame,
    net_credit_sales: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the receivables turnover, an efficiency ratio that measures how many times per period a company collects
    its average accounts receivable, i.e. how efficiently it extends credit to and collects cash from its customers.

    Note that this is the reciprocal (times per period, rather than days) of the
    days of sales outstanding: Receivables Turnover = Days in Period /
    Days of Sales Outstanding.

    The formula is as follows:

    - Receivables Turnover = Net Credit Sales / Average Accounts Receivable

    Args:
        average_accounts_receivable (float or pd.Series): Average accounts receivable of the company.
        This is typically calculated as (beginning accounts receivable + ending accounts receivable) / 2.
        net_credit_sales (float or pd.Series): The total net credit sales generated during the period.

    Returns:
        float | pd.Series: The receivables turnover value.
    """
    return net_credit_sales / average_accounts_receivable


def get_sga_to_revenue_ratio(
    sga_expenses: pd.Series | pd.DataFrame, revenue: pd.Series | pd.DataFrame
) -> pd.Series | pd.DataFrame:
    """
    Calculate the sales, general and administrative (SG&A) expenses to revenue ratio: the share of revenue a company
    spends on its overhead.

    Args:
        sga_expenses (float or pd.Series): SG&A expenses of the company.
        revenue (float or pd.Series): Revenue of the company.

    Returns:
        float | pd.Series: The SG&A to revenue ratio.
    """
    return sga_expenses / revenue


def get_fixed_asset_turnover(
    net_sales: pd.Series | pd.DataFrame,
    average_net_fixed_assets: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the Fixed Asset Turnover ratio, an efficiency ratio that
    measures how efficiently a company uses its fixed assets to generate sales.

    Args:
        net_sales (float or pd.Series): Total sales of the company.
        average_net_fixed_assets (float or pd.Series): Average net property, plant and equipment
            of the company.

    Returns:
        float | pd.Series: The Fixed Asset Turnover ratio value.
    """
    return net_sales / average_net_fixed_assets


def get_operating_ratio(
    operating_expenses: pd.Series | pd.DataFrame,
    cost_of_goods_sold: pd.Series | pd.DataFrame,
    revenue: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the operating ratio, a financial metric that measures the efficiency
    of a company's operations by comparing its operating expenses to its revenue.

    Args:
        operating_expenses (float or pd.Series): Total operating expenses of the company.
        cost_of_goods_sold (float or pd.Series): Total cost of goods sold of the company.
        revenue (float or pd.Series): Total revenue of the company.

    Returns:
        float or pd.Series: The operating ratio value.
    """
    return (operating_expenses + cost_of_goods_sold) / revenue


def get_cash_conversion_efficiency(
    operating_cash_flow: pd.Series,
    revenue: pd.Series,
):
    """
    Calculate the cash conversion efficiency, a financial metric that measures the efficiency
    of a company's operations by comparing its operating cash flow to its revenue.

    Args:
        operating_cash_flow (float or pd.Series): Total operating cash flow of the company.
        revenue (float or pd.Series): Total revenue of the company.

    Returns:
        float or pd.Series: The cash conversion efficiency value.
    """
    return operating_cash_flow / revenue


def get_research_and_development_ratio(
    research_and_development_expenses: pd.Series | pd.DataFrame,
    revenue: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the research and development (R&D) intensity ratio, an efficiency ratio that measures how much a company
    reinvests in research and development relative to its revenue.

    This ratio is particularly relevant for comparing companies in technology,
    pharmaceutical and other innovation-driven industries, where R&D spending is a
    key driver of future growth.

    Args:
        research_and_development_expenses (float or pd.Series): Research and development
            expenses of the company.
        revenue (float or pd.Series): Total revenue of the company.

    Returns:
        float | pd.Series: The R&D intensity ratio value.
    """
    return research_and_development_expenses / revenue


def get_selling_and_marketing_ratio(
    selling_and_marketing_expenses: pd.Series | pd.DataFrame,
    revenue: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the selling and marketing (S&M) expenses to revenue ratio, an efficiency ratio that measures the
    proportion of revenue spent on selling and marketing activities.

    This ratio isolates the selling and marketing component of the combined SG&A
    expense line, which is useful for comparing customer-acquisition efficiency
    (e.g. between companies with different administrative overhead structures).

    Args:
        selling_and_marketing_expenses (float or pd.Series): Selling and marketing
            expenses of the company.
        revenue (float or pd.Series): Total revenue of the company.

    Returns:
        float | pd.Series: The S&M to revenue ratio value.
    """
    return selling_and_marketing_expenses / revenue


def get_general_and_administrative_ratio(
    general_and_administrative_expenses: pd.Series | pd.DataFrame,
    revenue: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the general and administrative (G&A) expenses to revenue ratio, an efficiency ratio that measures the
    proportion of revenue spent on general and administrative overhead.

    This ratio isolates the administrative component of the combined SG&A expense
    line, which is useful for assessing overhead efficiency independently of selling
    and marketing spend.

    Args:
        general_and_administrative_expenses (float or pd.Series): General and
            administrative expenses of the company.
        revenue (float or pd.Series): Total revenue of the company.

    Returns:
        float | pd.Series: The G&A to revenue ratio value.
    """
    return general_and_administrative_expenses / revenue


def get_stock_based_compensation_ratio(
    stock_based_compensation: pd.Series | pd.DataFrame,
    revenue: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the stock-based compensation (SBC) to revenue ratio, an efficiency ratio that measures how much of a
    company's revenue is being used to compensate employees through non-cash equity awards.

    A high or rising SBC-to-revenue ratio is a common quality-of-earnings flag,
    particularly for technology companies, since SBC is added back in cash flow from
    operations but represents real economic dilution for shareholders.

    Args:
        stock_based_compensation (float or pd.Series): Stock-based compensation
            expense of the company, as reported in the Cash Flow Statement.
        revenue (float or pd.Series): Total revenue of the company.

    Returns:
        float | pd.Series: The SBC to revenue ratio value.
    """
    return stock_based_compensation / revenue


def get_working_capital_turnover_ratio(
    revenue: pd.Series | pd.DataFrame, average_working_capital: pd.Series | pd.DataFrame
) -> pd.Series | pd.DataFrame:
    """
    Calculate the working capital turnover ratio, an efficiency ratio that measures how
    effectively a company uses its working capital to generate revenue.

    A high working capital turnover ratio indicates that a company is generating a
    large amount of revenue relative to the working capital it employs, which can
    signal an efficient (or, if extreme, undercapitalized) operation. A low ratio can
    indicate excess inventory, slow receivables collection, or otherwise underutilized
    working capital.

    The formula is as follows:

    - Working Capital Turnover Ratio = Revenue / Average Working Capital

    Args:
        revenue (float or pd.Series): Total revenue of the company.
        average_working_capital (float or pd.Series): Average working capital of the company.
            This is typically calculated as (beginning working capital + ending working
            capital) / 2, where working capital equals current assets minus current
            liabilities.

    Returns:
        float | pd.Series: The working capital turnover ratio value.
    """
    return revenue / average_working_capital


def get_deferred_revenue_ratio(
    deferred_revenue: pd.Series | pd.DataFrame, revenue: pd.Series | pd.DataFrame
) -> pd.Series | pd.DataFrame:
    """
    Calculate the deferred revenue ratio, an efficiency ratio that measures the size of a company's deferred revenue
    (payments collected for goods or services not yet delivered) relative to its revenue.

    This ratio is a common leading indicator for subscription and SaaS businesses,
    where a growing deferred revenue balance relative to revenue can signal
    accelerating future revenue recognition.

    Args:
        deferred_revenue (float or pd.Series): Deferred revenue of the company, as
            reported in the Balance Sheet Statement.
        revenue (float or pd.Series): Total revenue of the company.

    Returns:
        float | pd.Series: The deferred revenue ratio value.
    """
    return deferred_revenue / revenue


def get_capex_intensity(
    capital_expenditure: pd.Series | pd.DataFrame, revenue: pd.Series | pd.DataFrame
) -> pd.Series | pd.DataFrame:
    """
    Calculate the capital expenditure intensity, the share of revenue a company
    reinvests in property, plant and equipment.

    The formula is as follows:

    - Capex Intensity = abs(Capital Expenditure) / Revenue

    Capital expenditure is reported as a negative cash outflow, so its magnitude is
    used. A revenue of zero or less gives NaN.

    Also known as: capex to revenue, capex to sales, capital intensity of spending.

    Args:
        capital_expenditure (float or pd.Series): Capital expenditure of the company,
            as reported in the Cash Flow Statement.
        revenue (float or pd.Series): Total revenue of the company.

    Returns:
        float | pd.Series: The capex intensity value.
    """
    return abs(capital_expenditure) / revenue.where(revenue > 0)


def get_capex_to_depreciation_ratio(
    capital_expenditure: pd.Series | pd.DataFrame,
    depreciation_and_amortization: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the capital expenditure to depreciation ratio, which compares what a company invests in its assets with
    what wears off them.

    Above 1 the asset base grows, around 1 the company maintains it and below 1 it shrinks.

    The formula is as follows:

    - Capex to Depreciation = abs(Capital Expenditure) / Depreciation and Amortization

    Capital expenditure is reported as a negative cash outflow, so its magnitude is
    used. Depreciation and amortization of zero or less gives NaN.

    Also known as: capex to D&A, capex to depreciation.

    Args:
        capital_expenditure (float or pd.Series): Capital expenditure of the company,
            as reported in the Cash Flow Statement.
        depreciation_and_amortization (float or pd.Series): Depreciation and
            amortization of the company.

    Returns:
        float | pd.Series: The capex to depreciation value.
    """
    return abs(capital_expenditure) / depreciation_and_amortization.where(
        depreciation_and_amortization > 0
    )


def get_net_capital_expenditure(
    capital_expenditure: pd.Series | pd.DataFrame,
    depreciation_and_amortization: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the net capital expenditure: what a company invests in its assets beyond
    what wears off them, the growth part of its capital expenditure.

    The formula is as follows:

    - Net Capital Expenditure = abs(Capital Expenditure) - Depreciation and Amortization

    Capital expenditure is reported as a negative cash outflow, so its magnitude is
    used. A negative value means the company invests less than its assets depreciate.

    Also known as: net capex, net investment, growth capex.

    Args:
        capital_expenditure (float or pd.Series): Capital expenditure of the company,
            as reported in the Cash Flow Statement.
        depreciation_and_amortization (float or pd.Series): Depreciation and
            amortization of the company.

    Returns:
        float | pd.Series: The net capital expenditure.
    """
    return abs(capital_expenditure) - depreciation_and_amortization


def get_asset_growth(
    total_assets: pd.Series | pd.DataFrame,
    beginning_total_assets: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the asset growth of Cooper, Gulen and Schill (2008): the change in total assets relative to the total
    assets at the start of the window.

    Companies that grow their assets the most earn the lowest returns afterwards.

    The formula is as follows:

    - Asset Growth = (Total Assets - Beginning Total Assets) / Beginning Total Assets

    Beginning total assets of zero or less give NaN.

    Also known as: total asset growth, investment (Fama-French CMA), ASSETG.

    Args:
        total_assets (float or pd.Series): Total assets at the end of the window.
        beginning_total_assets (float or pd.Series): Total assets at the start of the window.

    Returns:
        float | pd.Series: The asset growth value.
    """
    beginning_total_assets = beginning_total_assets.where(beginning_total_assets > 0)

    return (total_assets - beginning_total_assets) / beginning_total_assets


def get_net_operating_assets(
    total_assets: pd.Series | pd.DataFrame,
    cash_and_short_term_investments: pd.Series | pd.DataFrame,
    short_term_debt: pd.Series | pd.DataFrame,
    long_term_debt: pd.Series | pd.DataFrame,
    total_equity: pd.Series | pd.DataFrame,
    beginning_total_assets: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the scaled net operating assets of Hirshleifer, Hou, Teoh and Zhang (2004): the operating assets minus
    the operating liabilities, relative to the total assets at the start of the year.

    It is the cumulative difference between operating income and free cash flow, so a high value means earnings have
    run ahead of cash for years (a bloated balance sheet), which predicts lower returns.

    The formula is as follows:

    - Operating Assets = Total Assets - Cash and Short Term Investments
    - Operating Liabilities = Total Assets - Short Term Debt - Long Term Debt - Total Equity
    - Net Operating Assets = (Operating Assets - Operating Liabilities) / Beginning Total Assets

    The total equity is the common equity, preferred stock and minority interest that
    the paper deducts separately. Beginning total assets of zero or less give NaN.

    Also known as: NOA, scaled net operating assets, balance sheet bloat.

    Args:
        total_assets (float or pd.Series): Total assets at the end of the period.
        cash_and_short_term_investments (float or pd.Series): Cash and short term
            investments at the end of the period.
        short_term_debt (float or pd.Series): Debt in current liabilities at the end of
            the period.
        long_term_debt (float or pd.Series): Long term debt at the end of the period.
        total_equity (float or pd.Series): Total equity, including preferred stock and
            minority interest, at the end of the period.
        beginning_total_assets (float or pd.Series): Total assets at the start of the year.

    Returns:
        float | pd.Series: The net operating assets value.
    """
    operating_assets = total_assets - cash_and_short_term_investments
    operating_liabilities = (
        total_assets - short_term_debt - long_term_debt - total_equity
    )

    return (operating_assets - operating_liabilities) / beginning_total_assets.where(
        beginning_total_assets > 0
    )


def get_capex_to_operating_cash_flow_ratio(
    capital_expenditure: pd.Series | pd.DataFrame,
    cash_flow_from_operations: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the capital expenditure to operating cash flow ratio, the share of the cash
    from operations that a company reinvests in property, plant and equipment.

    The formula is as follows:

    - Capex to Operating Cash Flow = abs(Capital Expenditure) / Cash Flow from Operations

    Capital expenditure is reported as a negative cash outflow, so its magnitude is used.
    A cash flow from operations of zero or less gives NaN. It is the inverse of the
    capital expenditure coverage ratio.

    Args:
        capital_expenditure (float or pd.Series): Capital expenditure of the company,
            as reported in the Cash Flow Statement.
        cash_flow_from_operations (float or pd.Series): Cash flow from operations.

    Returns:
        float | pd.Series: The capex to operating cash flow ratio.
    """
    return abs(capital_expenditure) / cash_flow_from_operations.where(
        cash_flow_from_operations > 0
    )


def get_intangibles_to_total_assets_ratio(
    goodwill_and_intangible_assets: pd.Series | pd.DataFrame,
    total_assets: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the intangibles to total assets ratio, the share of the assets that is
    goodwill or another intangible asset.

    The formula is as follows:

    - Intangibles to Total Assets = Goodwill and Intangible Assets / Total Assets

    Args:
        goodwill_and_intangible_assets (float or pd.Series): Goodwill and intangible assets.
        total_assets (float or pd.Series): Total assets of the company.

    Returns:
        float | pd.Series: The intangibles to total assets ratio.
    """
    return goodwill_and_intangible_assets / total_assets


def get_amount_per_employee(
    amount: pd.Series | pd.DataFrame, employee_count: pd.Series | pd.DataFrame
) -> pd.Series | pd.DataFrame:
    """
    Calculate an amount per employee, such as the revenue or the net income per employee,
    a measure of the productivity of the workforce.

    The formula is as follows:

    - Amount per Employee = Amount / Employee Count

    An employee count of zero or less gives NaN.

    Args:
        amount (float or pd.Series): The amount, e.g. the revenue or the net income.
        employee_count (float or pd.Series): The number of employees.

    Returns:
        float | pd.Series: The amount per employee.
    """
    return amount / employee_count.where(employee_count > 0)


def get_abnormal_capital_investment(
    capital_expenditure: pd.DataFrame,
    revenue: pd.DataFrame,
    year: int = 1,
) -> pd.DataFrame:
    """
    Calculate the abnormal capital investment of Titman, Wei and Xie (2004): the capital
    expenditure over sales of a year against its average over the three years before.

    Titman, Wei and Xie find that companies that raise their capital investment well above
    its usual level earn lower returns afterwards, as investors underreact to empire building.

    CE is the capital expenditure over revenue and CE(t-k) its value k years earlier (`year` periods apart). A
    revenue or an average of the three earlier years of zero or less gives NaN.

    The formula is as follows:

    - CE = abs(Capital Expenditure) / Revenue
    - Abnormal Capital Investment = CE / ((CE(t-1) + CE(t-2) + CE(t-3)) / 3) - 1

    Also known as: abnormal capital expenditure, abnormal investment, CI.

    Args:
        capital_expenditure (pd.DataFrame): The capital expenditure per ticker (rows) and period
            (columns), as reported (negative) or as a positive amount.
        revenue (pd.DataFrame): The revenue (sales) over the same span.
        year (int, optional): The number of periods in a year, 4 for quarterly trailing-year
            figures, so that the three earlier values are a year apart. Defaults to 1.

    Returns:
        pd.DataFrame: The abnormal capital investment as a decimal, NaN where the revenue of a
            year is not positive or the average of the three earlier years is not positive.
    """
    capital_intensity = capital_expenditure.abs() / revenue.where(revenue > 0)
    earlier = sum(shift_periods(capital_intensity, lag * year) for lag in (1, 2, 3)) / 3

    return capital_intensity / earlier.where(earlier > 0) - 1


def get_investment_to_assets(
    property_plant_and_equipment: pd.DataFrame,
    inventory: pd.DataFrame,
    total_assets: pd.DataFrame,
    year: int = 1,
) -> pd.DataFrame:
    """
    Calculate the investment-to-assets of Lyandres, Sun and Zhang (2008): the change in
    property, plant and equipment plus the change in inventory over a year, relative to the
    total assets at its start.

    It measures the investment in physical capital and inventory. Lyandres, Sun and Zhang
    find that high-investment companies earn lower returns, which is the investment factor of
    Chen, Novy-Marx and Zhang (2011) and the q-factor model of Hou, Xue and Zhang (2015).

    PPE is the property, plant and equipment, Delta the change over the year (`year` periods) and
    Total Assets(t-1) the total assets a year earlier; those of zero or less give NaN.

    The formula is as follows:

    - Investment to Assets = (Delta PPE + Delta Inventory) / Total Assets(t-1)

    Also known as: I/A, investment-to-assets, physical investment.

    Args:
        property_plant_and_equipment (pd.DataFrame): The gross (or net) property, plant and
            equipment at the period end, per ticker (rows) and period (columns).
        inventory (pd.DataFrame): The inventory at the period end; a company without inventory
            has 0.
        total_assets (pd.DataFrame): The total assets at the period end.
        year (int, optional): The number of periods in a year (4 for quarterly data), so the
            changes are year over year. Defaults to 1.

    Returns:
        pd.DataFrame: The investment-to-assets as a decimal, NaN where the total assets a year
            earlier are zero or less.
    """
    change_in_property = property_plant_and_equipment - shift_periods(
        property_plant_and_equipment, year
    )
    change_in_inventory = inventory - shift_periods(inventory, year)
    beginning_total_assets = shift_periods(total_assets, year)

    return (change_in_property + change_in_inventory) / beginning_total_assets.where(
        beginning_total_assets > 0
    )


def get_operating_leverage(
    cost_of_goods_sold: pd.DataFrame,
    selling_general_and_administrative_expenses: pd.DataFrame,
    total_assets: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate the operating leverage of Novy-Marx (2011): the operating costs, the cost of goods
    sold plus the selling, general and administrative expenses, relative to the total assets.

    Costs that are largely fixed make the profits of a company with high operating leverage
    move more with its sales. Novy-Marx finds that operating leverage predicts returns within
    industries: companies with higher operating leverage earn higher returns.

    SGA Expenses are the selling, general and administrative expenses.

    The formula is as follows:

    - Operating Leverage = (Cost of Goods Sold + SGA Expenses) / Total Assets

    Also known as: OL, operating leverage (Novy-Marx), operating costs to assets.

    Args:
        cost_of_goods_sold (pd.DataFrame): The cost of goods sold per ticker (rows) and period
            (columns).
        selling_general_and_administrative_expenses (pd.DataFrame): The selling, general and
            administrative expenses over the same span; not reported counts as 0.
        total_assets (pd.DataFrame): The total assets at the period end.

    Returns:
        pd.DataFrame: The operating leverage as a decimal, NaN where the total assets are zero
            or less.
    """
    operating_costs = cost_of_goods_sold + selling_general_and_administrative_expenses

    return operating_costs / total_assets.where(total_assets > 0)


def get_inventory_investment(
    inventory: pd.DataFrame, total_assets: pd.DataFrame, year: int = 1
) -> pd.DataFrame:
    """
    Calculate the inventory investment of Thomas and Zhang (2002): the change in inventory over a year relative to
    the average total assets.

    Thomas and Zhang find that the inventory changes drive most of the accrual anomaly:
    companies that build up inventory earn lower returns afterwards.

    Delta Inventory is the change in inventory over the year (`year` periods).

    The formula is as follows:

    - Inventory Investment = Delta Inventory / Average Total Assets

    The average total assets are those at the start and the end of the year; an average of zero or less
    gives NaN.

    Also known as: inventory changes, ChInv, ΔInventory to assets.

    Args:
        inventory (pd.DataFrame): The inventory at the period end, per ticker (rows) and
            period (columns); a company without inventory has 0.
        total_assets (pd.DataFrame): The total assets at the period end.
        year (int, optional): The number of periods in a year (4 for quarterly data), so the
            change is year over year. Defaults to 1.

    Returns:
        pd.DataFrame: The inventory investment as a decimal, NaN where the average total
            assets are zero or less.
    """
    average_total_assets = (total_assets + shift_periods(total_assets, year)) / 2

    return (inventory - shift_periods(inventory, year)) / average_total_assets.where(
        average_total_assets > 0
    )


def get_capital_allocation(
    capital_expenditure: pd.DataFrame,
    research_and_development: pd.DataFrame,
    acquisitions: pd.DataFrame,
    change_in_working_capital: pd.DataFrame,
    dividends: pd.DataFrame,
    repurchase_of_common_stock: pd.DataFrame,
    relative: bool = True,
) -> pd.DataFrame:
    """
    Calculate the capital allocation of Mauboussin and Callahan: where a company puts its capital, split into
    capital expenditure, research and development, acquisitions, working capital, dividends and share
    repurchases.

    The formula is as follows:

    - Acquisitions = max(-Acquisitions, 0)
    - Working Capital = max(-Change in Working Capital, 0)
    - Share_i = Use_i / sum(j=1..6, Use_j)

    Each use is taken as a positive amount: the capital expenditure, dividends and share repurchases
    (Common Stock Repurchased) as the absolute value of their cash flow, and research and development
    (Research and Development Expenses) from the income statement. With `relative`, each of the six uses
    ($$Use_i$$) is returned as its share of their sum ($$Share_i$$); a sum of
    zero gives NaN.

    The cash flow statement reports the outflows as negatives. A net inflow from
    acquisitions (a divestiture) or a release of working capital is a source of capital
    rather than a use, so it counts as zero, as does an item the company does not
    report. A period without capital expenditure (no cash flow statement) is NaN.

    Args:
        capital_expenditure (pd.DataFrame): Capital expenditure as reported, per ticker
            (rows) and period (columns).
        research_and_development (pd.DataFrame): Research and development expenses.
        acquisitions (pd.DataFrame): Acquisitions net of disposals as reported.
        change_in_working_capital (pd.DataFrame): Change in working capital as reported (a
            negative value is an increase in working capital).
        dividends (pd.DataFrame): Dividends paid as reported.
        repurchase_of_common_stock (pd.DataFrame): Common stock repurchased as reported.
        relative (bool, optional): Whether to return each use as a share of the sum of
            the uses instead of the amounts. Defaults to True.

    Returns:
        pd.DataFrame: The uses per ticker and use (rows) and period (columns), as shares
            (decimals) or amounts. A sum of the uses of zero gives NaN shares.
    """
    uses = {
        "Capital Expenditure": abs(capital_expenditure),
        "Research and Development": research_and_development,
        "Acquisitions": (-acquisitions).clip(lower=0),
        "Working Capital": (-change_in_working_capital).clip(lower=0),
        "Dividends": abs(dividends),
        "Share Repurchases": abs(repurchase_of_common_stock),
    }

    reported = capital_expenditure.notna()
    uses = {name: use.fillna(0).where(reported) for name, use in uses.items()}

    if relative:
        total = sum(uses.values())
        total = total.where(total > 0)
        uses = {name: use / total for name, use in uses.items()}

    return (
        pd.concat(uses)
        .swaplevel(0, 1)
        .sort_index(level=0, sort_remaining=False)
        .reindex(list(uses), level=1)
    )


def get_cash_turnover_ratio(
    sales: pd.Series | pd.DataFrame,
    average_cash_and_short_term_investments: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the cash turnover ratio of Ou and Penman (1989): the revenue per unit of cash and short-term
    investments.

    The formula is as follows:

    - Cash Turnover Ratio = Revenue / Average Cash and Short Term Investments

    An average of zero or less gives NaN.

    Also known as: sales to cash, revenue to cash.

    Args:
        sales (float or pd.Series): Revenue of the company.
        average_cash_and_short_term_investments (float or pd.Series): Average cash and
            short-term investments over the period.

    Returns:
        float | pd.Series: The cash turnover ratio.
    """
    return sales / average_cash_and_short_term_investments.where(
        average_cash_and_short_term_investments > 0
    )


def get_fixed_asset_age(
    depreciation_and_amortization: pd.Series | pd.DataFrame,
    property_plant_and_equipment: pd.Series | pd.DataFrame,
    accumulated_depreciation: pd.Series | pd.DataFrame,
    gross_property_plant_and_equipment: pd.Series | pd.DataFrame,
    method: str = "depreciation_rate",
) -> pd.Series | pd.DataFrame:
    """
    Calculate how fast the fixed assets are written off and how old they are: the depreciation rate, the average
    age, the useful life and the remaining life of the property, plant and equipment.

    Net PPE and Gross PPE are the net and gross property, plant and equipment, and the accumulated depreciation
    is taken as a positive amount.

    The formulas are as follows:

    - Depreciation Rate = Depreciation and Amortization / Net PPE
    - Average Age = abs(Accumulated Depreciation) / Depreciation and Amortization
    - Useful Life = Gross PPE / Depreciation and Amortization
    - Remaining Life = Net PPE / Depreciation and Amortization

    A depreciation or property, plant and equipment of zero or less gives NaN.

    Also known as: depreciation rate, average age of fixed assets, asset age.

    Args:
        depreciation_and_amortization (float or pd.Series): Depreciation and amortization of
            the period (a year).
        property_plant_and_equipment (float or pd.Series): Net property, plant and equipment.
        accumulated_depreciation (float or pd.Series): Accumulated depreciation (a positive
            amount).
        gross_property_plant_and_equipment (float or pd.Series): Gross property, plant and
            equipment.
        method (str, optional): The measure. Options are: "depreciation_rate", "average_age",
            "useful_life", "remaining_life". Defaults to "depreciation_rate".

    Returns:
        float | pd.Series: The depreciation rate (a decimal) or the age or life in years.
    """
    depreciation = depreciation_and_amortization.where(
        depreciation_and_amortization > 0
    )

    if method == "depreciation_rate":
        return depreciation_and_amortization / property_plant_and_equipment.where(
            property_plant_and_equipment > 0
        )
    if method == "average_age":
        return abs(accumulated_depreciation) / depreciation
    if method == "useful_life":
        return gross_property_plant_and_equipment / depreciation

    return property_plant_and_equipment / depreciation


def get_net_long_term_asset_turnover(
    sales: pd.Series | pd.DataFrame,
    average_net_long_term_assets: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the net long-term asset turnover of Palepu, Healy and Peek: the revenue per unit of long-term assets
    net of the long-term liabilities that bear no interest.

    The formula is as follows:

    - Net Long Term Asset Turnover = Revenue / Average Net Long Term Assets
    - Net Long Term Assets = (Total Assets - Total Current Assets) - (Total Non Current Liabilities - Long Term Debt)

    Net long-term assets of zero or less give NaN.

    Also known as: net long-term asset turnover, NLTA turnover.

    Args:
        sales (float or pd.Series): Revenue.
        average_net_long_term_assets (float or pd.Series): Average net long-term assets.

    Returns:
        float | pd.Series: The net long-term asset turnover.
    """
    return sales / average_net_long_term_assets.where(average_net_long_term_assets > 0)


def get_fundamental_signals(
    inventory: pd.DataFrame,
    receivables: pd.DataFrame,
    revenue: pd.DataFrame,
    gross_profit: pd.DataFrame,
    selling_general_and_administrative_expenses: pd.DataFrame,
    effective_tax_rate: pd.DataFrame,
    earnings_per_share: pd.DataFrame,
    share_price: pd.DataFrame,
    year: int = 1,
) -> pd.DataFrame:
    """
    Calculate the fundamental signals of Lev and Thiagarajan (1993) as Abarbanell and Bushee (1997) define them:
    the growth of inventory, receivables, gross margin and overhead against the growth of the sales, and the change
    of the effective tax rate, each a sign of earnings that will not last when positive.

    $$X(t-k)$$ is an item k years earlier (`year` periods apart), Change X the change of an item X against its
    expectation, SGA Expenses the selling, general and administrative expenses and ETR the effective tax rate.

    The formula is as follows:

    - Expected X = (X(t-1) + X(t-2)) / 2
    - Change X = (X - Expected X) / Expected X
    - Inventory = Change Inventory - Change Revenue
    - Receivables = Change Receivables - Change Revenue
    - Gross Margin = Change Revenue - Change Gross Profit
    - Selling and Administrative = Change SGA Expenses - Change Revenue
    - Effective Tax Rate = ((ETR(t-1) + ETR(t-2) + ETR(t-3)) / 3 - ETR) * (EPS - EPS(t-1)) / Price(t-1)

    The expectation is the average of the two years before, or the year before when only
    that is known; an expectation of zero or less gives NaN, as does a price a year earlier of
    zero or less.

    Also known as: Abarbanell-Bushee signals, Lev-Thiagarajan signals, GrSaleToGrInv.

    Args:
        inventory (pd.DataFrame): Inventory per ticker (rows) and period (columns).
        receivables (pd.DataFrame): Net receivables.
        revenue (pd.DataFrame): Revenue of the year.
        gross_profit (pd.DataFrame): Gross profit of the year.
        selling_general_and_administrative_expenses (pd.DataFrame): Selling, general and
            administrative expenses of the year.
        effective_tax_rate (pd.DataFrame): Income tax expense over income before tax.
        earnings_per_share (pd.DataFrame): Earnings per share of the year.
        share_price (pd.DataFrame): Share price at the end of each period.
        year (int, optional): The number of periods in a year (4 for quarterly data with
            trailing twelve month flows). Defaults to 1.

    Returns:
        pd.DataFrame: The signals per ticker and signal (rows) and period (columns).
    """
    signals = {
        "Inventory": expected_change(inventory, year) - expected_change(revenue, year),
        "Receivables": expected_change(receivables, year)
        - expected_change(revenue, year),
        "Gross Margin": expected_change(revenue, year)
        - expected_change(gross_profit, year),
        "Selling and Administrative": expected_change(
            selling_general_and_administrative_expenses, year
        )
        - expected_change(revenue, year),
        "Effective Tax Rate": (
            sum(shift_periods(effective_tax_rate, year * lag) for lag in (1, 2, 3)) / 3
            - effective_tax_rate
        )
        * (earnings_per_share - shift_periods(earnings_per_share, year))
        / shift_periods(share_price, year).where(shift_periods(share_price, year) > 0),
    }

    return (
        pd.concat(signals)
        .swaplevel(0, 1)
        .sort_index(level=0, sort_remaining=False)
        .reindex(list(signals), level=1)
    )


def get_research_and_development_surprise(
    research_and_development: pd.DataFrame,
    revenue: pd.DataFrame,
    total_assets: pd.DataFrame,
    year: int = 1,
    threshold: float = 0.05,
) -> pd.DataFrame:
    """
    Calculate the R&D surprise of Eberhart, Maxwell and Siddique (2004): whether a company that does research
    raised its research and development expenses by an economically large amount.

    RD are the research and development expenses and RD(t-1) those a year earlier (`year` periods apart). The
    surprise is 1 when all four of the research intensity to revenue, the research intensity to assets, the
    growth of the expenses and the growth of the intensity to assets exceed the `threshold` (5% by default),
    so when their minimum does, and 0 otherwise.

    The formula is as follows:

    - RD to Assets = RD / Total Assets
    - RD Growth = RD / RD(t-1) - 1
    - RD to Assets Growth = RD to Assets / RD to Assets(t-1) - 1
    - RD Surprise = 1 if min(RD / Revenue, RD to Assets, RD Growth, RD to Assets Growth) > `threshold`
    - RD Surprise = 0 if min(RD / Revenue, RD to Assets, RD Growth, RD to Assets Growth) <= `threshold`

    A ratio with a denominator of zero or less does not exceed the threshold. A period without the values of
    a year earlier is NaN.

    Also known as: SurpriseRD, R&D increase, unexpected R&D increase.

    Args:
        research_and_development (pd.DataFrame): Research and development expenses per ticker
            (rows) and period (columns).
        revenue (pd.DataFrame): Revenue.
        total_assets (pd.DataFrame): Total assets.
        year (int, optional): The number of periods in a year (4 for quarterly data with
            trailing twelve month flows). Defaults to 1.
        threshold (float, optional): The 5% threshold. Defaults to 0.05.

    Returns:
        pd.DataFrame: 1 for an R&D surprise, 0 otherwise.
    """
    intensity = research_and_development / total_assets.where(total_assets > 0)
    previous = shift_periods(research_and_development, year)
    previous_intensity = shift_periods(intensity, year)

    surprise = (
        (research_and_development / revenue.where(revenue > 0) > threshold)
        & (intensity > threshold)
        & (research_and_development / previous.where(previous > 0) - 1 > threshold)
        & (intensity / previous_intensity.where(previous_intensity > 0) - 1 > threshold)
    )

    return surprise.astype(float).where(
        research_and_development.notna() & previous.notna() & total_assets.notna()
    )


def get_research_and_development_capital(
    research_and_development: pd.DataFrame, total_assets: pd.DataFrame, year: int = 1
) -> pd.DataFrame:
    """
    Calculate the R&D capital to assets of Li (2011): the research and development of the past five years, each
    year 20% depreciated, against the total assets.

    RD are the research and development expenses and RD(t-k) those k years earlier (`year` periods apart).

    The formula is as follows:

    - RD Capital = RD + 0.8 * RD(t-1) + 0.6 * RD(t-2) + 0.4 * RD(t-3) + 0.2 * RD(t-4)
    - RD Capital to Assets = RD Capital / Total Assets

    A year without a reported expense leaves the capital NaN. Total assets of zero or less
    give NaN.

    Also known as: RDcap, R&D capital, research capital to assets.

    Args:
        research_and_development (pd.DataFrame): Research and development expenses per ticker
            (rows) and period (columns).
        total_assets (pd.DataFrame): Total assets.
        year (int, optional): The number of periods in a year (4 for quarterly data with
            trailing twelve month flows). Defaults to 1.

    Returns:
        pd.DataFrame: The R&D capital to assets.
    """
    research_capital = sum(
        (1 - 0.2 * lag) * shift_periods(research_and_development, year * lag)
        for lag in range(5)
    )

    return research_capital / total_assets.where(total_assets > 0)
