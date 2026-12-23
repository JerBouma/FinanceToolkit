"""Liquidity Module"""

__docformat__ = "google"


import pandas as pd

from financetoolkit.utilities.error_model import check_option


def get_current_ratio(
    current_assets: pd.Series | pd.DataFrame,
    current_liabilities: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the current ratio, a liquidity ratio that measures a company's ability
    to pay off its short-term liabilities with its current assets.

    This can also be called the working capital ratio.

    Args:
        current_assets (float or pd.Series): Total current assets of the company.
        current_liabilities (float or pd.Series): Total current liabilities of the company.

    Returns:
        float | pd.Series: The current ratio value.
    """
    return current_assets / current_liabilities


def get_quick_ratio(
    cash_and_equivalents: pd.Series | pd.DataFrame,
    marketable_securities: pd.Series | pd.DataFrame,
    accounts_receivable: pd.Series | pd.DataFrame,
    current_liabilities: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the quick ratio (also known as the acid-test ratio), a more stringent
    measure of liquidity that excludes inventory from current assets.

    This uses the narrow ("quick assets") formulation, which builds the numerator up
    from the three assets that can be converted to cash quickly, rather than the
    broader $$(Current Assets - Inventory) / Current Liabilities$$ formulation. The narrow
    version is the stricter of the two since it also excludes prepaid expenses and
    other current assets that cannot readily be turned into cash.

    The formula is as follows:

    - Quick Ratio = (Cash and Cash Equivalents + Marketable Securities +
      Accounts Receivable) / Current Liabilities

    Also known as: acid-test ratio.

    Args:
        cash_and_equivalents (float or pd.Series): Total cash and cash equivalents of the company.
        marketable_securities (float or pd.Series): Total marketable securities of the company.
        accounts_receivable (float or pd.Series): Total accounts receivable of the company.
        current_liabilities (float or pd.Series): Total current liabilities of the company.

    Returns:
        float | pd.Series: The quick ratio value.
    """
    return (
        cash_and_equivalents + marketable_securities + accounts_receivable
    ) / current_liabilities


def get_cash_ratio(
    cash_and_equivalents: pd.Series | pd.DataFrame,
    marketable_securities: pd.Series | pd.DataFrame,
    current_liabilities: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the cash ratio, a liquidity ratio that measures a company's ability
    to pay off its short-term liabilities with its cash and cash equivalents.

    Args:
        cash_and_equivalents (float or pd.Series): Total cash and cash equivalents of the company.
        marketable_securities (float or pd.Series): Total marketable securities of the company.
        current_liabilities (float or pd.Series): Total current liabilities of the company.

    Returns:
        float | pd.Series: The cash ratio value.
    """
    return (cash_and_equivalents + marketable_securities) / current_liabilities


def get_defensive_interval_ratio(
    cash_and_equivalents: pd.Series | pd.DataFrame,
    marketable_securities: pd.Series | pd.DataFrame,
    accounts_receivable: pd.Series | pd.DataFrame,
    daily_operating_expenses: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the defensive interval ratio (DIR): how many days a company could cover its operating expenses with its
    most liquid assets alone, without new revenue.

    Unlike the current, quick, and cash ratios, which express liquidity relative to
    current liabilities, the defensive interval ratio expresses liquidity relative to
    the company's actual daily cash burn rate. This makes it a more direct measure of
    how long a company could survive a sudden stop in incoming cash flow, which is
    especially relevant for early-stage or cyclical companies.

    The formula is as follows:

    - Defensive Interval Ratio = (Cash and Cash Equivalents + Marketable Securities +
      Accounts Receivable) / Daily Operating Expenses

    Where Daily Operating Expenses is calculated as (Cost of Goods Sold + Operating
    Expenses - Non-Cash Charges) / Days, i.e. the average cash expenditures incurred
    per day, with Days the length of the window the expenses cover (365 for a year).

    Also known as: defensive interval period, basic defense interval.

    Args:
        cash_and_equivalents (float or pd.Series): Total cash and cash equivalents of the company.
        marketable_securities (float or pd.Series): Total marketable securities of the company.
        accounts_receivable (float or pd.Series): Total accounts receivable of the company.
        daily_operating_expenses (float or pd.Series): The average cash expenditures incurred
            per day: (Cost of Goods Sold + Operating Expenses - Non-Cash Charges) / Days.

    Returns:
        float | pd.Series: The defensive interval ratio value, expressed in days.
    """
    return (
        cash_and_equivalents + marketable_securities + accounts_receivable
    ) / daily_operating_expenses


def get_working_capital(
    current_assets: pd.Series | pd.DataFrame,
    current_liabilities: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the working capital, which is the difference between a company's current assets
    and current liabilities.

    Args:
        current_assets (float or pd.Series): The current assets of the company.
        current_liabilities (float or pd.Series): The current liabilities of the company.

    Returns:
        float | pd.Series: The working capital value.
    """
    return current_assets - current_liabilities


def get_operating_cash_flow_ratio(
    operating_cash_flow: pd.Series | pd.DataFrame,
    current_liabilities: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the operating cash flow ratio, a liquidity ratio that measures a company's
    ability to pay off its current liabilities with its operating cash flow.

    Args:
        operating_cash_flow (float or pd.Series): Operating cash flow of the company.
        current_liabilities (float or pd.Series): Current liabilities of the company.

    Returns:
        float | pd.Series: The operating cash flow ratio value.
    """
    return operating_cash_flow / current_liabilities


def get_operating_cash_flow_sales_ratio(
    operating_cash_flow: pd.Series | pd.DataFrame, revenue: pd.Series | pd.DataFrame
) -> pd.Series | pd.DataFrame:
    """
    Calculate the operating cash flow to sales ratio, a liquidity ratio that measures the ability of a company to generate
    cash from its sales.

    Args:
        operating_cash_flow (float or pd.Series): Operating cash flow of the company.
        revenue (float or pd.Series): Sales of the company.

    Returns:
        float | pd.Series: The operating cash flow to sales ratio value.
    """
    return operating_cash_flow / revenue


def get_short_term_coverage_ratio(
    operating_cash_flow: pd.Series | pd.DataFrame,
    short_term_debt: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the short term coverage ratio, a liquidity ratio that measures a company's
    ability to pay off its short-term (current portion of) debt with its operating cash flow.

    The formula is as follows:

    - Short Term Coverage Ratio = Cash Flow from Operations / Short Term Debt

    Also known as: short-term debt coverage.

    For more information about the method, see the following source:
    https://site.financialmodelingprep.com/developer/docs/formula

    Args:
        operating_cash_flow (float or pd.Series): Operating cash flow of the company.
        short_term_debt (float or pd.Series): Short term (current) debt of the company.

    Returns:
        float | pd.Series: The short term coverage ratio value.
    """
    return operating_cash_flow / short_term_debt


def get_cash_to_assets_ratio(
    cash_and_short_term_investments: pd.Series | pd.DataFrame,
    total_assets: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the cash to assets ratio of Palazzo (2012): the share of the assets a company holds as cash and
    short-term investments.

    The formula is as follows:

    - Cash to Assets = Cash and Short Term Investments / Total Assets

    Total assets of zero or less give NaN.

    Also known as: cash holdings, cash ratio to assets, cash intensity.

    Args:
        cash_and_short_term_investments (float or pd.Series): Cash and short-term investments.
        total_assets (float or pd.Series): Total assets.

    Returns:
        float | pd.Series: The cash to assets ratio.
    """
    return cash_and_short_term_investments / total_assets.where(total_assets > 0)


def get_asset_liquidity(
    cash_and_short_term_investments: pd.Series | pd.DataFrame,
    receivables: pd.Series | pd.DataFrame,
    inventory: pd.Series | pd.DataFrame,
    property_plant_and_equipment: pd.Series | pd.DataFrame,
    total_current_assets: pd.Series | pd.DataFrame,
    goodwill_and_intangible_assets: pd.Series | pd.DataFrame,
    total_assets: pd.Series | pd.DataFrame,
    scale: pd.Series | pd.DataFrame,
    method: str = "tangibility",
) -> pd.Series | pd.DataFrame:
    """
    Calculate the liquidation value of a company's assets as a share of its assets: the asset tangibility of
    Berger, Ofek and Swary (1996) or the asset liquidity of Gopalan, Kadan and Pevzner (2012).

    The formula for the asset tangibility is as follows:

    - Tangibility = (Cash and Short Term Investments + 0.715 * Receivables + 0.547 *
      Inventory + 0.535 * PPE) / Scale

    The formula for the asset liquidity is as follows:

    - Asset Liquidity = (Cash and Short Term Investments + 0.75 * (Total Current Assets -
      Cash and Short Term Investments) + 0.5 * (Total Assets - Total Current Assets -
      Goodwill and Intangible Assets)) / Scale

    PPE is the property, plant and equipment. The weights are the cents a dollar of each asset
    fetches in a liquidation. A scale of zero or less gives NaN.

    Also known as: tangibility, liquidation value, asset redeployability.

    Args:
        cash_and_short_term_investments (float or pd.Series): Cash and short-term investments.
        receivables (float or pd.Series): Net receivables.
        inventory (float or pd.Series): Inventory (0 for a company without one).
        property_plant_and_equipment (float or pd.Series): Net property, plant and equipment.
        total_current_assets (float or pd.Series): Total current assets.
        goodwill_and_intangible_assets (float or pd.Series): Goodwill and intangible assets
            (0 for a company without them).
        total_assets (float or pd.Series): Total assets.
        scale (float or pd.Series): What the liquidation value is divided by, such as the
            total assets or the market value of the assets.
        method (str, optional): The measure. Options are: "tangibility" (the asset
            tangibility), "liquidity" (the asset liquidity). Defaults to "tangibility".

    Returns:
        float | pd.Series: The asset tangibility or liquidity as a share of the scale.
    """
    check_option("method", method, ("tangibility", "liquidity"))

    if method == "tangibility":
        liquidation_value = (
            cash_and_short_term_investments
            + 0.715 * receivables
            + 0.547 * inventory
            + 0.535 * property_plant_and_equipment
        )
    else:
        liquidation_value = (
            cash_and_short_term_investments
            + 0.75 * (total_current_assets - cash_and_short_term_investments)
            + 0.5
            * (total_assets - total_current_assets - goodwill_and_intangible_assets)
        )

    return liquidation_value / scale.where(scale > 0)
