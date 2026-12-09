"""Credit Model"""

__docformat__ = "google"

import pandas as pd


def get_credit_impulse(
    credit: pd.DataFrame | pd.Series,
    gross_domestic_product: pd.DataFrame | pd.Series,
    periods: int = 4,
) -> pd.DataFrame | pd.Series:
    """
    Calculate the credit impulse: the change in the flow of new credit relative to GDP, which leads private demand
    because spending follows new borrowing rather than the stock of debt.

    Biggs, Mayer and Pick (2009) show that GDP growth depends on the change in the flow of credit rather than on the
    growth of the credit stock, which explains recoveries without credit growth ("phoenix miracles"): spending
    recovers once borrowing stops falling, while the stock of credit still shrinks.

    - Biggs, M., Mayer, T., & Pick, A. (2009). "Credit and Economic Recovery." De Nederlandsche Bank Working Paper
      No. 218.

    The formula is as follows, with $$X(t-periods)$$ the value `periods` periods earlier:

    - New Credit = Credit - Credit(t-periods)
    - Credit Impulse = New Credit / GDP - New Credit(t-periods) / GDP(t-periods)

    With quarterly data and four periods the new credit is that of the last year, against the GDP of that year (the
    sum of its four quarters), and the impulse compares it with the year before, Biggs' year-over-year impulse, the
    change in new credit as a share of GDP.

    Args:
        credit (pd.DataFrame | pd.Series): The stock of credit, on consecutive periods.
        gross_domestic_product (pd.DataFrame | pd.Series): The GDP of the year up to each period, in the same
            currency and unit.
        periods (int, optional): The number of periods of a year. Defaults to 4 (quarters).

    Returns:
        pd.DataFrame | pd.Series: The credit impulse as a decimal fraction of GDP (0.02 for 2% of GDP).
    """
    new_credit_to_gdp = credit.diff(periods) / gross_domestic_product.where(
        gross_domestic_product != 0
    )

    return new_credit_to_gdp.diff(periods)
