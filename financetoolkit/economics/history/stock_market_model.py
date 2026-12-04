"""Stock Market Valuation Model"""

__docformat__ = "google"

import pandas as pd

MONTHS_PER_YEAR = 12


def get_excess_cape_yield(
    cape: pd.Series,
    consumer_price_index: pd.Series,
    long_interest_rate: pd.Series,
    inflation_years: int = 10,
) -> pd.DataFrame:
    """
    Calculate the Excess CAPE Yield: the earnings yield of the cyclically adjusted price-earnings ratio (CAPE) above
    the real 10-year bond yield, how much more stocks earn than bonds after inflation.

    Shiller, Black and Jivraj (2020) introduced the Excess CAPE Yield because the CAPE alone ignores the level of
    interest rates: a high CAPE is less stretched when real bond yields are low. The real bond yield takes the
    annualized inflation of the previous ten years as the expected inflation.

    - Shiller, R. J., Black, L. and Jivraj, F. (2020). "CAPE and the COVID-19 Pandemic Effect." Project Syndicate,
      November 2020.

    The formula is as follows, with CPI(t-k) the index of k = 12 * `inflation_years` months earlier:

    - CAPE Yield = 1 / CAPE
    - Trailing Inflation = (CPI / CPI(t-k))^(1 / `inflation_years`) - 1
    - Real Bond Yield = Long Interest Rate - Trailing Inflation
    - Excess CAPE Yield = CAPE Yield - Real Bond Yield

    Args:
        cape (pd.Series): The CAPE ratio, indexed by consecutive months.
        consumer_price_index (pd.Series): The consumer price index, indexed by the same months.
        long_interest_rate (pd.Series): The nominal 10-year government bond yield as a decimal.
        inflation_years (int, optional): The number of years the trailing inflation is annualized over.
            Defaults to 10.

    Returns:
        pd.DataFrame: The CAPE Yield, Trailing Inflation, Real Bond Yield and Excess CAPE Yield per month, as
        decimals.
    """
    cape_yield = 1 / cape
    trailing_inflation = (
        consumer_price_index
        / consumer_price_index.shift(inflation_years * MONTHS_PER_YEAR)
    ) ** (1 / inflation_years) - 1
    real_bond_yield = long_interest_rate - trailing_inflation

    return pd.DataFrame(
        {
            "CAPE Yield": cape_yield,
            "Trailing Inflation": trailing_inflation,
            "Real Bond Yield": real_bond_yield,
            "Excess CAPE Yield": cape_yield - real_bond_yield,
        }
    )


def get_equity_bond_yield_gap(
    price: pd.Series, earnings: pd.Series, long_interest_rate: pd.Series
) -> pd.DataFrame:
    """
    Calculate the equity-bond yield gap: the earnings yield of the stock market minus the nominal 10-year bond yield,
    the comparison known as the Fed model.

    The comparison of the earnings yield with the nominal bond yield became known as the Fed model after the Federal
    Reserve's Humphrey-Hawkins report of July 1997. Asness (2003) showed that it compares a real yield with a nominal
    one and does not predict long-term stock returns, which the Excess CAPE Yield addresses with a real bond yield.

    - Asness, C. S. (2003). "Fight the Fed Model." The Journal of Portfolio Management, 30(1), 11-24.

    The earnings are those of the twelve months up to the period. The formula is as follows, with Equity Bond Yield
    Gap the column Equity-Bond Yield Gap:

    - Earnings Yield = Earnings / Price
    - Equity Bond Yield Gap = Earnings Yield - Long Interest Rate

    Args:
        price (pd.Series): The stock market index level.
        earnings (pd.Series): The earnings per index unit over the trailing twelve months.
        long_interest_rate (pd.Series): The nominal 10-year government bond yield as a decimal.

    Returns:
        pd.DataFrame: The Earnings Yield, Bond Yield and Equity-Bond Yield Gap, as decimals.
    """
    earnings_yield = earnings / price

    return pd.DataFrame(
        {
            "Earnings Yield": earnings_yield,
            "Bond Yield": long_interest_rate,
            "Equity-Bond Yield Gap": earnings_yield - long_interest_rate,
        }
    )
