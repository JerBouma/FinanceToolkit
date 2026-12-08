"""Altman Module"""

__docformat__ = "google"

import pandas as pd

from financetoolkit.utilities.error_model import check_option
from financetoolkit.utilities.statistics_model import drop_non_finite


def get_working_capital_to_total_assets_ratio(
    working_capital: float | pd.Series | pd.DataFrame,
    total_assets: float | pd.Series | pd.DataFrame,
) -> float | pd.Series | pd.DataFrame:
    """
    The Working Capital to Total Assets Ratio is a financial metric used to measure a
    company's liquidity and ability to meet short-term obligations.

    It represents the proportion of a company's total assets that are financed by its
    working capital. It is the liquidity component of the Altman Z-Score, the Ohlson O-Score,
    the Springate Score and the Grover Score.

    The formula is as follows:

        - Working Capital to Total Assets Ratio = Working Capital / Total Assets

    Args:
        working_capital (float | pd.Series | pd.DataFrame): The difference between a company's current assets and
        its current liabilities.
        total_assets (float | pd.Series | pd.DataFrame): The sum of a company's current and non-current assets.

    Returns:
        float | pd.Series | pd.DataFrame: The Working Capital to Total Assets Ratio.

    Notes:
    - A ratio of less than 1 indicates that a company may have difficulty meeting its short-term obligations.
    """

    return drop_non_finite(working_capital / total_assets)


def get_retained_earnings_to_total_assets_ratio(
    retained_earnings: float | pd.Series | pd.DataFrame,
    total_assets: float | pd.Series | pd.DataFrame,
) -> float | pd.Series | pd.DataFrame:
    """
    The Retained Earnings to Total Assets Ratio shows the proportion of its assets that are
    financed by its retained earnings.

    It is a component of the Altman Z-Score and the first component (V1) of the Fulmer H-Score.

    The formula is as follows:

        - Retained Earnings to Total Assets Ratio = Retained Earnings / Total Assets

    Args:
        retained_earnings (float | pd.Series | pd.DataFrame): The portion of a company's net income that is
        not paid out as dividends.
        total_assets (float | pd.Series | pd.DataFrame): The sum of a company's current and non-current assets.

    Returns:
        float | pd.Series | pd.DataFrame: The Retained Earnings to Total Assets Ratio.

    Notes:
    - A high ratio indicates that a company has been profitable and has reinvested its earnings into the business.
    """

    return drop_non_finite(retained_earnings / total_assets)


def get_earnings_before_interest_and_taxes_to_total_assets_ratio(
    ebit: float | pd.Series | pd.DataFrame,
    total_assets: float | pd.Series | pd.DataFrame,
) -> float | pd.Series | pd.DataFrame:
    """
    The Earnings Before Interest and Taxes to Total Assets Ratio is a financial metric used to measure a company's
    profitability and the efficiency with which it uses its assets.

    The formula is as follows:

        - Earnings Before Interest and Taxes to Total Assets Ratio = EBIT / Total Assets

    Args:
        ebit (float | pd.Series | pd.DataFrame): Earnings before interest and taxes.
        total_assets (float | pd.Series | pd.DataFrame): The sum of a company's current and non-current assets.

    Returns:
        float | pd.Series | pd.DataFrame: The Earnings Before Interest and Taxes to Total Assets Ratio.

    Notes:
    - A high ratio indicates that a company is generating a high return on its assets.
    """

    return drop_non_finite(ebit / total_assets)


def get_market_value_of_equity_to_book_value_of_total_liabilities_ratio(
    market_value_of_equity: float | pd.Series | pd.DataFrame,
    total_liabilities: float | pd.Series | pd.DataFrame,
) -> float | pd.Series | pd.DataFrame:
    """
    The Market Value of Equity to Book Value of Total Liabilities Ratio shows how many times
    a company's equity covers its liabilities.

    It measures solvency.

    The formula is as follows:

        - Market Value of Equity to Book Value of Total Liabilities Ratio = Market Value of Equity / Total Liabilities

    Args:
        market_value_of_equity (float | pd.Series | pd.DataFrame): The market value of a company's equity.
        total_liabilities (float | pd.Series | pd.DataFrame): The sum of a company's current and non-current liabilities.

    Returns:
        float | pd.Series | pd.DataFrame: The Market Value of Equity to Book Value of Total Liabilities Ratio.

    Notes:
    - A ratio of less than 1 indicates that a company may have difficulty meeting its long-term obligations.
    """

    return drop_non_finite(market_value_of_equity / total_liabilities)


def get_sales_to_total_assets_ratio(
    sales: float | pd.Series | pd.DataFrame,
    total_assets: float | pd.Series | pd.DataFrame,
) -> float | pd.Series | pd.DataFrame:
    """
    The Sales to Total Assets Ratio is a financial metric used to measure a company's efficiency and the
    proportion of its assets that are used to generate sales.

    It is a component of the Altman Z-Score, the efficiency component of the Springate Score and the
    second component (V2) of the Fulmer H-Score.

    The formula is as follows:

        - Sales to Total Assets Ratio = Sales / Total Assets

    Args:
        sales (float | pd.Series | pd.DataFrame): The revenue generated by a company.
        total_assets (float | pd.Series | pd.DataFrame): The sum of a company's current and non-current assets.

    Returns:
        float | pd.Series | pd.DataFrame: The Sales to Total Assets Ratio.

    Notes:
    - A low ratio can indicate that a company is not efficiently using its assets to generate sales.
    """

    return drop_non_finite(sales / total_assets)


def get_book_value_of_equity_to_book_value_of_total_liabilities_ratio(
    book_value_of_equity: float | pd.Series | pd.DataFrame,
    total_liabilities: float | pd.Series | pd.DataFrame,
) -> float | pd.Series | pd.DataFrame:
    """
    The Book Value of Equity to Book Value of Total Liabilities Ratio measures how much of a
    company's liabilities its shareholders' equity on the balance sheet covers.

    It replaces the market value of equity in the Z'-Score (private firms), the Z''-Score
    (non-manufacturers) and the Z''-EM score (emerging markets), which do not rely on a
    share price.

    The formula is as follows:

        - Book Value of Equity to Book Value of Total Liabilities Ratio = Book Value of Equity / Total Liabilities

    Args:
        book_value_of_equity (float | pd.Series | pd.DataFrame): The shareholders' equity on the balance sheet.
        total_liabilities (float | pd.Series | pd.DataFrame): The sum of a company's current and non-current liabilities.

    Returns:
        float | pd.Series | pd.DataFrame: The Book Value of Equity to Book Value of Total Liabilities Ratio.

    Notes:
    - A negative ratio means the liabilities exceed the assets (a shareholders' deficit).
    """

    return drop_non_finite(book_value_of_equity / total_liabilities)


# The coefficients of X1 (working capital), X2 (retained earnings), X3 (EBIT), X4 (equity, at market value
# for "original" and book value otherwise) and X5 (sales), all divided by total assets except X4, which is
# divided by total liabilities, and the constant. Altman (1968) for "original", Altman (1983) for "private",
# Altman, Hartzell and Peck (1995) for "non-manufacturing" and Altman (2005) for "emerging".
ALTMAN_COEFFICIENTS = {
    "original": (1.2, 1.4, 3.3, 0.6, 1.0, 0.0),
    "private": (0.717, 0.847, 3.107, 0.420, 0.998, 0.0),
    "non-manufacturing": (6.56, 3.26, 6.72, 1.05, 0.0, 0.0),
    "emerging": (6.56, 3.26, 6.72, 1.05, 0.0, 3.25),
}

# The distress and safe cut-offs of each model: distress below the first, safe from the
# second, the grey zone in between (Altman 1968, 1983, 2000 and 2005).
ALTMAN_CUT_OFFS = {
    "original": (1.81, 2.99),
    "private": (1.23, 2.90),
    "non-manufacturing": (1.10, 2.60),
    "emerging": (4.35, 5.85),
}


def get_altman_z_score(
    working_capital_to_total_assets_ratio: float | pd.Series | pd.DataFrame,
    retained_earnings_to_total_assets_ratio: float | pd.Series | pd.DataFrame,
    earnings_before_interest_and_taxes_to_total_assets_ratio: (
        float | pd.Series | pd.DataFrame
    ),
    equity_to_total_liabilities_ratio: float | pd.Series | pd.DataFrame,
    sales_to_total_assets_ratio: float | pd.Series | pd.DataFrame | None = None,
    method: str = "original",
) -> float | pd.Series | pd.DataFrame:
    """
    The Altman Z-Score is a financial metric used to measure a company's solvency and the
    likelihood that it will go bankrupt.

    It is calculated using a combination of four or five weighted business ratios, with the
    coefficients of one of Altman's four models.

    Here $$X_1$$ is Working Capital, $$X_2$$ Retained Earnings, $$X_3$$ Earnings Before Interest and Taxes and $$X_5$$
    Sales, each divided by Total Assets. $$X_4$$ is the market value of equity to total liabilities in the original model
    (Original Z: public manufacturers, Altman 1968) and the book value of equity to total liabilities in the private model
    (Private Z: private manufacturers, Altman 1983), the non-manufacturing model (Non Manufacturing Z: non-manufacturers,
    Altman, Hartzell and Peck 1995, with no sales term) and the emerging market model (Emerging Z: emerging market
    companies, Altman 2005).

    The formulas are as follows:

        - Original Z = 1.2 * X_1 + 1.4 * X_2 + 3.3 * X_3 + 0.6 * X_4 + 1.0 * X_5
        - Private Z = 0.717 * X_1 + 0.847 * X_2 + 3.107 * X_3 + 0.420 * X_4 + 0.998 * X_5
        - Non Manufacturing Z = 6.56 * X_1 + 3.26 * X_2 + 6.72 * X_3 + 1.05 * X_4
        - Emerging Z = 3.25 + Non Manufacturing Z

    The zones are: original, distress below 1.81 and safe above 2.99; private, distress below 1.23 and safe
    above 2.90; non-manufacturing, distress below 1.10 and safe above 2.60; emerging, distress below 4.35 and
    safe above 5.85.

    Args:
        working_capital_to_total_assets_ratio (float | pd.Series | pd.DataFrame): The Working Capital to Total
        Assets Ratio.
        retained_earnings_to_total_assets_ratio (float | pd.Series | pd.DataFrame): The Retained Earnings to
        Total Assets Ratio.
        earnings_before_interest_and_taxes_to_total_assets_ratio (float | pd.Series | pd.DataFrame): The Earnings
        Before Interest and Taxes to Total Assets Ratio.
        equity_to_total_liabilities_ratio (float | pd.Series | pd.DataFrame): The Equity to Total Liabilities
        Ratio, with equity at market value for the "original" model and at book value for
        the others.
        sales_to_total_assets_ratio (float | pd.Series | pd.DataFrame | None, optional): The Sales to Total Assets
        Ratio, which the "original" and "private" models need. Defaults to None.
        method (str, optional): The variant of the Altman Z-Score. Options are: "original", "private",
            "non-manufacturing" or "emerging". Defaults to "original".

    Returns:
        float | pd.Series | pd.DataFrame: The Altman Z-Score of the chosen model.

    Raises:
        ValueError: When the model is unknown or a model with a sales term has no Sales to Total Assets Ratio.

    Notes:
    - The original 1968 Z-Score is calibrated on publicly listed manufacturing companies and uses the
    Market Value of Equity. Below the lower cut-off of each model a company is in the distress zone, above
    the upper one in the safe zone, and in between in the grey zone.
    - Altman's 1968 paper prints the discriminant function as 0.012 X1 + 0.014 X2 + 0.033 X3 +
    0.006 X4 + 0.999 X5, where X1 through X4 are entered as *percentages* and X5 as a plain
    multiple. The 1.2 / 1.4 / 3.3 / 0.6 / 1.0 restatement used here — the form Altman himself
    subsequently used — is the algebraically identical version for ratios entered as *decimals*,
    which is what every input to this function is. Mixing the two conventions (decimals against
    the 0.012-style coefficients, or percentages against these) is the classic way this model is
    mis-implemented and would understate or overstate the score by a factor of roughly 100 on the
    first four terms.
    - The Z'-Score re-estimates the original coefficients with the book value of equity in X4, so it applies
    to companies without a share price. The Z''-Score drops X5, as asset turnover differs most between
    industries, and is meant for non-manufacturers; it is the base of the Z''-EM score, whose constant of 3.25
    was set so that a score of zero or below matches a bond rated D. None of the models is meant for banks
    or insurers.
    - As with the Beneish M-Score, Piotroski F-Score, Ohlson O-Score and other models in this module,
    this is a probabilistic, not a definitive, indicator and should be combined with further
    fundamental analysis.

    References:
    - Altman, Edward I. "Financial Ratios, Discriminant Analysis and the Prediction of Corporate
    Bankruptcy." The Journal of Finance, Vol. 23, No. 4, 1968, pp. 589-609.
    - Altman, Edward I. "Corporate Financial Distress: A Complete Guide to Predicting, Avoiding, and
    Dealing with Bankruptcy." John Wiley & Sons, 1983.
    - Altman, Edward I. "Predicting Financial Distress of Companies: Revisiting the Z-Score and ZETA
    Models." Working paper, New York University, 2000.
    - Altman, Edward I., John Hartzell and Matthew Peck. "Emerging Markets Corporate Bonds: A Scoring
    System." Salomon Brothers, 1995.
    - Altman, Edward I. "An Emerging Market Credit Scoring System for Corporate Bonds." Emerging Markets
    Review, Vol. 6, No. 4, 2005, pp. 311-323.
    """
    check_option("method", method, ALTMAN_COEFFICIENTS)

    x1, x2, x3, x4, x5, constant = ALTMAN_COEFFICIENTS[method]

    score = (
        constant
        + x1 * working_capital_to_total_assets_ratio
        + x2 * retained_earnings_to_total_assets_ratio
        + x3 * earnings_before_interest_and_taxes_to_total_assets_ratio
        + x4 * equity_to_total_liabilities_ratio
    )

    if x5:
        if sales_to_total_assets_ratio is None:
            raise ValueError(
                f"The {method} Altman Z-Score needs the Sales to Total Assets Ratio."
            )
        score = score + x5 * sales_to_total_assets_ratio

    return score
