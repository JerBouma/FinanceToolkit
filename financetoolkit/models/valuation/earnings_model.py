"""Normalized Earnings and Dividend Policy Module"""

__docformat__ = "google"

import numpy as np
import pandas as pd


def get_normalized_earnings(
    income: pd.DataFrame,
    scale: pd.DataFrame | None = None,
    window: int = 5,
    min_periods: int | None = None,
) -> pd.DataFrame:
    """
    Normalized earnings show what a company earns in a typical year of its business cycle, rather
    than in the boom or bust of the latest one.

    Damodaran (2012, chapter 22) normalizes the earnings of cyclical companies, and of companies with
    a one-off loss or windfall, in three ways: the average earnings over a cycle, which suits a company
    that has not grown over it; the average margin over the cycle applied to the current revenue; and
    the average return on capital over the cycle applied to the current capital, which both keep the
    growth of the company over the cycle. Graham and Dodd (1934) valued shares on the average earnings
    of seven to ten years for the same reason.

    The formula is as follows, with $$Earnings_t$$ and $$Scale_t$$ those of the N = `window` periods up to the
    current one and Scale the current scale:

    - Normalized Earnings = sum(t=1..N, Earnings_t) / N
    - Normalized Earnings = sum(t=1..N, Earnings_t / Scale_t) / N * Scale

    The first line is the average earnings, the second the average margin or return, with the Scale
    the revenue (for the margin) or the capital at the start of each period (for the return on
    capital). The averages take the periods with a value, at least `min_periods` of them.

    Args:
        income (pd.DataFrame): The earnings per ticker (rows) and period (columns), such as the
            operating income or the net income.
        scale (pd.DataFrame | None, optional): The revenue or capital per ticker and period the
            earnings are a margin or return on. Defaults to None, which averages the earnings
            themselves.
        window (int, optional): The number of periods of the cycle. Defaults to 5.
        min_periods (int | None, optional): The number of periods with a value the average needs.
            Defaults to None, which is the whole window.

    Returns:
        pd.DataFrame: The normalized earnings per ticker (rows) and period (columns), each period
        from the window up to it. A scale that is not positive counts as missing.

    References:
    - Damodaran, A. (2012). "Investment Valuation." Wiley, 3rd edition, chapter 22.
    - Graham, B. and Dodd, D. L. (1934). "Security Analysis." McGraw-Hill, chapter 37.
    """
    min_periods = window if min_periods is None else min_periods

    if scale is None:
        return income.T.rolling(window, min_periods=min_periods).mean().T

    scale = scale.where(scale > 0)
    ratio = (income / scale).T.rolling(window, min_periods=min_periods).mean().T

    return ratio * scale


# Three coefficients need more observations than that to leave a residual to fit on.
LINTNER_MINIMUM_OBSERVATIONS = 4
# A speed of adjustment below this is rounding noise, not a speed.
LINTNER_MINIMUM_SPEED = 1e-8


def get_lintner_dividend_model(
    dividends: pd.Series,
    earnings: pd.Series,
) -> pd.Series:
    """
    Lintner's (1956) dividend model shows the payout ratio a company aims for and how fast it moves
    its dividend towards that target when its earnings change.

    Lintner found in interviews with managers that companies have a target payout ratio and change
    the dividend only part of the way towards it each year, to avoid cuts they might have to reverse.
    Regressing the change in the dividend on the earnings and the previous dividend gives the speed
    of adjustment and the target:

        - Dividend_t - Dividend(t-1) = a + b * Earnings_t - c * Dividend(t-1) + e_t
        - Speed of Adjustment = c
        - Target Payout Ratio = b / c

    A speed close to 1 means the dividend follows the earnings each year (a residual dividend
    policy); a speed close to 0 a smooth dividend that hardly reacts. Lintner's companies had a
    speed of about 0.3 and a target payout of about 0.5. Fama and Babiak (1968) confirmed the model
    on the dividends of 392 companies.

    Args:
        dividends (pd.Series): The dividends (in total or per share) per period, as a positive amount.
        earnings (pd.Series): The earnings of the same periods on the same basis (the net income or
            the earnings per share).

    Returns:
        pd.Series: The Intercept, Earnings Coefficient, Speed of Adjustment, Target Payout Ratio,
        R Squared and Observations of the least-squares fit. Fewer than four years with both a
        dividend and earnings give NaN values. The Target Payout Ratio is NaN when the speed of
        adjustment is zero or less, or the earnings coefficient negative, as there is no target then.

    References:
    - Lintner, J. (1956). "Distribution of Incomes of Corporations Among Dividends, Retained
      Earnings, and Taxes." The American Economic Review, 46(2), 97-113.
    - Fama, E. F. and Babiak, H. (1968). "Dividend Policy: An Empirical Analysis." Journal of the
      American Statistical Association, 63(324), 1132-1161.
    """
    frame = pd.DataFrame(
        {
            "change": dividends - dividends.shift(1),
            "earnings": earnings,
            "previous": dividends.shift(1),
        }
    ).dropna()
    names = [
        "Intercept",
        "Earnings Coefficient",
        "Speed of Adjustment",
        "Target Payout Ratio",
        "R Squared",
        "Observations",
    ]

    if len(frame) < LINTNER_MINIMUM_OBSERVATIONS:
        return pd.Series([np.nan] * 5 + [len(frame)], index=names, dtype=float)

    design = np.column_stack(
        [np.ones(len(frame)), frame["earnings"], -frame["previous"]]
    )
    coefficients, *_ = np.linalg.lstsq(design, frame["change"].to_numpy(), rcond=None)
    residuals = frame["change"].to_numpy() - design @ coefficients
    total = frame["change"].to_numpy() - frame["change"].mean()
    intercept, earnings_coefficient, speed = coefficients

    return pd.Series(
        [
            intercept,
            earnings_coefficient,
            speed,
            # Only a positive speed towards a payout of zero or more gives a target a company can aim for. A steady
            # dividend leaves a speed of rounding noise around zero, which is no speed at all.
            (
                earnings_coefficient / speed
                if speed > LINTNER_MINIMUM_SPEED and earnings_coefficient >= 0
                else np.nan
            ),
            (
                1 - (residuals @ residuals) / (total @ total)
                if total @ total > 0
                else np.nan
            ),
            len(frame),
        ],
        index=names,
        dtype=float,
    )
