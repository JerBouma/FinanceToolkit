"""Peer Comparison Model"""

__docformat__ = "google"

from collections.abc import Sequence

import numpy as np
import pandas as pd

# The metrics of the peer comparison that are valuation multiples, which are averaged with the
# harmonic mean of the positive values rather than the arithmetic mean.
VALUATION_MULTIPLES = (
    "Price-to-Earnings",
    "EV-to-EBITDA",
    "Price-to-Book",
    "Price-to-Sales",
)


def get_latest_values(frame: pd.DataFrame | pd.Series) -> pd.Series:
    """
    The latest reported value per ticker of a ratio (tickers by periods).

    Args:
        frame (pd.DataFrame | pd.Series): The ratio per ticker (rows) and period (columns).

    Returns:
        pd.Series: The last non-missing value per ticker.
    """
    if isinstance(frame, pd.Series):
        frame = frame.to_frame().T
    # A ratio that could not be calculated arrives without periods.
    if frame.columns.empty:
        return pd.Series(np.nan, index=frame.index)
    return frame.ffill(axis=1).iloc[:, -1]


def get_harmonic_mean(values: pd.Series) -> float:
    """
    The harmonic mean of the positive values, the average of a valuation multiple.

    A multiple divides a price by a fundamental, so its arithmetic mean is dominated by the
    companies with the smallest earnings (or book value, or sales), such as a
    Price-to-Earnings ratio of 200 on earnings close to zero. The harmonic mean is the
    inverse of the average yield (the fundamental divided by the price), where these
    companies weigh no more than others, and both papers below prefer it over the arithmetic
    mean. Negative multiples, from losses or a negative book value, say nothing about the
    price paid and are left out.

    For more information, see the following papers:

    - Baker, M. and Ruback, R.S. (1999). "Estimating Industry Multiples." Working paper,
      Harvard University.
    - Liu, J., Nissim, D. and Thomas, J. (2002). "Equity Valuation Using Multiples."
      Journal of Accounting Research, 40(1), 135-172.

    Args:
        values (pd.Series): The multiples.

    Returns:
        float: The harmonic mean of the positive values, or NaN when there are none.
    """
    positive = values[values > 0]
    return float(len(positive) / (1 / positive).sum()) if not positive.empty else np.nan


def get_peer_comparison(
    metrics: pd.DataFrame,
    company: str,
    peers: list[str],
    multiples: Sequence[str] = VALUATION_MULTIPLES,
) -> pd.DataFrame:
    """
    Compare a company with its peers on every metric: its value, the peers' median and
    mean, and its percentile among them (the share of peers with a lower value).

    The Peer Mean of a valuation multiple is the harmonic mean of the positive values (see
    `get_harmonic_mean`), the standard way to average multiples; for the other metrics it is
    the arithmetic mean. The Peer Median and Percentile use all values.

    Args:
        metrics (pd.DataFrame): The latest value per ticker (rows) and metric (columns).
        company (str): The company to compare.
        peers (list[str]): Its peers, in any case; a peer listed twice counts once.
        multiples (Sequence[str], optional): The metrics that are valuation multiples (a
            price divided by a fundamental). Defaults to the Price-to-Earnings, EV-to-EBITDA,
            Price-to-Book and Price-to-Sales ratios.

    Returns:
        pd.DataFrame: Per metric the Company value, Peer Median, Peer Mean, Percentile and the
        number of Peers with a value.
    """
    # Tickers are upper case in the metrics (as the Toolkit writes them), and a peer listed
    # twice is one peer.
    peer_tickers = dict.fromkeys(peer.strip().upper() for peer in peers)
    peer_values = metrics.reindex([peer for peer in peer_tickers if peer != company])
    company_values = (
        metrics.loc[company]
        if company in metrics.index
        else pd.Series(float("nan"), index=metrics.columns)
    )

    rows = {}
    for metric in metrics.columns:
        values = pd.to_numeric(peer_values[metric], errors="coerce").dropna()
        value = pd.to_numeric(company_values[metric], errors="coerce")
        # The median and means of no values are NaN, as is the percentile of no company value.
        rows[metric] = {
            "Company": value,
            "Peer Median": values.median(),
            "Peer Mean": (
                get_harmonic_mean(values) if metric in multiples else values.mean()
            ),
            "Percentile": (
                float((values < value).mean()) if pd.notna(value) else float("nan")
            ),
            "Peers": float(len(values)),
        }

    return pd.DataFrame(rows).T


def get_relative_valuation_regression(
    multiple: pd.Series,
    fundamentals: pd.DataFrame,
) -> tuple[pd.Series, pd.Series]:
    """
    The multiple each company would trade at given its fundamentals, from a cross-sectional
    regression of a valuation multiple on those fundamentals across the companies.

    Damodaran (2012, chapters 18 to 20) regresses the multiple of every company in a market or
    sector on the fundamentals that drive it in the discounted cash flow model (growth, payout,
    risk and, for book and sales multiples, the return on equity or the margin). The fitted
    multiple is what the market pays for those fundamentals on average, so a company trading
    below it is cheap relative to the others:

        - Multiple_i = a + b_1 * Fundamental_1,i + ... + b_k * Fundamental_k,i + e_i
        - Predicted Multiple_i = a + b_1 * Fundamental_1,i + ... + b_k * Fundamental_k,i
        - Mispricing_i = (Multiple_i - Predicted Multiple_i) / Predicted Multiple_i

    Args:
        multiple (pd.Series): The multiple per company.
        fundamentals (pd.DataFrame): The fundamentals per company (rows), one per column.

    Returns:
        tuple[pd.Series, pd.Series]: The predicted multiple per company (NaN for a company
        without every value), and the Intercept, a coefficient per fundamental, the R Squared and
        the Observations. With no more companies than coefficients plus one, every value but the
        Observations is NaN.

    References:
    - Damodaran, A. (2012). "Investment Valuation." Wiley, 3rd edition, chapters 18 to 20.
    """
    data = pd.concat([multiple.rename("_multiple"), fundamentals], axis=1).dropna()
    names = ["Intercept", *fundamentals.columns, "R Squared", "Observations"]
    predicted = pd.Series(np.nan, index=multiple.index, dtype=float)

    # A fit needs a residual degree of freedom beyond the coefficients.
    if len(data) <= fundamentals.shape[1] + 1:
        return predicted, pd.Series(
            [np.nan] * (len(names) - 1) + [len(data)], index=names, dtype=float
        )

    design = np.column_stack([np.ones(len(data)), data[fundamentals.columns]])
    target = data["_multiple"].to_numpy()
    coefficients, *_ = np.linalg.lstsq(design, target, rcond=None)
    residuals = target - design @ coefficients
    total = target - target.mean()
    r_squared = (
        1 - (residuals @ residuals) / (total @ total) if total @ total > 0 else np.nan
    )

    complete = fundamentals.dropna().index
    predicted.loc[complete] = coefficients[0] + fundamentals.loc[
        complete
    ].to_numpy() @ (coefficients[1:])

    return predicted, pd.Series(
        [*coefficients, r_squared, len(data)], index=names, dtype=float
    )
