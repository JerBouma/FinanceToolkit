"""Credit Model"""

__docformat__ = "google"

import numpy as np
import pandas as pd
from scipy.optimize import brentq, fsolve
from scipy.stats import norm

# Damodaran treats a company with a market capitalization above five billion US dollars as a
# large firm in his synthetic rating tables.
LARGE_FIRM_MARKET_CAP = 5e9

# Bharath and Shumway (2008): the naive debt volatility is 5% plus a quarter of the equity
# volatility, the default risk of the debt rising with that of the equity.
NAIVE_DEBT_VOLATILITY_BASE = 0.05
NAIVE_DEBT_VOLATILITY_SLOPE = 0.25

# Vassalou and Xing (2004): the asset volatility is iterated until it changes by less than
# 1e-4 from one round to the next.
ITERATION_TOLERANCE = 1e-4
MAXIMUM_ITERATIONS = 100
TRADING_DAYS = 252

# Finger et al. (2002), CreditGrades Technical Document: the average recovery of the whole
# debt (the default barrier as a share of the debt per share), its uncertainty and the
# recovery of the debt the spread is quoted for.
CREDITGRADES_MEAN_RECOVERY = 0.5
CREDITGRADES_RECOVERY_UNCERTAINTY = 0.3
CREDITGRADES_DEBT_RECOVERY = 0.5

# Altman (2014), "Distressed and Defaulted Bonds and Bankruptcy Prediction Models", the
# median Z''-score (with the 3.25 constant of the emerging market score) of US companies of
# each S&P rating in 2013 (from Compustat, 94 Chapter 11 filings for CC/D).
ALTMAN_RATING_MEDIANS = {
    "AAA/AA+": 8.80,
    "AA/AA-": 8.40,
    "A+": 8.22,
    "A": 6.94,
    "A-": 6.12,
    "BBB+": 5.80,
    "BBB": 5.75,
    "BBB-": 5.70,
    "BB+": 5.65,
    "BB": 5.52,
    "BB-": 5.07,
    "B+": 4.81,
    "B": 4.03,
    "B-": 3.74,
    "CCC+": 2.84,
    "CCC": 2.57,
    "CCC-": 1.72,
    "CC/D": 0.05,
}


def get_merton_model(
    equity_value: float,
    equity_volatility: float,
    default_point: float,
    risk_free_rate: float,
    time_horizon: float = 1.0,
) -> pd.Series:
    """
    The default risk of a company by the Merton (1974) structural credit model: its asset
    value, distance to default, probability of default and credit spread.

    Equity is a call option on the company's assets with the debt as strike price, so the
    market value V and volatility $$sigma_V$$ of the assets, which cannot be observed, follow from
    those of the equity by solving the first two lines of the formula. The distance to default
    $$d_2$$ is the number of standard deviations the assets are above the default point after the
    time horizon, and $$N(-d_2)$$ the probability that they fall below it. The debt is the rest of
    the assets, a risk-free zero-coupon bond with face value D less a put on the assets, so its
    value and the credit spread it yields over the risk free rate are the last two lines, both
    continuously compounded, like the risk free rate the model takes (Merton, 1974); a rate
    quoted with periodic compounding, such as a Treasury yield, is converted first.

    The formula is as follows:

        - E = V * N(d_1) - D * exp(-r * T) * N(d_2)
        - sigma_E * E = N(d_1) * sigma_V * V
        - d_1 = (ln(V / D) + (r + sigma_V^2 / 2) * T) / (sigma_V * sqrt(T))
        - d_2 = d_1 - sigma_V * sqrt(T)
        - Debt Value = V - E
        - Credit Spread = -ln(Debt Value / D) / T - r

    The default point is usually set at short-term debt plus half of long-term debt (the
    KMV convention of Crosbie and Bohn, 2003), as long-term debt need not be repaid within
    the horizon.

    Referenced against:
    - FinancePy, MertonFirm.credit_spread: https://github.com/domokane/FinancePy/blob/V1.1.2/financepy/models/merton_firm.py#L124
    - FinancePy, MertonFirm.debt_value: https://github.com/domokane/FinancePy/blob/V1.1.2/financepy/models/merton_firm.py#L109

    Args:
        equity_value (float): The market value of the equity (market capitalization).
        equity_volatility (float): The annualized volatility of the equity returns.
        default_point (float): The value of the debt at which the company defaults.
        risk_free_rate (float): The annualized risk free rate.
        time_horizon (float, optional): The positive, finite horizon in years. Defaults to 1.

    Returns:
        pd.Series: The Asset Value, Asset Volatility, Default Point, Debt Value, Credit
        Spread, Distance to Default and Probability of Default. Invalid inputs, including a
        non-positive or non-finite horizon, leave the estimated values as NaN.
    """
    result = pd.Series(
        {
            "Asset Value": np.nan,
            "Asset Volatility": np.nan,
            "Default Point": default_point,
            "Debt Value": np.nan,
            "Credit Spread": np.nan,
            "Distance to Default": np.nan,
            "Probability of Default": np.nan,
        }
    )

    if (
        not np.isfinite(
            [
                equity_value,
                equity_volatility,
                default_point,
                risk_free_rate,
                time_horizon,
            ]
        ).all()
        or equity_value <= 0
        or equity_volatility <= 0
        or time_horizon <= 0
    ):
        return result

    if default_point <= 0:
        # Without debt there is no default point to fall below.
        result["Asset Value"] = equity_value
        result["Asset Volatility"] = equity_volatility
        result["Probability of Default"] = 0.0
        result["Debt Value"] = 0.0
        result["Credit Spread"] = 0.0
        return result

    root_t = np.sqrt(time_horizon)
    discount = np.exp(-risk_free_rate * time_horizon)

    def equations(variables):
        asset_value, asset_volatility = variables
        asset_value = max(asset_value, 1e-9)
        asset_volatility = max(asset_volatility, 1e-9)
        d1 = (
            np.log(asset_value / default_point)
            + (risk_free_rate + asset_volatility**2 / 2) * time_horizon
        ) / (asset_volatility * root_t)
        d2 = d1 - asset_volatility * root_t
        return [
            (asset_value * norm.cdf(d1) - default_point * discount * norm.cdf(d2))
            / equity_value
            - 1,
            norm.cdf(d1)
            * asset_volatility
            * asset_value
            / (equity_volatility * equity_value)
            - 1,
        ]

    start = [
        equity_value + default_point,
        equity_volatility * equity_value / (equity_value + default_point),
    ]
    solution, _, converged, _ = fsolve(equations, start, full_output=True)

    if converged != 1:
        return result

    asset_value, asset_volatility = solution
    distance = (
        np.log(asset_value / default_point)
        + (risk_free_rate - asset_volatility**2 / 2) * time_horizon
    ) / (asset_volatility * root_t)

    result["Asset Value"] = asset_value
    result["Asset Volatility"] = asset_volatility
    result["Distance to Default"] = distance
    result["Probability of Default"] = norm.cdf(-distance)

    # The debt is worth what the assets are worth beyond the equity, which the solution
    # values at the market capitalization.
    debt_value = asset_value - equity_value
    result["Debt Value"] = debt_value
    if debt_value > 0:
        result["Credit Spread"] = (
            -np.log(debt_value / default_point) / time_horizon - risk_free_rate
        )

    return result


def get_synthetic_rating(
    interest_coverage_ratio: float, rating_table: pd.DataFrame
) -> tuple[str, float]:
    """
    The bond rating and default spread that an interest coverage ratio (EBIT divided by
    interest expense) maps to in a synthetic rating table (Damodaran).

    Args:
        interest_coverage_ratio (float): The interest coverage ratio. Infinity (no interest
            expense) maps to the best rating; a ratio below the table's lowest bound maps to
            the worst.
        rating_table (pd.DataFrame): The table of one firm type, with the Lower and Upper
            bound of the ratio, the Rating and the Default Spread per rating.

    Returns:
        tuple[str, float]: The rating and its default spread; ("", NaN) for a missing ratio.
    """
    if interest_coverage_ratio is None or np.isnan(interest_coverage_ratio):
        return "", np.nan

    table = rating_table.sort_values("Lower")
    # Clipped to the table's range, as a ratio outside it (a large operating loss, or no
    # interest expense at all) belongs to the worst or best rating.
    ratio = float(
        np.clip(
            interest_coverage_ratio,
            float(table["Lower"].min()),
            float(table["Upper"].max()),
        )
    )
    match = table[table["Lower"] <= ratio].iloc[-1]

    return str(match["Rating"]), float(match["Default Spread"])


def get_merton_recovery_rate(
    asset_value: float,
    asset_volatility: float,
    default_point: float,
    risk_free_rate: float,
    time_horizon: float = 1.0,
) -> float:
    """
    The share of the debt the Merton (1974) model expects to be recovered when the company
    defaults: the average asset value below the default point at the horizon, as a share of
    the default point, under the risk-neutral measure.

    The formula (Hull, Options, Futures and Other Derivatives, chapter on credit risk) is as
    follows:

    - Recovery Rate = V * exp(r * T) * N(-d_1) / (D * N(-d_2))
    - d_1 = (ln(V / D) + (r + sigma_V^2 / 2) * T) / (sigma_V * sqrt(T))
    - d_2 = d_1 - sigma_V * sqrt(T)

    Args:
        asset_value (float): The market value of the assets.
        asset_volatility (float): The annualized volatility of the assets.
        default_point (float): The value of the debt at which the company defaults.
        risk_free_rate (float): The continuously compounded risk free rate.
        time_horizon (float, optional): The horizon in years. Defaults to 1.

    Returns:
        float: The recovery rate as a decimal; NaN for invalid inputs or a probability of
        default too small to have a recovery.
    """
    if (
        not np.isfinite(
            [asset_value, asset_volatility, default_point, risk_free_rate, time_horizon]
        ).all()
        or asset_value <= 0
        or asset_volatility <= 0
        or default_point <= 0
        or time_horizon <= 0
    ):
        return np.nan

    d1 = (
        np.log(asset_value / default_point)
        + (risk_free_rate + asset_volatility**2 / 2) * time_horizon
    ) / (asset_volatility * np.sqrt(time_horizon))
    d2 = d1 - asset_volatility * np.sqrt(time_horizon)
    default_probability = norm.cdf(-d2)

    if default_probability < 1e-300:  # noqa: PLR2004
        return np.nan

    return float(
        asset_value
        * np.exp(risk_free_rate * time_horizon)
        * norm.cdf(-d1)
        / (default_point * default_probability)
    )


def get_naive_distance_to_default(
    equity_value: float,
    equity_volatility: float,
    face_value_of_debt: float,
    past_return: float,
    time_horizon: float = 1.0,
) -> pd.Series:
    """
    The naive distance to default of Bharath and Shumway (2008): the Merton model without
    solving for the asset value and volatility, which forecasts default as well as the
    solved model does.

    The formula is as follows:

    - Asset Value = E + F
    - Debt Volatility = 0.05 + 0.25 * sigma_E
    - Asset Volatility = E / (E + F) * sigma_E + F / (E + F) * Debt Volatility
    - Distance to Default = (ln((E + F) / F) + (mu - Asset Volatility^2 / 2) * T) /
      (Asset Volatility * sqrt(T))
    - Probability of Default = N(-Distance to Default)

    where E is the market value of the equity, F the face value of the debt (the default
    point), $$sigma_E$$ the annualized equity volatility, $$mu$$ the stock's return over the past year,
    the expected return of the assets, and N the standard normal cumulative distribution
    function.

    - Bharath, S.T. and Shumway, T. (2008). "Forecasting Default with the Merton Distance to
      Default Model." The Review of Financial Studies, 21(3), 1339-1369.

    Args:
        equity_value (float): The market value of the equity (market capitalization).
        equity_volatility (float): The annualized volatility of the equity returns.
        face_value_of_debt (float): The face value of the debt, the default point.
        past_return (float): The stock's return over the past year, as a decimal.
        time_horizon (float, optional): The horizon in years. Defaults to 1.

    Returns:
        pd.Series: The Asset Value, Asset Volatility, Distance to Default and Probability of
        Default; NaN for invalid inputs.
    """
    result = pd.Series(
        {
            "Asset Value": np.nan,
            "Asset Volatility": np.nan,
            "Distance to Default": np.nan,
            "Probability of Default": np.nan,
        }
    )
    if (
        not np.isfinite(
            [
                equity_value,
                equity_volatility,
                face_value_of_debt,
                past_return,
                time_horizon,
            ]
        ).all()
        or equity_value <= 0
        or equity_volatility <= 0
        or face_value_of_debt <= 0
        or time_horizon <= 0
    ):
        return result

    asset_value = equity_value + face_value_of_debt
    debt_volatility = (
        NAIVE_DEBT_VOLATILITY_BASE + NAIVE_DEBT_VOLATILITY_SLOPE * equity_volatility
    )
    asset_volatility = (
        equity_value / asset_value * equity_volatility
        + face_value_of_debt / asset_value * debt_volatility
    )
    distance = (
        np.log(asset_value / face_value_of_debt)
        + (past_return - asset_volatility**2 / 2) * time_horizon
    ) / (asset_volatility * np.sqrt(time_horizon))

    result["Asset Value"] = asset_value
    result["Asset Volatility"] = asset_volatility
    result["Distance to Default"] = distance
    result["Probability of Default"] = norm.cdf(-distance)

    return result


def get_merton_equity_value(
    asset_value: float,
    default_point: float,
    risk_free_rate: float,
    asset_volatility: float,
    time_horizon: float = 1.0,
) -> float:
    """
    The value of the equity as a call on the assets in the Merton (1974) model.

    The formula is as follows:

    - E = V * N(d_1) - D * exp(-r * T) * N(d_2)
    - d_1 = (ln(V / D) + (r + sigma_V^2 / 2) * T) / (sigma_V * sqrt(T))
    - d_2 = d_1 - sigma_V * sqrt(T)

    Args:
        asset_value (float): The market value of the assets.
        default_point (float): The value of the debt at which the company defaults.
        risk_free_rate (float): The continuously compounded risk free rate.
        asset_volatility (float): The annualized volatility of the assets.
        time_horizon (float, optional): The horizon in years. Defaults to 1.

    Returns:
        float: The equity value.
    """
    spread = asset_volatility * np.sqrt(time_horizon)
    d1 = (
        np.log(asset_value / default_point)
        + (risk_free_rate + asset_volatility**2 / 2) * time_horizon
    ) / spread

    return float(
        asset_value * norm.cdf(d1)
        - default_point * np.exp(-risk_free_rate * time_horizon) * norm.cdf(d1 - spread)
    )


def get_merton_asset_value(
    equity_value: float,
    default_point: float,
    risk_free_rate: float,
    asset_volatility: float,
    time_horizon: float = 1.0,
) -> float:
    """
    The asset value at which the Merton (1974) call on the assets is worth the equity:
    the V that solves the equity value equation of `get_merton_equity_value` for a given asset
    volatility.

    The call is worth at most V and at least V - D e^(-rT), so V lies between E and
    E + D e^(-rT), where the root is found; at the upper end (debt too small to have any
    option value) the asset value is E + D e^(-rT).

    Args:
        equity_value (float): The market value of the equity.
        default_point (float): The value of the debt at which the company defaults.
        risk_free_rate (float): The continuously compounded risk free rate.
        asset_volatility (float): The annualized volatility of the assets.
        time_horizon (float, optional): The horizon in years. Defaults to 1.

    Returns:
        float: The asset value; NaN for invalid inputs.
    """
    if (
        not np.isfinite(
            [
                equity_value,
                default_point,
                risk_free_rate,
                asset_volatility,
                time_horizon,
            ]
        ).all()
        or equity_value <= 0
        or default_point <= 0
        or asset_volatility <= 0
        or time_horizon <= 0
    ):
        return np.nan

    discounted_debt = default_point * np.exp(-risk_free_rate * time_horizon)
    lower = equity_value
    # Slightly past E + D e^(-rT), as a company whose debt is tiny next to its equity is
    # worth that sum to the last digit, where the call is worth E itself.
    upper = (equity_value + discounted_debt) * (1 + 1e-9)

    if (
        get_merton_equity_value(
            upper, default_point, risk_free_rate, asset_volatility, time_horizon
        )
        <= equity_value
    ):
        return equity_value + discounted_debt

    return float(
        brentq(
            lambda asset_value: get_merton_equity_value(
                asset_value,
                default_point,
                risk_free_rate,
                asset_volatility,
                time_horizon,
            )
            - equity_value,
            lower,
            upper,
            xtol=1e-12 * upper,
        )
    )


def get_iterative_merton_model(
    equity_values: pd.Series,
    default_point: float,
    risk_free_rates: pd.Series,
    time_horizon: float = 1.0,
) -> pd.Series:
    """
    The Merton (1974) model solved on a year of daily equity values instead of one day (the
    iterative procedure of the KMV model, as in Vassalou and Xing, 2004): the asset value of
    every day follows from that day's equity value, and the asset volatility from the asset
    values, repeated until the volatility no longer changes.

    The procedure starts with $$sigma_V = sigma_E * E / (E + D)$$, with $$sigma_E$$ the annualized
    volatility of the daily equity returns and E and D the latest equity value and default
    point. It solves the first line for the asset value $$V_t$$ on every day t (with that day's
    equity value $$E_t$$ and risk free rate $$r_t$$), sets $$sigma_V$$ to the annualized standard deviation
    of the daily log returns of $$V_t$$ (the second line) and repeats until $$sigma_V$$ changes by less
    than 0.0001. $$mu$$ is the drift of the assets, and the distance to default uses the latest V.

    The formula is as follows:

    - E_t = V_t * N(d_1) - D * exp(-r_t * T) * N(d_2)
    - sigma_V = sqrt(252) * std(ln(V_t / V_{t-1}))
    - mu = 252 * mean(ln(V_t / V_{t-1})) + sigma_V^2 / 2
    - Distance to Default = (ln(V / D) + (mu - sigma_V^2 / 2) * T) / (sigma_V * sqrt(T))
    - Probability of Default = N(-Distance to Default)

    The drift is the assets' own expected return (the physical measure), as in Vassalou and
    Xing, so the probability is an actual rather than a risk-neutral one.

    - Crosbie, P. and Bohn, J. (2003). "Modeling Default Risk." Moody's KMV.
    - Vassalou, M. and Xing, Y. (2004). "Default Risk in Equity Returns." The Journal of
      Finance, 59(2), 831-868.

    Args:
        equity_values (pd.Series): The daily market values of the equity over (about) a
            year, in time order.
        default_point (float): The value of the debt at which the company defaults.
        risk_free_rates (pd.Series): The continuously compounded risk free rate on the same
            days.
        time_horizon (float, optional): The horizon in years. Defaults to 1.

    Returns:
        pd.Series: The Asset Value (of the latest day), Asset Volatility, Asset Drift,
        Distance to Default and Probability of Default; NaN when fewer than 60 days have an
        equity value, the default point is not positive or the iteration does not converge.
    """
    result = pd.Series(
        {
            "Asset Value": np.nan,
            "Asset Volatility": np.nan,
            "Asset Drift": np.nan,
            "Distance to Default": np.nan,
            "Probability of Default": np.nan,
        }
    )
    data = pd.DataFrame({"Equity": equity_values, "Rate": risk_free_rates}).dropna()
    data = data[data["Equity"] > 0]

    if (
        len(data) < 60  # noqa: PLR2004
        or not np.isfinite([default_point, time_horizon]).all()
        or default_point <= 0
        or time_horizon <= 0
    ):
        return result

    equity = data["Equity"].to_numpy(dtype=float)
    rates = data["Rate"].to_numpy(dtype=float)
    equity_volatility = np.std(np.diff(np.log(equity)), ddof=1) * np.sqrt(TRADING_DAYS)
    asset_volatility = equity_volatility * equity[-1] / (equity[-1] + default_point)
    asset_values = equity + default_point

    for _ in range(MAXIMUM_ITERATIONS):
        asset_values = np.array(
            [
                get_merton_asset_value(
                    value, default_point, rate, asset_volatility, time_horizon
                )
                for value, rate in zip(equity, rates, strict=True)
            ]
        )
        log_returns = np.diff(np.log(asset_values))
        updated = np.std(log_returns, ddof=1) * np.sqrt(TRADING_DAYS)

        if not np.isfinite(updated) or updated <= 0:
            return result

        converged = abs(updated - asset_volatility) < ITERATION_TOLERANCE
        asset_volatility = updated

        if converged:
            break
    else:
        return result

    drift = np.mean(log_returns) * TRADING_DAYS + asset_volatility**2 / 2
    distance = (
        np.log(asset_values[-1] / default_point)
        + (drift - asset_volatility**2 / 2) * time_horizon
    ) / (asset_volatility * np.sqrt(time_horizon))

    result["Asset Value"] = asset_values[-1]
    result["Asset Volatility"] = asset_volatility
    result["Asset Drift"] = drift
    result["Distance to Default"] = distance
    result["Probability of Default"] = norm.cdf(-distance)

    return result


def get_black_cox_default_probability(
    asset_value: float,
    asset_volatility: float,
    barrier: float,
    drift: float,
    time_horizon: float = 1.0,
) -> float:
    """
    The probability that the assets fall to a default barrier at any time before the
    horizon, the first passage model of Black and Cox (1976), where the Merton (1974) model
    only looks at the horizon itself.

    The formula is as follows:

    - x = ln(V / K)
    - nu = mu - sigma_V^2 / 2
    - Probability of Default = N((-x - nu * T) / (sigma_V * sqrt(T))) +
      (K / V)^(2 * nu / sigma_V^2) * N((-x + nu * T) / (sigma_V * sqrt(T)))

    the probability that a Brownian motion with drift ν and volatility σ_V, starting at x,
    reaches zero before T (by the reflection principle). With the risk free rate as μ it is
    the risk-neutral probability; it is at least the Merton probability, as every path that
    ends below the barrier has crossed it.

    - Black, F. and Cox, J.C. (1976). "Valuing Corporate Securities: Some Effects of Bond
      Indenture Provisions." The Journal of Finance, 31(2), 351-367.

    Args:
        asset_value (float): The market value of the assets.
        asset_volatility (float): The annualized volatility of the assets.
        barrier (float): The asset value at which the company defaults.
        drift (float): The expected return of the assets (continuously compounded).
        time_horizon (float, optional): The horizon in years. Defaults to 1.

    Returns:
        float: The probability of default as a decimal; 1 when the assets are at or below
        the barrier, NaN for invalid inputs.
    """
    if (
        not np.isfinite(
            [asset_value, asset_volatility, barrier, drift, time_horizon]
        ).all()
        or asset_value <= 0
        or asset_volatility <= 0
        or barrier <= 0
        or time_horizon <= 0
    ):
        return np.nan

    if asset_value <= barrier:
        return 1.0

    distance = np.log(asset_value / barrier)
    nu = drift - asset_volatility**2 / 2
    spread = asset_volatility * np.sqrt(time_horizon)

    return float(
        norm.cdf((-distance - nu * time_horizon) / spread)
        + (barrier / asset_value) ** (2 * nu / asset_volatility**2)
        * norm.cdf((-distance + nu * time_horizon) / spread)
    )


def get_creditgrades_model(
    share_price: float,
    equity_volatility: float,
    debt_per_share: float,
    risk_free_rate: float,
    time_horizon: float = 5.0,
    mean_recovery: float = CREDITGRADES_MEAN_RECOVERY,
    recovery_uncertainty: float = CREDITGRADES_RECOVERY_UNCERTAINTY,
    debt_recovery: float = CREDITGRADES_DEBT_RECOVERY,
) -> pd.Series:
    """
    The survival probability and credit spread of the CreditGrades model (Finger et al.,
    2002): a first passage model whose default barrier, the share of the debt recovered, is
    uncertain, so default can come as a surprise and short-term spreads are not zero.

    The formulas are as follows:

    - sigma = sigma_S * S / (S + L * D)
    - d = (S + L * D) / (L * D) * exp(lambda^2)
    - A(t) = sqrt(sigma^2 * t + lambda^2)
    - Survival(t) = N(-A(t) / 2 + ln(d) / A(t)) - d * N(-A(t) / 2 - ln(d) / A(t))
    - xi = lambda^2 / sigma^2
    - z = sqrt(1 / 4 + 2 * r / sigma^2)
    - G(u) = d^(z + 1 / 2) * N(-ln(d) / (sigma * sqrt(u)) - z * sigma * sqrt(u)) +
      d^(-z + 1 / 2) * N(-ln(d) / (sigma * sqrt(u)) + z * sigma * sqrt(u))
    - H(t) = exp(r * xi) * (G(t + xi) - G(xi))
    - Credit Spread = r * (1 - R) * (1 - Survival(0) + H(t)) /
      (Survival(0) - Survival(t) * exp(-r * t) - H(t))

    where $$sigma$$ is the asset volatility, S the share price, $$sigma_S$$ its volatility, D the debt
    per share, L the mean recovery of the debt (the barrier is L D), $$lambda$$ the uncertainty of
    that recovery, R the recovery of
    the debt the spread is for and r the risk free rate. The spread is the premium of a
    credit default swap of maturity t, continuously compounded.

    - Finger, C.C., Finkelstein, V., Lardy, J.-P., Pan, G., Ta, T. and Tierney, J. (2002).
      "CreditGrades Technical Document." RiskMetrics Group.

    Args:
        share_price (float): The share price.
        equity_volatility (float): The annualized volatility of the share price.
        debt_per_share (float): The debt per share.
        risk_free_rate (float): The continuously compounded risk free rate.
        time_horizon (float, optional): The maturity t in years. Defaults to 5, the most
            traded credit default swap.
        mean_recovery (float, optional): The mean recovery L of the whole debt. Defaults to
            0.5.
        recovery_uncertainty (float, optional): The standard deviation λ of the recovery.
            Defaults to 0.3.
        debt_recovery (float, optional): The recovery R of the debt the spread is for.
            Defaults to 0.5.

    Returns:
        pd.Series: The Asset Volatility, Survival Probability (to the horizon), Probability
        of Default and Credit Spread; NaN for invalid inputs.
    """
    result = pd.Series(
        {
            "Asset Volatility": np.nan,
            "Survival Probability": np.nan,
            "Probability of Default": np.nan,
            "Credit Spread": np.nan,
        }
    )
    values = [
        share_price,
        equity_volatility,
        debt_per_share,
        risk_free_rate,
        time_horizon,
        mean_recovery,
        recovery_uncertainty,
        debt_recovery,
    ]
    if (
        not np.isfinite(values).all()
        or share_price <= 0
        or equity_volatility <= 0
        or debt_per_share <= 0
        or time_horizon <= 0
        or mean_recovery <= 0
        or recovery_uncertainty <= 0
        or risk_free_rate <= 0
    ):
        return result

    barrier = mean_recovery * debt_per_share
    sigma = equity_volatility * share_price / (share_price + barrier)
    d = (share_price + barrier) / barrier * np.exp(recovery_uncertainty**2)
    log_d = np.log(d)

    survival_now = get_creditgrades_survival(log_d, d, recovery_uncertainty, sigma, 0.0)
    survival = get_creditgrades_survival(
        log_d, d, recovery_uncertainty, sigma, time_horizon
    )
    xi = recovery_uncertainty**2 / sigma**2
    z = np.sqrt(0.25 + 2 * risk_free_rate / sigma**2)
    h = np.exp(risk_free_rate * xi) * (
        get_creditgrades_g(log_d, d, z, sigma, time_horizon + xi)
        - get_creditgrades_g(log_d, d, z, sigma, xi)
    )
    spread = (
        risk_free_rate
        * (1 - debt_recovery)
        * (1 - survival_now + h)
        / (survival_now - survival * np.exp(-risk_free_rate * time_horizon) - h)
    )

    result["Asset Volatility"] = sigma
    result["Survival Probability"] = survival
    result["Probability of Default"] = 1 - survival
    result["Credit Spread"] = spread

    return result


def get_creditgrades_survival(
    log_d: float, d: float, recovery_uncertainty: float, sigma: float, time: float
) -> float:
    """
    The CreditGrades survival probability to a time t:
    $$N(-A / 2 + ln(d) / A) - d * N(-A / 2 - ln(d) / A)$$ with $$A^2 = sigma^2 * t + lambda^2$$ (see
    `get_creditgrades_model`).

    Args:
        log_d (float): ln(d).
        d (float): The distance to the barrier, (S + L D) / (L D) e^(λ²).
        recovery_uncertainty (float): λ.
        sigma (float): The asset volatility.
        time (float): The time t in years.

    Returns:
        float: The survival probability.
    """
    a = np.sqrt(sigma**2 * time + recovery_uncertainty**2)

    return float(norm.cdf(-a / 2 + log_d / a) - d * norm.cdf(-a / 2 - log_d / a))


def get_creditgrades_g(
    log_d: float, d: float, z: float, sigma: float, time: float
) -> float:
    """
    The function $$G(u)$$ of the CreditGrades spread (see `get_creditgrades_model`).

    Args:
        log_d (float): ln(d).
        d (float): The distance to the barrier.
        z (float): √(1/4 + 2r/σ²).
        sigma (float): The asset volatility.
        time (float): The time u in years.

    Returns:
        float: G(u).
    """
    root = sigma * np.sqrt(time)

    return float(
        d ** (z + 0.5) * norm.cdf(-log_d / root - z * root)
        + d ** (-z + 0.5) * norm.cdf(-log_d / root + z * root)
    )


def get_altman_rating_equivalent(z_score: float) -> str:
    """
    The S&P rating whose median Z''-score is nearest to a company's emerging market score
    (Z''-EM, the Z''-score plus 3.25), the bond rating equivalent of Altman (2005).

    The medians are those of US companies per rating in 2013 (Altman, 2014), and a score
    belongs to the rating whose median is nearest, so the boundaries lie halfway between the
    medians of neighbouring ratings.

    - Altman, E.I. (2005). "An Emerging Market Credit Scoring System for Corporate Bonds."
      Emerging Markets Review, 6(4), 311-323.
    - Altman, E.I. (2014). "Distressed and Defaulted Bonds and Bankruptcy Prediction
      Models", the US bond rating equivalents of the Z''-score model.

    Args:
        z_score (float): The Z''-EM score.

    Returns:
        str: The rating equivalent, such as "BBB+", or "" for a missing score.
    """
    if z_score is None or not np.isfinite(z_score):
        return ""

    ratings = list(ALTMAN_RATING_MEDIANS)
    medians = np.array(list(ALTMAN_RATING_MEDIANS.values()))

    return ratings[int(np.argmin(np.abs(medians - z_score)))]
