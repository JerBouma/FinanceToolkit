"""Labour Market Model"""

__docformat__ = "google"

import numpy as np
import pandas as pd

# The Sahm rule compares the three-month average with its low over the twelve months before.
SAHM_AVERAGE_MONTHS = 3
SAHM_LOOKBACK_MONTHS = 12


def get_sahm_rule(
    unemployment_rate: pd.Series, threshold: float = 0.005
) -> pd.DataFrame:
    """
    Calculate the Sahm rule recession indicator: how far the three-month average unemployment rate has risen above
    its low of the previous twelve months, a recession signal at 0.5 percentage points.

    Sahm (2019) found that every US recession since 1970 began within a few months of the three-month average
    unemployment rate rising 0.5 percentage points above its low of the previous year, with no false signal over
    that period outside recessions.

    - Sahm, C. (2019). "Direct Stimulus Payments to Individuals." In Recession Ready: Fiscal Policies to Stabilize
      the American Economy, The Hamilton Project and the Washington Center for Equitable Growth.

    The Prior Low is the lowest Three Month Average of the twelve months before ($$t - 12$$ to $$t - 1$$), and the
    Recession Signal is 1 when the Sahm Rule reaches `threshold` and 0 otherwise. The formula is as follows:

    - Three Month Average = (Unemployment Rate + Unemployment Rate(t-1) + Unemployment Rate(t-2)) / 3
    - Prior Low = Min(Three Month Average(t-1), 12)
    - Sahm Rule = Three Month Average - Prior Low
    - Recession Signal = 1 if Sahm Rule >= `threshold`
    - Recession Signal = 0 if Sahm Rule < `threshold`

    $$min(X, 12)$$ is the lowest value of X over 12 months. The Three Month Average and Prior Low are the columns
    Three-Month Average and Prior Twelve-Month Low.

    The low excludes the current month, so the indicator turns negative when the average falls to a new low. A
    month without a figure is left out of the three-month average, which then covers the other two months.

    Args:
        unemployment_rate (pd.Series): The monthly unemployment rate as a decimal (0.041 for 4.1%), indexed by
            consecutive months.
        threshold (float, optional): The rise that signals a recession, as a decimal. Defaults to 0.005
            (0.5 percentage points).

    Returns:
        pd.DataFrame: The Three-Month Average, Prior Twelve-Month Low, Sahm Rule and Recession Signal per month,
        empty (NaN) until fifteen months of data are available.
    """
    # A month without a figure (the US October 2025, not published during the government
    # shutdown) is averaged over the other two months, as the St. Louis Fed does.
    # Only within the figures published: from the third one up to the last one, so the
    # months after the latest release are not averaged over the two before them.
    published = (
        unemployment_rate.notna().cumsum() >= SAHM_AVERAGE_MONTHS
    ) & unemployment_rate.bfill().notna()
    three_month_average = (
        unemployment_rate.rolling(
            SAHM_AVERAGE_MONTHS, min_periods=SAHM_AVERAGE_MONTHS - 1
        )
        .mean()
        .where(published)
    )
    prior_low = three_month_average.shift(1).rolling(SAHM_LOOKBACK_MONTHS).min()
    # Rounded to 12 decimals: 0.043 - 0.038 is 0.00499999... in floating point, which would
    # miss a rise of exactly 0.5 percentage points and show an unchanged rate as -7e-18.
    sahm_rule = (three_month_average - prior_low).round(12)
    recession_signal = (sahm_rule >= threshold).astype(float).where(sahm_rule.notna())

    return pd.DataFrame(
        {
            "Three-Month Average": three_month_average,
            "Prior Twelve-Month Low": prior_low,
            "Sahm Rule": sahm_rule,
            "Recession Signal": recession_signal,
        }
    )


# A regression line needs a third observation to leave a residual.
MINIMUM_OKUN_OBSERVATIONS = 3


def get_okuns_law(
    unemployment_change: pd.Series,
    output_growth: pd.Series,
    window: int | None = None,
) -> pd.DataFrame:
    """
    Calculate Okun's law: how many percentage points the unemployment rate moves for each percentage point of real
    GDP growth, from a regression of the change in the unemployment rate on output growth.

    Okun (1962) found that US unemployment rose by about a third of a point for every point output grew less than its
    potential. Ball, Leigh and Loungani (2017) estimate the difference version of the law for twenty advanced economies
    and find it holds in every one of them, with coefficients from about -0.15 (Japan) to -0.85 (Spain) that differ
    with the labour market institutions of each country.

    - Okun, A. M. (1962). "Potential GNP: Its Measurement and Significance." Proceedings of the Business and
      Economic Statistics Section of the American Statistical Association, 98-104.
    - Ball, L., Leigh, D., & Loungani, P. (2017). "Okun's Law: Fit at 50?" Journal of Money, Credit and Banking,
      49(7), 1413-1441.

    The formula is as follows, with Unemployment Change the change in the unemployment rate, $$bar(Unemployment Change)$$
    its average over the T periods and $$Error_t$$ the residuals:

    - Unemployment Change = Intercept + Okun Coefficient * Output Growth + Error
    - Potential Growth = -Intercept / Okun Coefficient
    - R Squared = 1 - sum(t=1..T, Error_t^2) / sum(t=1..T, (Unemployment Change_t - bar(Unemployment Change))^2)

    The Potential Growth is the growth at which the unemployment rate is unchanged.

    The coefficients are the ordinary least squares estimates on the periods both series have.

    Args:
        unemployment_change (pd.Series): The change in the unemployment rate as a decimal (0.005 for a rise of half a
            percentage point), indexed by period.
        output_growth (pd.Series): The growth of real GDP over the same periods as a decimal.
        window (int | None, optional): The number of periods of a rolling regression, which estimates the law at
            every period from the periods up to it. Defaults to None, which estimates it once from every period.

    Returns:
        pd.DataFrame: The Okun Coefficient, Intercept, Potential Growth, R Squared and Observations, in a single row
        indexed by the last period (or a row per period of a rolling regression, NaN until the window is full).
    """
    data = pd.concat([unemployment_change, output_growth], axis=1).dropna()
    columns = [
        "Okun Coefficient",
        "Intercept",
        "Potential Growth",
        "R Squared",
        "Observations",
    ]

    # The full sample ends at the last period; a rolling regression ends at every period.
    ends = [len(data)] if window is None else range(1, len(data) + 1)
    rows = []

    for end in ends:
        sample = data.iloc[0 if window is None else max(0, end - window) : end]
        if len(sample) < max(window or 0, MINIMUM_OKUN_OBSERVATIONS):
            # A window that is not full yet has no estimate; a full sample too short for one says how short.
            rows.append(
                [np.nan] * (len(columns) - 1)
                + [np.nan if window is not None else float(len(sample))]
            )
            continue

        change = sample.iloc[:, 0].to_numpy() - sample.iloc[:, 0].mean()
        growth = sample.iloc[:, 1].to_numpy() - sample.iloc[:, 1].mean()
        coefficient = (growth @ change) / (growth @ growth)
        intercept = sample.iloc[:, 0].mean() - coefficient * sample.iloc[:, 1].mean()
        errors = change - coefficient * growth
        rows.append(
            [
                coefficient,
                intercept,
                -intercept / coefficient if coefficient != 0 else np.nan,
                (
                    1 - (errors @ errors) / (change @ change)
                    if change @ change > 0
                    else np.nan
                ),
                float(len(sample)),
            ]
        )

    index = data.index[[end - 1 for end in ends]] if len(data) else data.index[:0]
    return pd.DataFrame(rows, index=index, columns=columns, dtype=float)


def get_labour_market_tightness(
    vacancy_rate: pd.DataFrame | pd.Series,
    unemployment_rate: pd.DataFrame | pd.Series,
) -> pd.DataFrame | pd.Series:
    """
    Calculate the labour market tightness: the number of job vacancies per unemployed person, from the job vacancy
    rate and the unemployment rate.

    The ratio of vacancies to unemployment (V/U) is the measure of tightness of search and matching models and the one
    the Federal Reserve watches: above one there are more open jobs than people looking for one. Beveridge (1944)
    defined full employment as more vacant jobs than unemployed persons; Barlevy, Faberman, Hobijn and Şahin (2024)
    show how the Beveridge curve, vacancies against unemployment, moved in the recovery from the pandemic.

    - Beveridge, W. H. (1944). Full Employment in a Free Society. George Allen & Unwin.
    - Barlevy, G., Faberman, R. J., Hobijn, B., & Şahin, A. (2024). "The Shifting Reasons for Beveridge Curve
      Shifts." Journal of Economic Perspectives, 38(2), 83-106.

    The formula is as follows:

    - Vacancies per Occupied Post = Job Vacancy Rate / (1 - Job Vacancy Rate)
    - Employed per Unemployed = (1 - Unemployment Rate) / Unemployment Rate
    - Labour Market Tightness = Vacancies per Occupied Post * Employed per Unemployed

    The job vacancy rate is the vacancies over the occupied posts plus the vacancies, and the unemployment rate the
    unemployed over the employed plus the unemployed, so their product is the vacancies over the unemployed when the
    occupied posts equal the employed persons.

    Args:
        vacancy_rate (pd.DataFrame | pd.Series): The job vacancy rate as a decimal (0.045 for 4.5%).
        unemployment_rate (pd.DataFrame | pd.Series): The unemployment rate as a decimal, over the same periods.

    Returns:
        pd.DataFrame | pd.Series: The job vacancies per unemployed person.
    """
    return (
        vacancy_rate
        / (1 - vacancy_rate)
        * (1 - unemployment_rate)
        / unemployment_rate.where(unemployment_rate != 0)
    )
