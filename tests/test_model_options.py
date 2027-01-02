"""Options of the performance and risk model functions, for use outside the controllers."""

import numpy as np
import pandas as pd
import pytest

from financetoolkit.performance import (
    get_beta,
    get_correlation,
    get_information_ratio,
    get_sharpe_ratio,
    get_standard_deviation,
    get_tracking_error,
)
from financetoolkit.risk import (
    get_average_drawdown,
    get_coefficient_of_variation,
    get_max_drawdown,
    get_mean_absolute_deviation,
    get_variance,
    get_volatility,
)

DATES = pd.period_range("2024-01-01", periods=120, freq="D")
GENERATOR = np.random.default_rng(7)
RETURNS = pd.DataFrame(
    GENERATOR.normal(0.001, 0.02, (120, 3)), index=DATES, columns=["a", "b", "c"]
)
RETURNS.iloc[:20, 1] = np.nan
RETURNS.iloc[50:55, 2] = np.nan
# A benchmark of its own for every asset, in another column order, with its own gaps.
BENCHMARKS = pd.DataFrame(
    GENERATOR.normal(0.001, 0.02, (120, 3)), index=DATES, columns=["c", "a", "b"]
)
BENCHMARKS.iloc[30:34, 0] = np.nan
MONTHS = DATES.asfreq("M")
WITHIN = pd.MultiIndex.from_arrays([MONTHS, DATES])


def within_period(data):
    return data.set_axis(WITHIN, axis=0)


def test_population_dispersion():
    expected = RETURNS.std(ddof=0)
    pd.testing.assert_series_equal(get_standard_deviation(RETURNS, ddof=0), expected)
    complete = RETURNS[["a"]]
    np.testing.assert_allclose(
        get_volatility(complete, "monthly", window=10, ddof=0),
        complete.rolling(10).std(ddof=0),
    )
    np.testing.assert_allclose(
        get_variance(complete, "monthly", window=10, ddof=0),
        complete.rolling(10).var(ddof=0),
    )
    days = get_variance(RETURNS, "monthly") / RETURNS.groupby(MONTHS).var()
    np.testing.assert_allclose(
        get_variance(RETURNS, "monthly", ddof=0),
        RETURNS.groupby(MONTHS).var(ddof=0) * days,
    )
    np.testing.assert_allclose(
        get_volatility(RETURNS, "monthly", ddof=0),
        np.sqrt(get_variance(RETURNS, "monthly", ddof=0)),
    )
    np.testing.assert_allclose(
        get_coefficient_of_variation(RETURNS, ddof=0),
        RETURNS.std(ddof=0) / RETURNS.mean(),
    )


@pytest.mark.parametrize("ddof", [0, 1])
def test_sharpe_and_tracking_error_are_annualised_on_request(ddof):
    sharpe = RETURNS.mean() / RETURNS.std(ddof=ddof) * np.sqrt(252)
    pd.testing.assert_series_equal(
        get_sharpe_ratio(RETURNS, ddof=ddof, periods_per_year=252), sharpe
    )
    np.testing.assert_allclose(
        get_sharpe_ratio(within_period(RETURNS), ddof=ddof, periods_per_year=12).iloc[
            0
        ],
        RETURNS.iloc[:31].mean() / RETURNS.iloc[:31].std(ddof=ddof) * np.sqrt(12),
    )
    np.testing.assert_allclose(
        get_sharpe_ratio(RETURNS, window=10, ddof=ddof, periods_per_year=4).iloc[-1],
        RETURNS.iloc[-10:].mean() / RETURNS.iloc[-10:].std(ddof=ddof) * 2,
    )
    benchmark = BENCHMARKS["a"]
    difference = RETURNS.sub(benchmark, axis=0)
    for data, expected in [
        (RETURNS[["a"]], difference[["a"]].std(ddof=ddof)),
        (RETURNS["a"], difference["a"].std(ddof=ddof)),
    ]:
        np.testing.assert_allclose(
            get_tracking_error(data, benchmark, ddof=ddof, periods_per_year=12),
            expected * np.sqrt(12),
        )


@pytest.mark.parametrize("window", [None, 15])
@pytest.mark.parametrize("function", [get_beta, get_tracking_error, get_correlation])
def test_a_benchmark_per_column_equals_one_column_at_a_time(function, window):
    for reshape in [lambda data: data, within_period]:
        if window is not None and reshape is within_period:
            continue
        returns, benchmarks = reshape(RETURNS), reshape(BENCHMARKS)
        result = function(returns, benchmarks, window=window)
        for column in returns.columns:
            alone = function(returns[[column]], benchmarks[column], window=window)
            np.testing.assert_allclose(
                np.asarray(result[column], dtype=float),
                np.asarray(alone[column], dtype=float),
            )


def test_correlation_matches_pandas():
    # A return after a date only one of the two has runs from the last date both have.
    def between_shared_dates(column):
        pair = pd.DataFrame({"asset": RETURNS[column], "benchmark": BENCHMARKS[column]})
        pair = pair.loc[pair["asset"].first_valid_index() :]
        shared = pair.notna().all(axis=1)
        wealth = (1 + pair.fillna(0)).cumprod()
        return (wealth[shared] / wealth[shared].shift(fill_value=1) - 1).corr()

    np.testing.assert_allclose(
        get_correlation(RETURNS, BENCHMARKS),
        [between_shared_dates(column).iloc[0, 1] for column in RETURNS],
    )
    assert get_correlation(RETURNS["a"], RETURNS["a"]) == pytest.approx(1)


def test_a_benchmark_with_other_columns_is_refused():
    with pytest.raises(ValueError, match="same column names"):
        get_beta(RETURNS, BENCHMARKS[["a", "b"]])
    with pytest.raises(ValueError, match="same column names"):
        get_tracking_error(RETURNS["a"], BENCHMARKS)


def test_average_drawdown_below_the_peak():
    # Wealth 1.1, 0.99, 1.089, 1.1979: two observations below the peak of 1.1.
    returns = pd.Series([0.1, -0.1, 0.1, 0.1])
    assert get_average_drawdown(returns, method="below_peak") == pytest.approx(
        (-0.1 - 0.01) / 2
    )
    assert get_average_drawdown(pd.Series([0.1, 0.1]), method="below_peak") == 0


def test_max_drawdown_of_a_value_series():
    values = pd.DataFrame(
        {
            "emptied": [100.0, 120.0, 0.0, 50.0],
            "late start": [0.0, np.nan, 100.0, 80.0],
            "never funded": [0.0, 0.0, 0.0, 0.0],
        }
    )
    drawdown = get_max_drawdown(values, method="value")
    assert drawdown["emptied"] == -1
    assert drawdown["late start"] == pytest.approx(-0.2)
    assert np.isnan(drawdown["never funded"])


def test_one_sample_needs_no_period():
    np.testing.assert_allclose(
        get_mean_absolute_deviation(RETURNS),
        (RETURNS - RETURNS.mean()).abs().mean(),
    )
    sample = pd.Series([1.0, 2.0, 6.0])
    assert get_mean_absolute_deviation(sample) == 2
    assert get_coefficient_of_variation(sample) == pytest.approx(sample.std() / 3)


def test_one_series_within_periods_and_explicit_groups():
    returns, benchmarks = within_period(RETURNS), within_period(BENCHMARKS)
    np.testing.assert_allclose(
        get_tracking_error(returns["a"], benchmarks["a"]),
        get_tracking_error(returns[["a"]], benchmarks["a"])["a"],
    )
    groups = np.repeat([1, 2], 60)
    for function in (get_mean_absolute_deviation, get_coefficient_of_variation):
        assert len(function(RETURNS, groups=groups)) == 2


def test_the_information_ratio_of_one_series_is_given_per_period():
    returns, benchmarks = within_period(RETURNS), within_period(BENCHMARKS)
    np.testing.assert_allclose(
        get_information_ratio(returns["a"], benchmarks["a"]),
        get_information_ratio(returns[["a"]], benchmarks["a"])["a"],
    )


def test_a_frame_without_gaps_matches_the_column_by_column_path():
    returns, benchmarks = RETURNS[["a"]], BENCHMARKS["a"]
    gapped = pd.concat([returns, RETURNS[["c"]]], axis=1)
    for function in (get_beta, get_tracking_error):
        np.testing.assert_allclose(
            function(returns, benchmarks)["a"], function(gapped, benchmarks)["a"]
        )
