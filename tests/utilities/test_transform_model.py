"""Transform Model Tests"""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy import stats
from statsmodels.tsa.filters.bk_filter import bkfilter
from statsmodels.tsa.filters.cf_filter import cffilter
from statsmodels.tsa.filters.hp_filter import hpfilter

from financetoolkit.utilities import statistics_model, transform_model
from financetoolkit.utilities.error_model import InvalidArgumentError

# ruff: noqa: PLR2004


def monthly(values, columns=("United States",)):
    index = pd.period_range("2020-01", periods=len(values), freq="M")
    return pd.DataFrame(
        np.array(values, dtype=float).reshape(len(values), -1),
        index=index,
        columns=list(columns),
    )


def test_the_rolling_steps_match_their_definitions():
    rng = np.random.default_rng(1)
    data = monthly(rng.normal(100, 5, size=(40, 2)), ["A", "B"])
    window = data.rolling(6)

    pd.testing.assert_frame_equal(
        transform_model.apply_transform(data, "sma:6"), window.mean()
    )
    pd.testing.assert_frame_equal(
        transform_model.apply_transform(data, "std:6"), window.std(ddof=1)
    )
    pd.testing.assert_frame_equal(
        transform_model.apply_transform(data, "zscore:6"),
        (data - window.mean()) / window.std(ddof=1),
    )

    last = transform_model.apply_transform(data, "percentile:6").iloc[-1, 0]
    assert last == pytest.approx((data["A"].iloc[-6:] <= data["A"].iloc[-1]).mean())


def test_the_ema_is_seeded_with_the_simple_average():
    data = monthly([1, 2, 3, 4, 5, 6])
    ema = transform_model.apply_transform(data, "ema:3")["United States"]

    assert ema.iloc[:2].isna().all()
    assert ema.iloc[2] == pytest.approx(2.0)
    assert ema.iloc[3] == pytest.approx(0.5 * 4 + 0.5 * 2.0)


def test_the_changes_follow_the_package_conventions():
    data = monthly([-100, -50, 0, 25, 50, 60, 70, 80, 90, 100, 110, 120, 132])

    change = transform_model.apply_transform(data, "pct_change")["United States"]
    # Growth from a negative base is (x - previous) / |previous|; a zero base has none.
    assert change.iloc[1] == pytest.approx(0.5)
    assert np.isnan(change.iloc[3])

    yoy = transform_model.apply_transform(data, "yoy")["United States"]
    assert yoy.iloc[12] == pytest.approx((132 - -100) / 100)

    log_diff = transform_model.apply_transform(data, "log_diff")["United States"]
    assert np.isnan(log_diff.iloc[1])
    assert log_diff.iloc[5] == pytest.approx(np.log(60 / 50))


def test_steps_run_in_the_order_given():
    data = monthly(
        [100, 101, 102.01, 103.0301, 104.060401, 105.10100501, 106.1520150601]
    )

    quarterly_rate = transform_model.apply_transform(data, "pct_change:3,annualize:3")[
        "United States"
    ]

    assert quarterly_rate.iloc[-1] == pytest.approx(1.01**12 - 1)

    smoothed_change = transform_model.apply_transform(data, ["sma:2", "diff"])
    assert smoothed_change.iloc[-1, 0] == pytest.approx(
        (data.iloc[-1, 0] + data.iloc[-2, 0]) / 2
        - (data.iloc[-2, 0] + data.iloc[-3, 0]) / 2
    )


def test_the_hodrick_prescott_filter_matches_statsmodels():
    rng = np.random.default_rng(0)
    data = pd.DataFrame(
        rng.normal(size=(80, 2)).cumsum(axis=0),
        index=pd.period_range("2000Q1", periods=80, freq="Q"),
        columns=["A", "B"],
    )
    cycle, trend = hpfilter(data["A"], 1600)

    np.testing.assert_allclose(
        transform_model.apply_transform(data, "hp_trend")["A"], trend, atol=1e-10
    )
    np.testing.assert_allclose(
        transform_model.apply_transform(data, "hp_cycle:1600")["A"], cycle, atol=1e-10
    )

    monthly_cycle, _ = hpfilter(data["B"], 129600)
    as_monthly = data.set_axis(pd.period_range("2000-01", periods=80, freq="M"))
    np.testing.assert_allclose(
        transform_model.apply_transform(as_monthly, "hp_cycle")["B"],
        monthly_cycle,
        atol=1e-8,
    )


def test_the_hamilton_filter_matches_a_regression_two_years_ahead():
    rng = np.random.default_rng(1)
    data = pd.DataFrame(
        {"A": rng.normal(0.5, 1, 100).cumsum()},
        index=pd.period_range("2000Q1", periods=100, freq="Q"),
    )
    values = data["A"].to_numpy()
    dates = np.arange(3, 100 - 8)
    design = sm.add_constant(np.column_stack([values[dates - lag] for lag in range(4)]))
    fitted = sm.OLS(values[dates + 8], design).fit().fittedvalues

    trend = transform_model.apply_transform(data, "hamilton_trend")["A"]
    cycle = transform_model.apply_transform(data, "hamilton_cycle")["A"]

    assert trend.iloc[:11].isna().all()
    np.testing.assert_allclose(trend.iloc[11:], fitted, atol=1e-10)
    np.testing.assert_allclose(cycle.iloc[11:], values[11:] - fitted, atol=1e-10)
    # A horizon of its own keeps the year of values (4 quarters) as the regressors.
    assert (
        transform_model.apply_transform(data, "hamilton_cycle:4")["A"].notna().sum()
        == 93
    )


def test_the_band_pass_filters_match_statsmodels():
    rng = np.random.default_rng(2)
    data = pd.DataFrame(
        {"A": rng.normal(0.3, 1, 120).cumsum()},
        index=pd.period_range("1990Q1", periods=120, freq="Q"),
    )

    baxter_king = transform_model.apply_transform(data, "bk_cycle")["A"]
    np.testing.assert_allclose(
        baxter_king.dropna(), bkfilter(data["A"].to_numpy(), 6, 32, 12), atol=1e-10
    )
    assert baxter_king.iloc[:12].isna().all() and baxter_king.iloc[-12:].isna().all()

    christiano_fitzgerald = transform_model.apply_transform(data, "cf_cycle")["A"]
    np.testing.assert_allclose(
        christiano_fitzgerald,
        cffilter(data["A"].to_numpy(), 6, 32, drift=True)[0],
        atol=1e-10,
    )

    as_monthly = data.set_axis(pd.period_range("1990-01", periods=120, freq="M"))
    np.testing.assert_allclose(
        transform_model.apply_transform(as_monthly, "cf_cycle")["A"],
        cffilter(data["A"].to_numpy(), 18, 96, drift=True)[0],
        atol=1e-10,
    )


def test_each_series_keeps_its_own_history():
    data = monthly([[1, np.nan], [2, np.nan], [3, 10], [4, 20], [5, 30]], ["A", "B"])
    smoothed = transform_model.apply_transform(data, "sma:2")

    assert smoothed["A"].iloc[1] == 1.5
    assert np.isnan(smoothed["B"].iloc[2])
    assert smoothed["B"].iloc[3] == 15


def test_periods_as_columns_are_transformed_per_row():
    ratios = pd.DataFrame(
        [[1.0, 2.0, 4.0], [10.0, 20.0, 40.0]],
        index=["AAPL", "MSFT"],
        columns=pd.period_range("2022", periods=3, freq="Y"),
    )

    changes = transform_model.apply_transform(ratios, "pct_change", axis="columns")

    assert changes.loc["MSFT"].tolist()[1:] == [1.0, 1.0]
    assert changes.shape == ratios.shape


def test_a_series_stays_a_series():
    series = monthly([1, 2, 3])["United States"]

    result = transform_model.apply_transform(series, "cumsum")

    assert isinstance(result, pd.Series)
    assert result.tolist() == [1.0, 3.0, 6.0]


@pytest.mark.parametrize(
    ("transform", "message"),
    [
        ("smooth:3", "Unknown transform step 'smooth'"),
        ("sma", "needs a window"),
        ("log:2", "takes no window"),
        ("sma:2.5", "positive whole number"),
        ("ema:x", "must be a number"),
    ],
)
def test_a_wrong_step_names_what_to_pass(transform, message):
    with pytest.raises(InvalidArgumentError, match=message):
        transform_model.apply_transform(monthly([1, 2, 3]), transform)


@pytest.mark.parametrize("step", ["yoy", "annualize:12", "hp_trend"])
def test_a_yearly_step_on_intraday_data_is_refused(step):
    # Every intraday interval of the historical data is indexed by minutes. Their frequency code,
    # "min", is not the "M" of months: 12 bars of an hour are not a year.
    hourly = pd.DataFrame(
        {"A": np.linspace(100, 120, 48)},
        index=pd.PeriodIndex(
            pd.date_range("2024-01-01", periods=48, freq="h"), freq="min"
        ),
    )

    with pytest.raises(InvalidArgumentError, match=step.split(":")[0]):
        transform_model.apply_transform(hourly, step)


def test_a_yearly_step_on_daily_data_asks_for_a_window():
    daily = pd.DataFrame(
        {"A": [1.0, 2.0, 3.0]}, index=pd.period_range("2024-01-01", periods=3, freq="D")
    )

    with pytest.raises(InvalidArgumentError, match="pct_change:252"):
        transform_model.apply_transform(daily, "yoy")


def test_finalize_dataset_uses_the_history_before_the_start_date():
    data = monthly(list(range(1, 25)))

    result = statistics_model.finalize_dataset(
        data,
        start_date="2021-01",
        end_date=None,
        default_rounding=None,
        axis="rows",
        row_slice=True,
        transform="sma:12",
    )

    assert result.index[0] == pd.Period("2021-01", freq="M")
    assert result.iloc[0, 0] == pytest.approx(np.mean(range(2, 14)))


def test_a_gap_inside_a_series_is_named_for_rolling_steps(caplog):
    data = monthly([1, 2, np.nan, 4, 5])

    smoothed = transform_model.apply_transform(data, "sma:2")

    assert smoothed["United States"].iloc[2:4].isna().all()
    assert "United States has no value for 2020-03" in caplog.text


def test_a_result_transforms_along_its_dates_wherever_they_are():
    periods = pd.period_range("2024-01", periods=4, freq="M")
    by_ticker = pd.DataFrame(
        {"Value": [1.0, 10, 2, 20, 3, 30, 4, 40], "Name": list("abababab")},
        index=pd.MultiIndex.from_product([periods, ["A", "B"]]),
    )
    transformed = transform_model.transform_time_series(by_ticker, "diff")
    assert transformed["Value"].tolist()[2:] == [1, 10, 1, 10, 1, 10]
    assert transformed["Name"].equals(by_ticker["Name"])

    ticker_first = by_ticker.swaplevel().sort_index()
    swapped = transform_model.transform_time_series(ticker_first, "diff")
    assert swapped.loc["B", "Value"].tolist()[1:] == [10, 10, 10]

    statement = pd.DataFrame(
        [[1.0, 2, 4], [3, 6, 9]],
        index=["Revenue", "Cost"],
        columns=["2022", "2023", "2024"],
    )
    growth = transform_model.transform_time_series(statement, "pct_change")
    assert growth.loc["Revenue", "2024"] == 1
    assert growth.loc["Cost", "2024"] == 0.5


def test_a_result_without_dates_refuses_a_transform():
    with pytest.raises(InvalidArgumentError, match="runs along dates"):
        transform_model.transform_time_series(
            pd.DataFrame({"Value": [1.0, 2.0]}, index=["AAPL", "MSFT"]), "diff"
        )
    with pytest.raises(InvalidArgumentError, match="runs along dates"):
        statistics_model.finalize_dataset(
            pd.Series([0.1, 0.2], index=["AAPL", "MSFT"]),
            start_date=None,
            end_date=None,
            default_rounding=None,
            axis="rows",
            transform="sma:2",
        )


def test_the_transform_decorator_rounds_like_the_method():
    class Owner:
        _rounding = 2

        @transform_model.transform_result
        def get_values(self, rounding=None, transform=None):
            return pd.DataFrame(
                {"A": [1.0, 3.0, 4.0]},
                index=pd.period_range("2024", periods=3, freq="Y"),
            )

    assert Owner().get_values(transform="pct_change")["A"].tolist()[1:] == [2.0, 0.33]
    assert Owner().get_values(rounding=4, transform="pct_change")["A"].iloc[2] == 0.3333
    assert Owner().get_values()["A"].tolist() == [1.0, 3.0, 4.0]


def test_a_gap_is_named_only_for_the_countries_asked_for(caplog):
    data = monthly(
        [[1, 1], [2, 2], [np.nan, np.nan], [4, 4], [5, 5]], ["United States", "G7"]
    )

    statistics_model.finalize_dataset(
        data,
        start_date=None,
        end_date=None,
        default_rounding=None,
        axis="rows",
        row_slice=True,
        transform="sma:2",
        countries="USA",
    )

    assert "United States has no value for 2020-03" in caplog.text
    assert "G7" not in caplog.text


def test_a_window_longer_than_the_history_says_how_far_back_to_start(caplog):
    from financetoolkit.mcp_server.registry.diagnostics_model import (
        missing_data_notes,
    )

    data = monthly(
        [[float(value), float(value)] for value in range(84)], ["Euro Area", "Japan"]
    )
    data.index = pd.period_range("2019-12", periods=84, freq="M")

    with caplog.at_level("WARNING", logger="financetoolkit"):
        result = statistics_model.finalize_dataset(
            data,
            start_date="2021-12-02",
            end_date="2026-12-01",
            default_rounding=None,
            axis="rows",
            row_slice=True,
            transform="percentile:359",
            countries="Euro Area",
        )

    message = (
        "transform='percentile:359' needs 359 monthly periods of Euro Area, and the data "
        "from 2019-12 to 2026-11 has 84, so every value between 2021-12-02 and 2026-12-01 "
        "is empty. Set start_date to 1997-01 or earlier, or use a shorter window."
    )
    assert result["Euro Area"].isna().all()
    assert caplog.messages == [message]
    # The MCP server passes it on as a note of the answer.
    assert missing_data_notes([message]) == [message]


def test_the_periods_a_transform_needs_add_up_over_its_steps():
    data = monthly(list(range(30)))

    assert transform_model.periods_needed(data, [("sma", 12.0), ("diff", 1.0)]) == 13
    assert transform_model.periods_needed(data, [("yoy", None), ("log", None)]) == 13
    assert transform_model.periods_needed(data, [("hp_trend", None)]) == 1
    assert transform_model.periods_needed(data, [("hamilton_cycle", None)]) == 36
    assert transform_model.periods_needed(data, [("bk_cycle", None)]) == 73


def test_the_added_rolling_steps_match_their_definitions():
    rng = np.random.default_rng(1)
    values = 100 + np.cumsum(rng.normal(0, 1, 40))
    data = monthly(list(values))
    last = values[-20:]

    weighted = transform_model.apply_transform(data, "wma:4").iloc[-1, 0]
    assert weighted == pytest.approx(values[-4:] @ np.arange(1, 5) / 10)
    assert transform_model.apply_transform(data, "skew:20").iloc[
        -1, 0
    ] == pytest.approx(stats.skew(last, bias=False))
    assert transform_model.apply_transform(data, "kurt:20").iloc[
        -1, 0
    ] == pytest.approx(stats.kurtosis(last, bias=False))
    assert transform_model.apply_transform(data, "minmax:20").iloc[
        -1, 0
    ] == pytest.approx((last[-1] - last.min()) / (last.max() - last.min()))
    # A window without a range has no position in it.
    assert np.isnan(
        transform_model.apply_transform(monthly([5.0] * 4), "minmax:3").iloc[-1, 0]
    )


def test_the_added_level_steps_follow_their_definitions():
    returns = monthly([0.1, -0.05, np.nan, 0.02])
    levels = monthly([100.0, 120.0, 90.0, 130.0, 117.0])
    rates = monthly([0.03 + 0.001 * month for month in range(14)])

    assert transform_model.apply_transform(returns, "compound").iloc[:, 0].round(
        6
    ).tolist()[:2] == [0.1, 0.045]
    assert transform_model.apply_transform(returns, "compound").iloc[
        -1, 0
    ] == pytest.approx(1.1 * 0.95 * 1.02 - 1)
    assert transform_model.apply_transform(levels, "drawdown").iloc[
        :, 0
    ].tolist() == pytest.approx([0, 0, -0.25, 0, -0.1])
    assert transform_model.apply_transform(rates, "yoy_diff").iloc[
        -1, 0
    ] == pytest.approx(0.012)
    assert transform_model.apply_transform(levels, "shift:2").iloc[-1, 0] == 90
    assert transform_model.apply_transform(
        monthly([20.0, 0.0, -5.0]), "reciprocal"
    ).iloc[:, 0].tolist() == pytest.approx([0.05, np.nan, -0.2], nan_ok=True)


def test_the_seasonal_adjustment_matches_statsmodels_stl():
    months = np.arange(96)
    rng = np.random.default_rng(2)
    values = 100 + 0.5 * months + 10 * np.sin(months * 2 * np.pi / 12)
    values = values + rng.normal(0, 1, 96)
    data = monthly(list(values))
    fit = sm.tsa.STL(values, period=12, robust=True).fit()

    seasonal = transform_model.apply_transform(data, "stl_seasonal").iloc[:, 0]
    adjusted = transform_model.apply_transform(data, "deseasonalize").iloc[:, 0]
    trend = transform_model.apply_transform(data, "stl_trend").iloc[:, 0]

    assert seasonal.to_numpy() == pytest.approx(fit.seasonal)
    assert adjusted.to_numpy() == pytest.approx(values - fit.seasonal)
    assert trend.to_numpy() == pytest.approx(fit.trend)
    # Fewer than two years have no season to estimate.
    assert (
        transform_model.apply_transform(monthly(list(values[:20])), "deseasonalize")
        .iloc[:, 0]
        .isna()
        .all()
    )
    with pytest.raises(InvalidArgumentError, match="no season"):
        transform_model.apply_transform(
            pd.DataFrame(
                {"A": [1.0, 2.0]}, index=pd.period_range("2020", periods=2, freq="Y")
            ),
            "deseasonalize",
        )
    assert (
        transform_model.periods_needed(data, [("deseasonalize", None)])
        == 24  # noqa: PLR2004
    )


def beveridge_nelson_data() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    growth = np.zeros(240)
    for t in range(1, 240):
        growth[t] = 0.005 + 0.4 * (growth[t - 1] - 0.005) + rng.normal(0, 0.01)
    index = pd.period_range("1960Q1", periods=240, freq="Q")
    return pd.DataFrame({"A": np.cumsum(growth)}, index=index)


def test_the_beveridge_nelson_cycle_of_an_ar1():
    # With xₜ = φ·xₜ₋₁ + eₜ the expected growth above average over every later period is
    # φ/(1 - φ)·xₜ, so the cycle is -φ/(1 - φ)·xₜ (Beveridge and Nelson, 1981).
    levels = beveridge_nelson_data()["A"]
    trend = transform_model.get_beveridge_nelson_trend(levels, None, 1)
    deviations = np.diff(levels.to_numpy()) - np.diff(levels.to_numpy()).mean()
    lagged = np.concatenate([[0.0], deviations[:-1]])
    phi = lagged @ deviations / (lagged @ lagged)

    cycle = (levels - trend).to_numpy()
    assert np.isnan(cycle[0])
    assert cycle[1:] == pytest.approx(-phi / (1 - phi) * deviations)


@pytest.mark.parametrize("signal_to_noise", [None, 0.25])
def test_the_beveridge_nelson_cycle_is_the_long_run_forecast(signal_to_noise):
    # The cycle is minus the sum of the forecasts of the growth above average, here run
    # forward 3,000 periods instead of in closed form, with the AR(4) fitted by least squares
    # under the restriction that its coefficients sum to 1 - 1 / √δ (Kamber, Morley and Wong,
    # 2018), substituted for the first coefficient.
    levels = beveridge_nelson_data()["A"]
    lags = 4
    deviations = np.diff(levels.to_numpy()) - np.diff(levels.to_numpy()).mean()
    padded = np.concatenate([np.zeros(lags), deviations])
    design = np.column_stack(
        [padded[lags - lag : len(padded) - lag] for lag in range(1, lags + 1)]
    )
    if signal_to_noise is None:
        coefficients = np.linalg.lstsq(design, padded[lags:], rcond=None)[0]
    else:
        persistence = 1 - 1 / np.sqrt(signal_to_noise)
        rest = np.linalg.lstsq(
            design[:, 1:] - design[:, [0]],
            padded[lags:] - persistence * design[:, 0],
            rcond=None,
        )[0]
        coefficients = np.concatenate([[persistence - rest.sum()], rest])
        assert coefficients.sum() == pytest.approx(-1)

    expected = []
    for date in range(len(deviations)):
        state = list(padded[lags + date :: -1][:lags])
        total = 0.0
        for _ in range(3000):
            forecast = float(np.dot(coefficients, state))
            total += forecast
            state = [forecast, *state[:-1]]
        expected.append(-total)

    trend = transform_model.get_beveridge_nelson_trend(levels, signal_to_noise, lags)
    assert (levels - trend).to_numpy()[1:] == pytest.approx(
        np.array(expected), abs=1e-12
    )


def test_the_bn_filter_steps():
    data = beveridge_nelson_data()
    trend = transform_model.apply_transform(data, "bn_trend")["A"]
    cycle = transform_model.apply_transform(data, "bn_cycle:0.25")["A"]

    # Quarterly data takes 12 lags and δ = 0.25 by default.
    expected = transform_model.get_beveridge_nelson_trend(data["A"], 0.25, 12)
    assert trend.to_numpy() == pytest.approx(expected.to_numpy(), nan_ok=True)
    assert (trend + cycle).dropna().to_numpy() == pytest.approx(
        data["A"][1:].to_numpy()
    )
    assert (
        transform_model.beveridge_nelson_lags(data.resample("Y").last(), "bn_cycle")
        == 3
    )
    with pytest.raises(InvalidArgumentError, match="positive number"):
        transform_model.parse_transform("bn_cycle:-1")


def mixed_calendars() -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    """Three tickers on one table of dates, each empty on holidays of its own exchange (at
    the start, inside and at the end of the history), and each on its own days alone."""
    days = pd.bdate_range("2025-11-03", periods=30).to_period("D")
    rng = np.random.default_rng(11)
    alone = {}
    for ticker, holidays in (
        ("AAPL", [3, 17, 18]),
        ("ASML.AS", [0, 9, 29]),
        ("7203.T", [5, 6, 12, 22]),
    ):
        own_days = days.delete(holidays)
        alone[ticker] = pd.Series(
            100 + rng.normal(0, 1, len(own_days)).cumsum(), index=own_days
        )
    table = pd.DataFrame(alone).reindex(days)
    return table, alone


@pytest.mark.parametrize(
    "transform",
    ["diff", "pct_change:2", "log_diff", "sma:5", "std:4", "shift", "zscore:6"],
)
def test_a_transform_counts_each_tickers_own_trading_days(transform, caplog):
    table, alone = mixed_calendars()

    with caplog.at_level("WARNING"):
        transformed = transform_model.apply_transform(table, transform)

    for ticker, values in alone.items():
        expected = transform_model.apply_transform(values.to_frame(ticker), transform)
        pd.testing.assert_series_equal(
            transformed[ticker].dropna(), expected[ticker].dropna(), check_freq=False
        )
        # A holiday of the ticker's exchange stays empty and is not named as a gap.
        assert (
            transformed[ticker]
            .reindex(table.index.difference(values.index))
            .isna()
            .all()
        )
    assert "has no value for" not in caplog.text


def test_a_transform_of_a_ticker_with_several_columns_keeps_a_gap_of_one_column(caplog):
    table, _ = mixed_calendars()
    signal = table.copy()
    signal.iloc[14] = np.nan
    both = pd.concat({"Close": table, "Signal": signal}, axis=1)

    with caplog.at_level("WARNING"):
        transformed = transform_model.apply_transform(both, "sma:3")

    # The ticker traded on that day (its Close has a value), so the missing Signal is a gap.
    assert "('Signal', 'AAPL') has no value for" in caplog.text
    assert (
        transformed[("Close", "AAPL")]
        .dropna()
        .equals(
            transform_model.apply_transform(table[["AAPL"]].dropna(), "sma:3")[
                "AAPL"
            ].dropna()
        )
    )


def test_a_change_counts_a_missing_year():
    years = pd.PeriodIndex(["2021", "2023", "2024"], freq="Y")
    sales = pd.DataFrame([[100.0, 150.0, 180.0]], index=["Revenue"], columns=years)

    change = transform_model.transform_time_series(sales, "pct_change")

    pd.testing.assert_frame_equal(change, statistics_model.calculate_growth(sales))


def test_year_on_year_uses_the_same_quarter_of_a_half_yearly_series():
    quarters = pd.PeriodIndex(["2023Q2", "2023Q4", "2024Q2", "2024Q4"], freq="Q")
    sales = pd.Series([100.0, 110.0, 150.0, 132.0], index=quarters, name="Sales")

    result = transform_model.apply_transform(sales, "yoy")

    expected = pd.Series([float("nan"), float("nan"), 0.5, 0.2], index=quarters)
    pd.testing.assert_series_equal(result, expected.rename("Sales"))
