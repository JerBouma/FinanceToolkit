"""Econometrics on any data (Econometrics(data=...)) and the regime, beta, correlation and pairs methods."""

import numpy as np
import pandas as pd
import pytest

from financetoolkit import Econometrics
from financetoolkit.econometrics.forecasting import smoothing_model, time_series_model
from financetoolkit.utilities.error_model import InvalidArgumentError


@pytest.fixture(scope="module")
def monthly_rates():
    rng = np.random.default_rng(0)
    index = pd.period_range("2000-01", periods=240, freq="M")
    first = np.cumsum(rng.normal(0, 0.001, 240)) + 0.03
    second = 0.5 * first + rng.normal(0, 0.0005, 240) + 0.01
    return pd.DataFrame({"United States": first, "Germany": second}, index=index)


def test_standalone_econometrics_on_any_data(monthly_rates):
    econometrics = Econometrics(data=monthly_rates, changes="difference")

    adf = econometrics.get_unit_root_test()
    assert list(adf.columns) == ["United States", "Germany"]
    # The series are analyzed at the dates they are observed: 240 months.
    assert adf.loc["Observations"].max() <= 240  # noqa: PLR2004

    ols = econometrics.get_ols(dependent_ticker="Germany", column="Level")
    assert ols.loc["United States", "Coefficient"] == pytest.approx(0.5, abs=0.05)

    yearly = econometrics.get_unit_root_test(period="yearly", column="Change")
    assert yearly.loc["Observations"].max() < 20  # noqa: PLR2004


def test_standalone_needs_data():
    with pytest.raises(ValueError, match="data"):
        Econometrics()
    with pytest.raises(ValueError, match="either data"):
        Econometrics(
            data=pd.Series([1.0], index=pd.to_datetime(["2026-01-01"])),
            historical_data={},
        )


def test_new_methods_on_the_toolkit(econometrics_module):
    regimes = econometrics_module.get_markov_regime_switching(period="weekly")
    assert list(regimes.columns) == ["AAPL", "MSFT"]
    assert (
        regimes.loc["Regime 1 Volatility"].lt(regimes.loc["Regime 2 Volatility"]).all()
    )

    probabilities = econometrics_module.get_markov_regime_switching(
        period="weekly", probabilities=True
    )
    assert probabilities["AAPL"].sum(axis=1).to_numpy() == pytest.approx(1)
    assert list(probabilities.columns.get_level_values(1).unique()) == [
        "Regime 1",
        "Regime 2",
    ]

    breaks = econometrics_module.get_structural_breaks(period="weekly", max_breaks=2)
    assert breaks.index.names == ["Asset", "Segment"]

    beta = econometrics_module.get_time_varying_beta(period="weekly")
    assert set(beta.columns.get_level_values(0)) == {"AAPL", "MSFT"}
    assert beta[("AAPL", "Beta")].iloc[-1] == pytest.approx(1.2, abs=0.8)

    correlations = econometrics_module.get_dcc_garch()
    assert list(correlations.columns) == ["AAPL / MSFT"]
    assert correlations["AAPL / MSFT"].between(-1, 1).all()
    parameters = econometrics_module.get_dcc_garch(parameters=True)
    assert "DCC Alpha" in parameters.index

    pairs = econometrics_module.get_pairs_trading(rolling=60)
    assert pairs.index.names == ["Dependent", "Independent"]
    assert {"Hedge Ratio", "Half-Life", "Cointegration P-Value"} <= set(pairs.columns)
    series = econometrics_module.get_pairs_trading(time_series=True)
    assert list(series.columns.get_level_values(1).unique()) == [
        "Spread",
        "Z-Score",
        "Signal",
    ]


def test_standalone_mixed_monthly_and_daily_series():
    rng = np.random.default_rng(1)
    days = pd.bdate_range("2023-01-02", "2025-12-31")
    daily = pd.Series(
        100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(days)))), days, name="Daily"
    )
    months = pd.date_range("2020-01-31", periods=72, freq="ME")
    monthly = pd.Series(
        100 + np.cumsum(rng.normal(0, 1, 72)) + np.r_[np.zeros(36), np.full(36, 15.0)],
        months,
        name="Monthly",
    )
    econometrics = Econometrics(data={"Daily": daily, "Monthly": monthly})

    # Every series is tested on its own observations, not only on the dates both share.
    jarque_bera = econometrics.get_jarque_bera_test()
    assert jarque_bera.loc["P-Value"].notna().all()
    adf = econometrics.get_unit_root_test(column="Level", max_lag=0)
    assert adf.loc["Observations", "Daily"] == len(days) - 1
    assert adf.loc["Observations", "Monthly"] == 71  # noqa: PLR2004

    breaks = econometrics.get_structural_breaks(column="Level", breaks=1)
    assert breaks.loc[("Monthly", 1), "Observations"] == pytest.approx(36, abs=3)
    assert breaks.loc["Daily", "Observations"].sum() == len(days)

    regimes = econometrics.get_markov_regime_switching(probabilities=True)
    assert regimes["Daily"].dropna().shape[0] == len(days) - 1
    assert regimes["Monthly"].dropna().shape[0] == 71  # noqa: PLR2004


def test_standalone_arima_uses_every_series_at_its_own_observations():
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2021-01-01", periods=750)
    daily = pd.Series(
        100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(days)))), days, name="Price"
    )
    monthly = pd.Series(
        np.linspace(2, 4, 36),
        pd.date_range("2021-01-31", periods=36, freq="ME"),
        name="CPI",
    )
    econometrics = Econometrics(data={"Price": daily, "CPI": monthly})

    forecast = econometrics.get_arima_forecast(p=1, d=1, q=0, forecast_steps=2)
    # On only the month ends both share, the daily price would forecast from its last
    # month-end value; on its own observations it starts from its last daily value.
    assert forecast["Price"].iloc[0] == pytest.approx(daily.iloc[-1], rel=0.01)
    assert forecast["CPI"].notna().all()

    validation = econometrics.get_out_of_sample_validation(
        model="arima", p=1, d=1, q=0, train_fraction=0.8
    )
    assert validation.loc["Holdout Observations", "Price"] == len(days) - int(
        len(days) * 0.8
    )
    assert validation.loc["Holdout Observations", "CPI"] == 36 - int(36 * 0.8)


@pytest.fixture(scope="module")
def walks():
    """Two random walks with gaps at different dates, the second flat from the 150th date on."""
    rng = np.random.default_rng(5)
    prices = pd.DataFrame(
        100 + rng.normal(0, 1, (200, 2)).cumsum(axis=0),
        index=pd.bdate_range("2024-01-01", periods=200),
        columns=["Up", "Flat"],
    )
    prices.iloc[150:, 1] = prices.iloc[149, 1]
    prices.iloc[:20, 0] = np.nan
    prices.iloc[[158, 159, 160, 163], 0] = np.nan
    prices.iloc[195:, 1] = np.nan
    return prices


def test_out_of_sample_validation_naive_forecast_of_every_series(walks):
    validation = Econometrics(data=walks, rounding=None).get_out_of_sample_validation(
        p=1, d=1, q=0
    )
    assert list(validation.columns) == ["Up", "Flat"]

    # Each series is split at its own observations: 176 of "Up" and 195 of "Flat".
    up = walks["Up"].dropna().to_numpy()
    errors = np.abs(up[140:] - up[139])
    assert validation.loc["Holdout Observations"].to_list() == [36, 39]
    assert validation.loc["Naive MAE", "Up"] == pytest.approx(errors.mean())
    assert validation.loc["Naive RMSE", "Up"] == pytest.approx(
        np.sqrt((errors**2).mean())
    )
    assert validation.loc["Relative MAE", "Up"] == pytest.approx(
        validation.loc["MAE", "Up"] / errors.mean()
    )
    # A price that no longer moves has no naive error, and does not affect the other.
    assert validation.loc[["Naive RMSE", "Naive MAE"], "Flat"].to_list() == [0.0, 0.0]
    assert validation.loc[["Relative RMSE", "Relative MAE"], "Flat"].isna().all()


def test_out_of_sample_validation_naive_forecast_of_a_var(walks):
    validation = Econometrics(data=walks, rounding=None).get_out_of_sample_validation(
        model="var"
    )
    # The VAR is split at the 171 dates both series have: 136 to fit and 35 to forecast.
    system = walks.dropna()
    up = system["Up"].to_numpy()
    errors = np.abs(up[136:] - up[135])
    assert len(system) == 171
    assert validation.loc["Holdout Observations"].to_list() == [35, 35]
    assert validation.loc["Naive MAE", "Up"] == pytest.approx(errors.mean())
    assert validation.loc[["Relative RMSE", "Relative MAE"], "Flat"].isna().all()

    # The errors of the model itself, from the VAR forecast.
    forecast = time_series_model.get_var_forecast(
        system.iloc[:136], lags=1, forecast_steps=35
    )["forecast"]
    for name in ("Up", "Flat"):
        error = system[name].to_numpy()[136:] - forecast[name].to_numpy()
        assert validation.loc["MAE", name] == pytest.approx(np.abs(error).mean())
        assert validation.loc["RMSE", name] == pytest.approx(np.sqrt((error**2).mean()))


def test_out_of_sample_validation_naive_forecast_of_returns_is_the_last_return():
    rng = np.random.default_rng(6)
    returns = pd.Series(
        rng.normal(0, 1, 100),
        index=pd.bdate_range("2024-01-01", periods=100),
        name="Asset",
    )
    validation = Econometrics(
        data=returns, changes=None, rounding=None
    ).get_out_of_sample_validation(column="Return", p=1, d=0, q=0)

    errors = np.abs(returns.to_numpy()[80:] - returns.iloc[79])
    assert validation.loc["Naive MAE", "Asset"] == pytest.approx(errors.mean())


@pytest.fixture(scope="module")
def monthly_sales():
    """Two monthly series with a trend and a season, the second with a gap in each part."""
    rng = np.random.default_rng(7)
    months = np.arange(120)
    season = 5 * np.sin(2 * np.pi * months / 12)
    sales = pd.DataFrame(
        {
            "Full": 100 + 0.5 * months + season + rng.normal(0, 1, 120),
            "Gaps": 200 - 0.3 * months + season + rng.normal(0, 2, 120),
        },
        index=pd.period_range("2015-01", periods=120, freq="M"),
    )
    sales.iloc[[30, 110], 1] = np.nan
    return sales


@pytest.mark.parametrize("method", smoothing_model.SMOOTHING_METHODS)
def test_out_of_sample_validation_of_the_smoothing_methods(monthly_sales, method):
    validation = Econometrics(
        data=monthly_sales, rounding=None
    ).get_out_of_sample_validation(
        model="exponential_smoothing", method=method, confidence=0.8
    )
    assert list(validation.columns) == ["Full", "Gaps"]
    assert list(validation.index[-2:]) == ["Coverage", "Interval Score"]
    assert validation.shape == (9, 2)

    for name in ("Full", "Gaps"):
        values = monthly_sales[name].dropna().to_numpy()
        split = int(len(values) * 0.8)
        forecast = smoothing_model.get_exponential_smoothing_forecast(
            pd.Series(values[:split]),
            method=method,
            # A year of months, from the dates of the series.
            seasonal_periods=12 if method in ("holt_winters", "theta") else None,
            forecast_steps=len(values) - split,
            confidence=0.8,
        )
        inside, scores, errors = [], [], []
        for value, middle, lower, upper in zip(
            values[split:], *forecast.to_numpy().T, strict=True
        ):
            miss = lower - value if value < lower else max(value - upper, 0)
            inside.append(lower <= value <= upper)
            scores.append(upper - lower + 10 * miss)
            errors.append(abs(value - middle))

        assert validation.loc["Holdout Observations", name] == len(errors)
        assert validation.loc["MAE", name] == pytest.approx(np.mean(errors))
        assert validation.loc["Coverage", name] == pytest.approx(np.mean(inside))
        assert validation.loc["Interval Score", name] == pytest.approx(np.mean(scores))


def test_out_of_sample_validation_takes_the_season_given(monthly_sales):
    econometrics = Econometrics(data=monthly_sales, rounding=None)
    default, yearly, quarterly = (
        econometrics.get_out_of_sample_validation(
            model="exponential_smoothing",
            method="holt_winters",
            seasonal_periods=seasonal_periods,
        ).loc["Interval Score", "Full"]
        for seasonal_periods in (None, 12, 3)
    )
    assert default == pytest.approx(yearly)
    assert yearly < quarterly


def test_out_of_sample_validation_leaves_a_short_series_empty(monthly_sales):
    # Eight of ten values are too few to fit, which does not affect the other series.
    sales = monthly_sales.copy()
    sales["Short"] = sales["Full"].where(np.arange(120) >= 110)
    validation = Econometrics(data=sales).get_out_of_sample_validation(
        model="exponential_smoothing"
    )
    assert validation["Short"].isna().all()
    assert validation["Full"].notna().all()


def test_out_of_sample_validation_refuses_unknown_smoothing_arguments(monthly_sales):
    econometrics = Econometrics(data=monthly_sales)
    with pytest.raises(InvalidArgumentError, match="method must be one of"):
        econometrics.get_out_of_sample_validation(
            model="exponential_smoothing", method="arima"
        )
    with pytest.raises(InvalidArgumentError, match="between 0 and 1"):
        econometrics.get_out_of_sample_validation(
            model="exponential_smoothing", confidence=95
        )


def test_level_significance_on_any_data(monthly_rates):
    econometrics = Econometrics(data=monthly_rates, rounding=None)

    significance = econometrics.get_level_significance(period="monthly")
    assert list(significance.index) == ["United States", "Germany"]

    for country in significance.index:
        history = monthly_rates[country]
        latest = history.iloc[-1]
        row = significance.loc[country]
        assert row["Latest Value"] == pytest.approx(latest)
        assert row["Start Date"] == "2000-01"
        assert row["Percentile"] == pytest.approx((history.iloc[:-1] < latest).mean())
        # The dates are the months of the data, the last at least as high and as low.
        for column, as_far in (
            ("Highest Since", history >= latest),
            ("Lowest Since", history <= latest),
        ):
            earlier = as_far.iloc[:-1]
            expected = str(earlier[earlier].index[-1]) if earlier.any() else None
            assert (row[column] if isinstance(row[column], str) else None) == expected

    # At the dates they are observed (the default), the months are their last days.
    daily = econometrics.get_level_significance()
    assert daily.loc["Germany", "Start Date"] == "2000-01-31"


def test_level_significance_on_the_toolkit(econometrics_module):
    significance = econometrics_module.get_level_significance()

    # The traded close of every ticker, the Benchmark only when asked for.
    assert "Benchmark" not in significance.index
    assert significance["Percentile"].between(0, 1).all()
    assert (
        "Benchmark"
        in econometrics_module.get_level_significance(include_benchmark=True).index
    )


def test_spreads_and_streaks_on_any_data():
    months = pd.period_range("2021-05", periods=6, freq="M")
    prices = pd.DataFrame(
        {
            "Producer Price Index YoY": [0.09, 0.088, -0.013, -0.007, 0.005, 0.057],
            "Inflation Rate YoY": [0.013, 0.011, 0.021, 0.018, 0.010, 0.007],
        },
        index=months,
    )
    econometrics = Econometrics(data=prices, rounding=None)

    # The spread is named after both series and measured like any series; the name of the
    # subtracted series is matched without regard to case.
    spread = econometrics.get_level_significance(
        period="monthly", spread_over="inflation rate yoy"
    )
    assert list(spread.index) == ["Producer Price Index YoY - Inflation Rate YoY"]
    assert spread.iloc[0]["Latest Value"] == pytest.approx(0.05)
    assert spread.iloc[0]["Highest Since"] == "2021-06"

    streaks = econometrics.get_streaks(period="monthly")
    assert streaks.loc["Producer Price Index YoY", "Run Start"] == "2021-09"
    assert streaks.loc["Producer Price Index YoY", "Previous Run Length"] == 2
    assert streaks.loc["Inflation Rate YoY", "Run Length"] == 6  # noqa: PLR2004

    spread_streaks = econometrics.get_streaks(
        period="monthly", spread_over="Inflation Rate YoY"
    )
    assert spread_streaks.iloc[0]["Run Start"] == "2021-10"
    assert spread_streaks.iloc[0]["Previous Run Start"] == "2021-07"

    # Changes count rises and falls: the producer prices rose in the last two months.
    rises = Econometrics(data=prices, changes="difference").get_streaks(
        period="monthly", column="Return"
    )
    assert rises.loc["Producer Price Index YoY", "Run Length"] == 3  # noqa: PLR2004

    # An unknown series or a spread without a second series is explained.
    with pytest.raises(InvalidArgumentError, match="not one of the series"):
        econometrics.get_streaks(spread_over="Unemployment")
    with pytest.raises(InvalidArgumentError, match="second series"):
        Econometrics(data=prices[["Inflation Rate YoY"]]).get_level_significance(
            spread_over="Inflation Rate YoY"
        )


def test_move_significance_counts_a_year_in_the_series_own_observations(monthly_rates):
    econometrics = Econometrics(data=monthly_rates, changes="difference", rounding=None)

    significance = econometrics.get_move_significance()

    # A monthly series at its own dates: a year is 12 changes, so the window is the
    # minimum of 20 changes (not 252 months), and the first measure follows 20 changes.
    first = significance["Volatility Multiple"]["United States"].first_valid_index()
    assert first == pd.Period("2001-10-31", "D")

    changes = monthly_rates["United States"].diff().dropna()
    expected = changes.iloc[20] / changes.iloc[:20].std(ddof=1)
    assert significance["Volatility Multiple"]["United States"].loc[
        first
    ] == pytest.approx(expected)

    # The same as asking for the monthly period, which counts a year in months already.
    monthly = econometrics.get_move_significance(period="monthly")
    assert monthly["Volatility Multiple"]["United States"].notna().sum() == (
        significance["Volatility Multiple"]["United States"].notna().sum()
    )


def test_move_significance_of_a_quarterly_series_has_values():
    rng = np.random.default_rng(2)
    gdp = pd.Series(
        100 * np.exp(np.cumsum(rng.normal(0.005, 0.02, 120))),
        index=pd.period_range("1996Q1", periods=120, freq="Q"),
        name="GDP",
    )

    significance = Econometrics(data=gdp).get_move_significance()

    # 119 changes, the first 20 of which fill the window.
    assert significance["Volatility Multiple"]["GDP"].notna().sum() == 99


def test_changes_none_as_text_is_the_same_as_none(monthly_rates):
    as_text = Econometrics(data=monthly_rates, changes="none")
    as_none = Econometrics(data=monthly_rates, changes=None)

    pd.testing.assert_frame_equal(
        as_text._get_series_column("daily", "Return"),
        as_none._get_series_column("daily", "Return"),
    )
    pd.testing.assert_frame_equal(
        as_text._get_series_column("daily", "Return"),
        as_text._get_series_column("daily", "Adj Close"),
    )


def test_chow_test_puts_the_period_with_the_break_date_after_it():
    rng = np.random.default_rng(4)
    index = pd.period_range("2015-01", periods=96, freq="M")
    market = rng.normal(0, 0.04, 96)
    beta = np.where(np.arange(96) < 60, 0.8, 1.6)
    asset = beta * market + rng.normal(0, 0.01, 96)
    econometrics = Econometrics(
        data=pd.DataFrame({"Asset": asset, "Market": market}, index=index),
        changes=None,
        rounding=None,
    )

    # 2020-01-15 falls in January 2020 (position 60), which belongs to the "after" sample
    # with monthly data, as the date itself would with daily data.
    result = econometrics.get_chow_test(break_date="2020-01-15", period="monthly")

    def rss(rows: slice) -> float:
        x = np.column_stack([np.ones(len(market[rows])), market[rows]])
        residuals = asset[rows] - x @ np.linalg.lstsq(x, asset[rows], rcond=None)[0]
        return float(residuals @ residuals)

    pooled, split = rss(slice(None)), rss(slice(None, 60)) + rss(slice(60, None))
    expected = ((pooled - split) / 2) / (split / (96 - 4))
    assert result["Chow F-Statistic"] == pytest.approx(expected)


def test_a_daily_series_with_weekends_counts_a_calendar_year():
    from financetoolkit.econometrics.helpers import get_observations_per_year

    every_day = pd.date_range("2024-01-01", periods=400, freq="D")
    weekdays = pd.bdate_range("2024-01-01", periods=400)
    one_saturday = weekdays.append(pd.DatetimeIndex(["2025-02-01"])).sort_values()

    assert get_observations_per_year(every_day) == 365
    assert get_observations_per_year(weekdays) == 252
    assert get_observations_per_year(one_saturday) == 252


def test_streaks_list_every_run_and_keep_one_sign():
    months = pd.period_range("2008-04", periods=9, freq="M")
    data = (
        pd.DataFrame(
            {
                "Euro Area": [3.6, 3.7, 4.0, 4.1, 3.8, 3.7, 3.5, 3.2, 3.4],
                "Germany": [2.0, 2.5, 3.0, 3.9, 3.9, 3.6, 3.8, 3.8, 3.8],
            },
            index=months,
        )
        / 100
    )
    econometrics = Econometrics(data=data, rounding=None)

    runs = econometrics.get_streaks(period="monthly", level=0.037, runs=True)

    assert runs.index.names == ["Series", "Run"]
    assert list(runs.loc["Euro Area", "Sign"]) == [
        "Below Level",
        "At Level",
        "Above Level",
        "At Level",
        "Below Level",
    ]
    assert runs.loc[("Germany", 2), "Start"] == "2008-07"
    assert runs.loc[("Germany", 2), "Length"] == 2  # noqa: PLR2004
    assert runs.loc[("Germany", 2), "Peak"] == pytest.approx(0.039)
    assert runs.loc[("Germany", 2), "Peak Date"] == "2008-07"

    # A sign keeps those runs, numbered as in the full table.
    above = econometrics.get_streaks(period="monthly", level=0.037, sign="Above Level")
    assert list(above.index) == [("Euro Area", 3), ("Germany", 2), ("Germany", 4)]
    assert set(above["Sign"]) == {"Above Level"}

    # The signs are those of the level, or of zero without one.
    with pytest.raises(InvalidArgumentError, match="Positive"):
        econometrics.get_streaks(sign="Above Level")


@pytest.mark.parametrize(
    ("method", "arguments"),
    [
        ("get_move_significance", {}),
        ("get_markov_regime_switching", {"probabilities": True}),
        ("get_time_varying_beta", {"independent_ticker": "C"}),
        ("get_pairs_trading", {"time_series": True}),
        ("get_window_change_by_year", {}),
        ("get_coherence", {"against": "C"}),
    ],
)
def test_series_of_different_dates_come_back_in_order(method, arguments):
    rng = np.random.default_rng(3)
    index = pd.period_range("2020-01-01", periods=900, freq="D")
    prices = pd.DataFrame(
        {ticker: 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 900))) for ticker in "ABC"},
        index=index,
    )
    # The first series lists two years later and is closed on dates the others trade, the last
    # three among them (an exchange's holidays), so a date or year only a later series has
    # would join after the last one.
    prices.iloc[:700, 0] = np.nan
    prices.iloc[[750, 800, 897, 898, 899], 0] = np.nan

    result = getattr(Econometrics(data=prices), method)(**arguments)

    assert not result.empty
    assert result.index.is_monotonic_increasing
