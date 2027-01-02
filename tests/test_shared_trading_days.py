"""Shared Trading Days Tests

Two series that trade on different days are compared over the same span of time: on a Monday, a
stock's return runs from Friday, so the return of a coin next to it does as well. A coin with a price
on every day therefore gives what the same coin gives with only its weekday closes. Every model
function of returns and a benchmark is found and checked, so a new one is covered as soon as it
exists; the methods that pair the tickers of a Toolkit are listed in PAIRED_METHODS.
"""

import importlib
import inspect
import pkgutil

import numpy as np
import pandas as pd
import pytest

from financetoolkit import Toolkit, historical_model, performance, risk
from financetoolkit.econometrics.econometrics_controller import Econometrics
from financetoolkit.helpers import enrich_historical_data
from financetoolkit.performance import performance_model

# From a Monday to a Friday, so the first date is one both trade.
DAYS = pd.period_range("2021-01-04", "2023-12-29", freq="D")
WEEKDAYS = DAYS[DAYS.dayofweek < 5]  # noqa: PLR2004

RETURNS = ("returns", "asset_returns", "excess_returns")
BENCHMARKS = ("benchmark_returns", "benchmark_excess_returns", "market_returns")
REQUIRED = {
    "alpha": 0.05,
    "periods_per_year": 252,
    "window": 60,
    "method": "standardized",
    "power": 2,
}
NOT_PAIRED = {
    "get_price_delay": "takes weekly returns, which every series has",
    "get_paired_windows": "yields the windows of a measure that is checked itself",
    "match_benchmark_columns": "arranges the benchmark, without a calculation",
    "get_benchmark_frame": "arranges the benchmark, without a calculation",
}
PAIRED_METHODS = (
    ("risk", "get_tail_dependence_coefficient", {}),
    ("risk", "get_copula_parameters", {}),
    ("risk", "get_best_fitting_copula", {}),
    ("risk", "get_covar", {}),
    ("performance", "get_beta", {}),
    ("performance", "get_bull_bear_beta", {}),
    ("performance", "get_capture_ratios", {}),
    ("performance", "get_capital_market_line", {}),
    ("performance", "get_market_timing_model", {}),
    ("performance", "get_risk_decomposition", {}),
    ("performance", "get_coskewness", {}),
    ("performance", "get_information_ratio", {}),
    ("performance", "get_tracking_error", {}),
    ("performance", "get_sharpe_ratio_difference_test", {}),
    ("econometrics", "get_correlation", {}),
    ("econometrics", "get_coherence", {}),
    ("econometrics", "get_connectedness", {}),
    ("econometrics", "get_granger_causality", {}),
    ("econometrics", "get_local_projections", {}),
    ("econometrics", "get_quantile_regression", {}),
    ("econometrics", "get_time_varying_beta", {}),
    ("econometrics", "get_nyblom_test", {"method": "ols"}),
)


def random_walk(index: pd.PeriodIndex, seed: int, volatility: float) -> pd.Series:
    returns = np.random.default_rng(seed).normal(0.0002, volatility, len(index))
    return pd.Series(100 * np.cumprod(1 + returns), index)


COIN = random_walk(DAYS, 1, 0.02)
STOCK = (COIN**0.5 * random_walk(DAYS, 2, 0.008)).loc[WEEKDAYS]
BENCHMARK = (COIN**0.5 * random_walk(DAYS, 3, 0.005)).loc[WEEKDAYS]


def benchmark_functions() -> list:
    functions = {}
    for package in (performance, risk):
        for module in pkgutil.walk_packages(package.__path__, f"{package.__name__}."):
            if not module.name.endswith("_model"):
                continue
            for name, function in inspect.getmembers(
                importlib.import_module(module.name), inspect.isfunction
            ):
                parameters = inspect.signature(function).parameters
                if (
                    function.__module__ == module.name
                    and name.startswith("get_")
                    and name not in NOT_PAIRED
                    and next(iter(parameters)) in RETURNS
                    and any(parameter in BENCHMARKS for parameter in parameters)
                    and all(
                        parameter.default is not parameter.empty
                        or parameter.name in (*RETURNS, *BENCHMARKS, *REQUIRED)
                        for parameter in parameters.values()
                    )
                ):
                    functions[name] = function
    return list(functions.values())


def numbers(result) -> np.ndarray:
    if isinstance(result, dict):
        result = tuple(result.values())
    if isinstance(result, tuple):
        return np.concatenate([numbers(part) for part in result])
    if isinstance(result, pd.DataFrame):
        result = result.select_dtypes("number")
    values = np.asarray(result, dtype=float).ravel()
    return values[~np.isnan(values)]


def test_the_functions_of_returns_and_a_benchmark_are_found():
    names = {function.__name__ for function in benchmark_functions()}

    assert {"get_beta", "get_correlation", "get_co_moment", "get_capture_ratio"} < names


@pytest.mark.parametrize(
    "function", benchmark_functions(), ids=lambda function: function.__name__
)
def test_a_model_pairs_returns_over_the_same_span(function):
    parameters = inspect.signature(function).parameters
    results = []

    for coin, dates in ((COIN, DAYS), (COIN.loc[WEEKDAYS], WEEKDAYS)):
        returns = coin.pct_change()
        arguments = {
            name: REQUIRED[name]
            for name, parameter in parameters.items()
            if name in REQUIRED and parameter.default is parameter.empty
        }
        for name in parameters:
            if name in BENCHMARKS:
                arguments[name] = BENCHMARK.pct_change().reindex(dates)
        try:
            result = function(returns.to_frame("Coin"), **arguments)
        except (AttributeError, KeyError, TypeError, ValueError):
            # A function of one asset.
            result = function(returns, **arguments)
        results.append(numbers(result))

    assert len(results[1])
    np.testing.assert_allclose(*results, rtol=1e-6, atol=1e-9)


def build(coin: pd.Series) -> Toolkit:
    frames = {}
    for name, close in {"COIN": coin, "STOCK": STOCK, "Benchmark": BENCHMARK}.items():
        frame = pd.DataFrame(
            dict.fromkeys(["Open", "High", "Low", "Close", "Adj Close"], close)
        ).assign(Volume=1e6, Dividends=0.0)
        frames[name] = enrich_historical_data(frame, return_column="Adj Close")
    historical = (
        pd.concat(frames).unstack(level=0).reindex(list(frames), level=1, axis=1)
    )
    historical = historical_model.fill_non_trading_days(historical).sort_index()

    toolkit = Toolkit(
        ["COIN", "STOCK"],
        historical=historical,
        convert_currency=False,
        sleep_timer=False,
        start_date=str(DAYS[0]),
        end_date=str(DAYS[-1]),
    )
    # Without a risk-free rate, whose own compounding is not what is compared.
    treasury = pd.read_pickle("tests/datasets/treasury_data.pickle")
    treasury = pd.DataFrame(0.0, index=historical.index, columns=treasury.columns)
    toolkit._daily_historical_data = historical
    toolkit._daily_treasury_data = toolkit._align_treasury_data_to_trading_days(
        treasury
    )
    toolkit._daily_risk_free_rate = toolkit._daily_treasury_data.xs(
        "10 Year", level=1, axis=1
    )
    return toolkit


@pytest.fixture(scope="module")
def toolkits() -> tuple[Toolkit, Toolkit]:
    return build(COIN), build(COIN.loc[WEEKDAYS])


@pytest.mark.parametrize(
    ("module", "method", "arguments"),
    PAIRED_METHODS,
    ids=[method for _, method, _ in PAIRED_METHODS],
)
def test_a_method_pairs_the_tickers_over_the_same_span(
    toolkits, module, method, arguments
):
    every_day, weekdays = (
        pd.DataFrame(getattr(getattr(toolkit, module), method)(**arguments))
        for toolkit in toolkits
    )

    # The epsilon also holds the return of the whole period, which for the coin ends on New
    # Year's Eve also when that is a Saturday.
    every_day, weekdays = (
        (
            result.drop(columns="Regression Epsilon", level=1, errors="ignore")
            if result.columns.nlevels > 1
            else result
        )
        for result in (every_day, weekdays)
    )

    assert not weekdays.empty
    pd.testing.assert_frame_equal(
        every_day.dropna(how="all"),
        weekdays.dropna(how="all"),
        check_dtype=False,
        check_freq=False,
        rtol=1e-3,
        atol=2e-4,
    )


@pytest.mark.parametrize(
    ("changes", "combine"),
    [
        ("percentage", lambda change: (1 + change).prod() - 1),
        ("log", np.sum),
        ("difference", np.sum),
    ],
)
def test_changes_of_supplied_data_combine_the_way_they_are_calculated(changes, combine):
    data = pd.DataFrame({"Coin": COIN * 10, "Stock": STOCK})
    econometrics = Econometrics(data=data, changes=changes)
    every_day = econometrics._get_series_column("daily", "Return")["Coin"]

    shared = econometrics._get_series_column("daily", "Return", ["Coin", "Stock"])

    # The last Monday holds the changes of the Saturday, the Sunday and the Monday.
    assert shared.loc["2023-12-25", "Coin"] == pytest.approx(
        combine(every_day.loc["2023-12-23":"2023-12-25"])
    )


def test_a_ticker_paired_with_itself_is_one_series_twice(toolkits):
    result = toolkits[0].risk.get_covar(conditioning_ticker="Benchmark")

    assert result["Quantile Regression Slope"].to_numpy() == pytest.approx(1)


def test_a_period_in_which_the_first_ticker_did_not_trade_keeps_its_place():
    dates = WEEKDAYS[:40]
    index = pd.MultiIndex.from_arrays([dates.asfreq("W"), dates])
    returns = pd.DataFrame(
        np.random.default_rng(4).normal(size=(40, 2)) / 100, index, ["Shanghai", "US"]
    )
    returns.loc[index[10:15], "Shanghai"] = np.nan
    market = returns["US"] * 0.5 + 0.001 * np.arange(40) % 0.003

    for function in (
        performance_model.get_correlation,
        performance_model.get_sharpe_ratio_difference_test,
    ):
        result = function(returns, market)
        assert result.index.equals(index.get_level_values(0).unique())
        assert result["Shanghai"].iloc[2:3].isna().to_numpy().all()


def test_window_lengths_are_not_taken_for_row_numbers():
    returns = pd.DataFrame({"A": np.random.default_rng(5).normal(size=44) / 100})
    market = returns["A"].mul(0.5).where(returns.index != 20)  # noqa: PLR2004

    result = performance_model.get_outperformance_probability(
        returns, market, windows=[1, 3]
    )

    assert result.index.tolist() == [1, 3]


def test_a_ticker_named_like_a_factor_is_kept_apart_from_it(toolkits, monkeypatch):
    toolkit = toolkits[1]
    factors = pd.DataFrame(
        np.random.default_rng(6).normal(size=(len(WEEKDAYS), 6)) / 100,
        WEEKDAYS,
        ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"],
    )
    module = toolkit.performance
    monkeypatch.setattr(
        module, "_get_fama_and_french_dataset", lambda *_, **__: factors
    )
    named = {"COIN": "RF", "STOCK": "CMA"}
    get_column = module._get_column
    expected = module.get_grs_test()

    monkeypatch.setattr(
        module,
        "_get_column",
        lambda *args, **kwargs: get_column(*args, **kwargs).rename(columns=named),
    )
    monkeypatch.setattr(module, "_tickers_with_returns", list(named.values()))

    # The first date has a price only, so every later one is an observation.
    assert expected["Observations"] == len(WEEKDAYS) - 1
    pd.testing.assert_series_equal(module.get_grs_test(), expected)
