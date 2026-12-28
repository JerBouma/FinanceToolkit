"""A date range without returns gives the period-wise methods an empty result, not an error."""

from functools import partial

import numpy as np
import pandas as pd
import pytest

from financetoolkit import helpers
from financetoolkit.econometrics.diagnostics import (
    diagnostics_model,
    independence_model,
    normality_model,
)
from financetoolkit.models import helpers as models_helpers
from financetoolkit.models.valuation import damodaran_model
from financetoolkit.performance import performance_model
from financetoolkit.performance.helpers import (
    determine_within_dataset,
    get_rolling_factor_slope,
)
from financetoolkit.risk import risk_model
from financetoolkit.risk.liquidity import market_liquidity_model
from financetoolkit.risk.value_at_risk import cvar_model, evar_model, var_model
from financetoolkit.risk.volatility import garch_model


def _returns() -> pd.DataFrame:
    """Two quarters of daily returns with a (period, date) index."""
    dates = pd.period_range("2023-01-01", "2023-06-30", freq="D")
    index = pd.MultiIndex.from_arrays(
        [dates.asfreq("Q"), dates], names=["period", "date"]
    )
    values = np.random.default_rng(42).normal(0, 0.01, (len(dates), 2))

    return pd.DataFrame(values, index=index, columns=["AAPL", "MSFT"])


ONE_ROW_PER_PERIOD = [
    risk_model.get_max_drawdown,
    risk_model.get_skewness,
    risk_model.get_kurtosis,
    partial(risk_model.get_conditional_drawdown_at_risk, alpha=0.05),
    risk_model.get_max_drawdown_duration,
    risk_model.get_max_drawdown_recovery_time,
    risk_model.get_downside_deviation,
    partial(var_model.get_var_gaussian, alpha=0.05),
    partial(var_model.get_var_studentt, alpha=0.05),
    partial(var_model.get_var_evt, alpha=0.05),
    partial(var_model.get_var_cornish_fisher, alpha=0.05),
    partial(cvar_model.get_cvar_gaussian, alpha=0.05),
    partial(cvar_model.get_cvar_studentt, alpha=0.05),
    partial(cvar_model.get_cvar_laplace, alpha=0.05),
    partial(cvar_model.get_cvar_logistic, alpha=0.05),
    partial(cvar_model.get_cvar_cornish_fisher, alpha=0.05),
    partial(cvar_model.get_cvar_evt, alpha=0.05),
    partial(evar_model.get_evar_gaussian, alpha=0.05),
    performance_model.get_burke_drawdown_measure,
    performance_model.get_gain_to_pain_ratio,
]

# A block of rows per period, or a row per date within the periods.
ROWS_WITHIN_PERIODS = [
    risk_model.get_hill_estimator,
    market_liquidity_model.get_roll_spread,
    diagnostics_model.get_arch_lm_test,
    diagnostics_model.get_jarque_bera_test,
    diagnostics_model.get_ljung_box_test,
    diagnostics_model.get_variance_ratio_test,
    diagnostics_model.get_cusum_test,
    partial(
        diagnostics_model.get_cusum_test,
        method="chu_stinchcombe_white",
        time_series=True,
    ),
    independence_model.get_bds_test,
    independence_model.get_runs_test,
    normality_model.get_normality_test,
    garch_model.get_garch,
    garch_model.get_gjr_garch,
    garch_model.get_egarch,
    garch_model.get_garch_family,
]

FORECASTS = [
    garch_model.get_garch_forecast,
    garch_model.get_gjr_garch_forecast,
    garch_model.get_egarch_forecast,
    garch_model.get_garch_family_forecast,
]


@pytest.mark.parametrize("function", ONE_ROW_PER_PERIOD + ROWS_WITHIN_PERIODS)
def test_model_without_returns_keeps_its_shape(function):
    returns = _returns()

    result = function(returns.iloc[:0])
    expected = function(returns)

    assert result.empty
    assert result.index.nlevels == expected.index.nlevels
    pd.testing.assert_index_equal(
        result.columns, expected.columns, check_order=False, exact=False
    )


@pytest.mark.parametrize("function", FORECASTS)
def test_forecast_without_returns_has_no_periods(function):
    assert function(_returns().iloc[:0]).empty


@pytest.mark.parametrize("function", [garch_model.get_garch, *FORECASTS])
def test_periods_without_any_return_give_an_empty_result(function):
    assert function(_returns() * np.nan).empty


def test_capm_residuals_without_returns():
    returns = _returns().iloc[:0]
    beta = pd.DataFrame(columns=returns.columns, dtype=float)

    result = performance_model.get_capm_residuals(returns, beta, returns["AAPL"])

    pd.testing.assert_frame_equal(result, returns)


def test_trailing_within_periods_without_returns():
    returns = _returns().iloc[:0]

    pd.testing.assert_frame_equal(
        models_helpers.trailing_within_periods(returns, 4), returns
    )


def test_concat_periods_concatenates_the_results():
    frames = [pd.DataFrame({"AAPL": [1.0]}), pd.DataFrame({"AAPL": [2.0]})]

    pd.testing.assert_frame_equal(
        helpers.concat_periods(frames, axis=0), pd.concat(frames, axis=0)
    )


def _toolkit(monkeypatch, without_rows: bool):
    """A Toolkit on the recorded prices, or on none of their rows, in strict mode."""
    from tests.risk.test_risk_controller import (  # noqa: PLC0415
        _toolkit_with_historical,
    )

    monkeypatch.setenv("FINANCETOOLKIT_STRICT_ERRORS", "1")
    toolkit = _toolkit_with_historical(
        pd.read_pickle("tests/datasets/historical_dataset.pickle")
    )

    # Supplied so no period downloads them.
    toolkit._daily_treasury_data = pd.read_pickle("tests/datasets/treasury_data.pickle")

    for name in (
        ("_get_module_historical_data", "_get_module_risk_free_rate")
        if without_rows
        else ()
    ):
        original = getattr(toolkit, name)
        monkeypatch.setattr(
            toolkit,
            name,
            lambda *args, original=original, **kwargs: original(*args, **kwargs).iloc[
                :0
            ],
        )

    return toolkit


@pytest.fixture(name="toolkit_without_returns")
def fixture_toolkit_without_returns(monkeypatch):
    """A Toolkit of which the prices and risk free rate of every period have no rows."""
    return _toolkit(monkeypatch, without_rows=True)


@pytest.mark.parametrize(
    ("module", "method"),
    [
        ("risk", "get_skewness"),
        ("risk", "get_kurtosis"),
        ("risk", "get_entropic_value_at_risk"),
        ("risk", "get_hill_estimator"),
        ("risk", "get_maximum_drawdown_duration"),
        ("risk", "get_garch"),
        ("performance", "get_burke_ratio"),
        ("performance", "get_gain_to_pain_ratio"),
        ("performance", "get_calmar_ratio"),
    ],
)
def test_controller_without_returns(toolkit_without_returns, module, method):
    result = getattr(getattr(toolkit_without_returns, module), method)(
        period="quarterly", within_period=True
    )

    assert isinstance(result, pd.DataFrame)
    assert result.empty
    assert {"AAPL", "MSFT"} <= set(result.columns.get_level_values(-1))


@pytest.mark.parametrize("module", ["risk", "performance"])
def test_collect_all_metrics_without_returns(toolkit_without_returns, module):
    result = getattr(toolkit_without_returns, module).collect_all_metrics()

    assert result.empty


WITHIN = {"period": "quarterly", "within_period": True}

# Each gives the columns it gives with returns, and no rows.
SAME_COLUMNS = [
    ("risk", "get_maximum_drawdown", WITHIN),
    ("risk", "get_drawdown_series", {}),
    ("risk", "get_drawdown_table", {}),
    ("risk", "get_drawdown_statistics", {}),
    ("risk", "get_maximum_drawdown_duration", {"rolling": 20}),
    ("risk", "get_conditional_value_at_risk", {"rolling": 20}),
    ("risk", "get_share_turnover", {"rolling": 20}),
    ("risk", "get_garch_forecast", {}),
    ("risk", "get_garch_simulation", {}),
    ("risk", "get_acerbi_szekely_test", {}),
    ("performance", "get_kelly_criterion", {"period": "quarterly"}),
    ("performance", "get_variability_weighted_return", {"period": "quarterly"}),
    ("performance", "get_d_ratio", {"period": "quarterly", "within_period": False}),
    (
        "performance",
        "get_rachev_ratio",
        {"period": "quarterly", "within_period": False},
    ),
    ("performance", "get_beta_fragility", {}),
    ("performance", "get_return_statistics", {}),
    ("performance", "get_return_statistics", WITHIN),
    ("performance", "get_strategy_risk", WITHIN),
    ("performance", "get_sharpe_ratio_difference_test", {}),
    ("performance", "get_bull_bear_beta", {}),
    ("performance", "get_risk_decomposition", {}),
    ("performance", "get_capital_market_line", {}),
    ("performance", "get_market_timing_model", {}),
    ("econometrics", "get_hjorth_parameters", {"rolling": 20}),
]


@pytest.mark.parametrize(("module", "method", "arguments"), SAME_COLUMNS)
def test_controller_without_returns_keeps_the_columns(
    monkeypatch, module, method, arguments
):
    expected = getattr(
        getattr(_toolkit(monkeypatch, without_rows=False), module), method
    )(**arguments)
    result = getattr(getattr(_toolkit(monkeypatch, without_rows=True), module), method)(
        **arguments
    )

    if isinstance(expected, pd.Series):
        assert set(expected.index) <= set(result.index)
    else:
        assert set(expected.columns) <= set(result.columns)


@pytest.mark.parametrize(
    ("method", "arguments"),
    [
        ("get_fama_and_french_model", {}),
        ("get_fama_and_french_model", {"method": "simple"}),
        ("get_fama_and_french_model", {"show_full_results": True}),
        ("get_fama_and_french_model", {"include_daily_residuals": True}),
        (
            "get_fama_and_french_model",
            {"method": "simple", "include_daily_residuals": True},
        ),
        ("get_carhart_four_factor_model", {}),
        ("get_factor_asset_correlations", {}),
    ],
)
def test_factor_models_without_returns(
    toolkit_without_returns, monkeypatch, method, arguments
):
    dates = pd.period_range("2019-01-01", "2023-01-01", freq="D")
    factors = pd.DataFrame(
        0.001, index=dates, columns=["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF", "Mom"]
    )
    performance = toolkit_without_returns.performance
    monkeypatch.setattr(
        performance, "_get_fama_and_french_dataset", lambda *args, **kwargs: factors
    )
    for name, columns in (
        ("obtain_fama_and_french_three_factor_dataset", ["Mkt-RF", "SMB", "HML", "RF"]),
        ("obtain_carhart_momentum_dataset", ["Mom"]),
    ):
        monkeypatch.setattr(
            performance_model,
            name,
            lambda *args, columns=columns, **kwargs: factors[columns],
        )

    result = getattr(performance, method)(**arguments)

    # The daily residuals come as a second table, the statistics alone do not.
    assert isinstance(result, tuple) == ("include_daily_residuals" in arguments)

    for table in result if isinstance(result, tuple) else (result,):
        assert table.empty


@pytest.mark.parametrize(
    ("module", "method", "arguments"),
    [
        ("models", "get_gordon_growth_model", {}),
        ("models", "get_optimal_capital_structure", {}),
        ("ratios", "get_dividend_yield", {}),
        ("ratios", "get_fundamental_signals", {}),
        ("technicals", "collect_all_indicators", {"period": "quarterly"}),
        ("technicals", "get_relative_strength", {"period": "quarterly"}),
    ],
)
def test_other_modules_without_prices(
    toolkit_without_returns, monkeypatch, module, method, arguments
):
    ratings = pd.DataFrame({"Firm Type": ["Large"]})
    monkeypatch.setattr(damodaran_model, "get_synthetic_rating_table", lambda: ratings)
    result = getattr(getattr(toolkit_without_returns, module), method)(**arguments)

    assert isinstance(result, pd.DataFrame)


@pytest.mark.parametrize("method", ["get_vif", "get_non_nested_test"])
def test_regression_without_observations_says_so(toolkit_without_returns, method):
    with pytest.raises(ValueError, match="observations"):
        getattr(toolkit_without_returns.econometrics, method)()


def test_rolling_factor_slope_without_returns():
    returns = pd.DataFrame(
        index=pd.PeriodIndex([], freq="M"), columns=["AAPL"], dtype=float
    )
    factors = pd.DataFrame(index=returns.index, columns=["Liquidity"], dtype=float)

    result = get_rolling_factor_slope(returns, factors, "Liquidity", 60, 24)

    pd.testing.assert_frame_equal(result, returns)


def test_grouped_correlations_without_rows():
    factors = pd.DataFrame(
        index=pd.PeriodIndex([], freq="D"), columns=["Mkt-RF", "SMB"], dtype=float
    )

    result = determine_within_dataset(factors, "quarterly", correlation=True)

    assert result.empty and result.index.nlevels == 2
    assert list(result.columns) == ["Mkt-RF", "SMB"]


def test_rolling_rachev_ratio_of_a_series_without_values_has_no_rows():
    """Rolling values are per date, so dates without one are dropped."""
    returns = pd.Series(
        np.nan, index=pd.period_range("2024-01-01", periods=5, freq="D")
    )

    assert performance_model.get_rachev_ratio(returns, window=3).empty
