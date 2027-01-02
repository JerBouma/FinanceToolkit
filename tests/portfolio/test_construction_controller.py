"""Portfolio Construction Controller Tests"""

import inspect

import numpy as np
import pandas as pd
import pytest

from financetoolkit.mcp_server.registry import diagnostics_model
from financetoolkit.portfolio.construction.construction_controller import (
    PortfolioConstruction,
)
from financetoolkit.portfolio.construction.optimization import optimization_model
from financetoolkit.portfolio.sources import funds_model
from financetoolkit.utilities.error_model import (
    InvalidArgumentError,
    report_request_failure,
)

# pylint: disable=missing-function-docstring,redefined-outer-name


@pytest.fixture(scope="module")
def portfolio_module(test_toolkit):
    return test_toolkit.portfolio


def test_get_minimum_variance_weights(recorder, portfolio_module):
    recorder.capture(portfolio_module.get_minimum_variance_weights())
    recorder.capture(
        portfolio_module.get_minimum_variance_weights(
            period="weekly", include_benchmark=True
        )
    )


def test_get_maximum_sharpe_weights(recorder, portfolio_module):
    recorder.capture(
        portfolio_module.get_maximum_sharpe_weights(include_benchmark=True)
    )
    recorder.capture(
        portfolio_module.get_maximum_sharpe_weights(
            include_benchmark=True, maximum_weight=0.5
        )
    )


def test_get_mean_variance_weights(recorder, portfolio_module):
    recorder.capture(portfolio_module.get_mean_variance_weights(include_benchmark=True))
    recorder.capture(
        portfolio_module.get_mean_variance_weights(
            target_return=0.25, include_benchmark=True
        )
    )


def test_get_mean_variance_weights_unreachable_target(portfolio_module):
    with pytest.raises(InvalidArgumentError, match="cannot be reached"):
        portfolio_module.get_mean_variance_weights(target_return=5.0)


def test_get_efficient_frontier(recorder, portfolio_module):
    frontier = portfolio_module.get_efficient_frontier(points=5, include_benchmark=True)
    recorder.capture(frontier)
    # Every portfolio is fully invested and the returns rise along the frontier.
    assert np.allclose(
        frontier[["AAPL", "MSFT", "Benchmark"]].sum(axis=1), 1, atol=1e-3
    )
    assert frontier["Expected Return"].is_monotonic_increasing


def test_get_risk_parity_weights(recorder, portfolio_module):
    weights = portfolio_module.get_risk_parity_weights(include_benchmark=True)
    recorder.capture(weights)
    assert np.allclose(weights["Risk Contribution"].iloc[:-1], 1 / 3, atol=1e-3)
    recorder.capture(
        portfolio_module.get_risk_parity_weights(
            risk_budget={"AAPL": 0.5, "MSFT": 0.3, "Benchmark": 0.2},
            include_benchmark=True,
        )
    )


def test_get_hierarchical_risk_parity_weights(recorder, portfolio_module):
    recorder.capture(
        portfolio_module.get_hierarchical_risk_parity_weights(include_benchmark=True)
    )
    recorder.capture(
        portfolio_module.get_hierarchical_risk_parity_weights(
            linkage_method="average", include_benchmark=True
        )
    )


def test_get_inverse_volatility_weights(recorder, portfolio_module):
    recorder.capture(portfolio_module.get_inverse_volatility_weights())


def test_get_maximum_diversification_weights(recorder, portfolio_module):
    recorder.capture(portfolio_module.get_maximum_diversification_weights())
    recorder.capture(
        portfolio_module.get_maximum_diversification_weights(
            include_benchmark=True, covariance="denoised"
        )
    )


def test_get_minimum_tracking_error_weights(recorder, portfolio_module):
    recorder.capture(portfolio_module.get_minimum_tracking_error_weights())
    recorder.capture(
        portfolio_module.get_minimum_tracking_error_weights(
            objective="information_ratio", period="weekly"
        )
    )


def test_get_growth_optimal_weights(recorder, portfolio_module):
    recorder.capture(portfolio_module.get_growth_optimal_weights())
    recorder.capture(
        portfolio_module.get_growth_optimal_weights(
            method="approximate", fraction=0.5, include_benchmark=True
        )
    )


def test_the_tracking_error_of_the_portfolio_is_that_of_its_active_returns(
    portfolio_module,
):
    table = portfolio_module.get_minimum_tracking_error_weights(rounding=12)
    returns = portfolio_module._get_returns("daily", True)
    weights = table["Weight"].drop("Portfolio")
    active = returns[weights.index] @ weights - returns["Benchmark"]

    assert table.loc["Portfolio", "Tracking Error"] == pytest.approx(
        active.std() * np.sqrt(252)
    )
    assert table.loc["Portfolio", "Active Return"] == pytest.approx(active.mean() * 252)


def test_fractional_kelly_holds_the_rest_in_cash(portfolio_module):
    full = portfolio_module.get_growth_optimal_weights(rounding=12)
    half = portfolio_module.get_growth_optimal_weights(fraction=0.5, rounding=12)

    assert half.loc["Cash", "Weight"] == pytest.approx(0.5)
    assert half.loc["Portfolio", "Weight"] == pytest.approx(1)
    np.testing.assert_allclose(
        half["Weight"].drop(["Cash", "Portfolio"]),
        full["Weight"].drop("Portfolio") / 2,
    )
    assert half.loc["Portfolio", "Volatility"] == pytest.approx(
        full.loc["Portfolio", "Volatility"] / 2
    )
    assert "Cash" not in full.index


def test_get_hierarchical_equal_risk_contribution_weights(recorder, portfolio_module):
    table = portfolio_module.get_hierarchical_equal_risk_contribution_weights(
        include_benchmark=True
    )
    recorder.capture(table)
    assert table["Weight"].drop("Portfolio").sum() == pytest.approx(1, abs=1e-4)
    recorder.capture(
        portfolio_module.get_hierarchical_equal_risk_contribution_weights(
            clusters=3, linkage_method="average", include_benchmark=True
        )
    )


def test_get_nested_clustered_optimization_weights(recorder, portfolio_module):
    recorder.capture(
        portfolio_module.get_nested_clustered_optimization_weights(
            include_benchmark=True
        )
    )
    recorder.capture(
        portfolio_module.get_nested_clustered_optimization_weights(
            objective="risk_parity", clusters=2, include_benchmark=True
        )
    )


def test_the_minimum_drawdown_portfolio_has_the_lowest_drawdown(portfolio_module):
    table = portfolio_module.get_mean_risk_weights(
        risk_measure="maximum_drawdown", include_benchmark=True, rounding=12
    )
    returns = portfolio_module._get_returns("daily", True)
    weights = table["Weight"].drop("Portfolio")
    cumulative = (returns @ weights).cumsum()
    drawdown = (cumulative.cummax().clip(lower=0) - cumulative).max()

    assert table.loc["Portfolio", "Maximum Drawdown"] == pytest.approx(drawdown)
    assert (
        table.loc["Portfolio", "Maximum Drawdown"]
        <= table["Maximum Drawdown"].drop("Portfolio").min() + 1e-12
    )


def test_get_maximum_omega_weights(recorder, portfolio_module):
    recorder.capture(portfolio_module.get_maximum_omega_weights(include_benchmark=True))
    recorder.capture(
        portfolio_module.get_maximum_omega_weights(
            minimum_acceptable_return=0.0005, period="weekly", include_benchmark=True
        )
    )
    assert portfolio_module.get_maximum_omega_weights(
        minimum_acceptable_return=0.5
    ).empty


def test_get_mean_risk_weights(recorder, portfolio_module):
    table = portfolio_module.get_mean_risk_weights(include_benchmark=True)
    recorder.capture(table)
    # The minimum risk portfolio has no more risk than any asset on its own.
    assert table.loc["Portfolio", "MAD"] <= table["MAD"].drop("Portfolio").min() + 1e-4
    ratio = portfolio_module.get_mean_risk_weights(
        risk_measure="gini_mean_difference",
        objective="maximum_ratio",
        include_benchmark=True,
    )
    recorder.capture(ratio)
    assert (
        ratio.loc["Portfolio", "Gini Mean Difference Ratio"]
        >= ratio["Gini Mean Difference Ratio"].drop("Portfolio").max() - 1e-4
    )
    recorder.capture(
        portfolio_module.get_mean_risk_weights(
            risk_measure="semideviation",
            target_return=0.2,
            minimum_acceptable_return="mean",
            include_benchmark=True,
        )
    )

    # The minimum CVaR portfolio, recorded without its ratio column.
    for alpha in (0.05, 0.01):
        recorder.capture(
            portfolio_module.get_mean_risk_weights(
                risk_measure="cvar",
                alpha=alpha,
                include_benchmark=True,
            ).drop(columns="CVaR Ratio")
        )

    # The maximum CVaR ratio (STARR) portfolio.
    table = portfolio_module.get_mean_risk_weights(
        risk_measure="cvar", objective="maximum_ratio", include_benchmark=True
    )
    recorder.capture(table)
    assert (
        table.loc["Portfolio", "CVaR Ratio"]
        >= table["CVaR Ratio"].drop("Portfolio").max() - 1e-4
    )
    recorder.capture(
        portfolio_module.get_mean_risk_weights(
            risk_measure="cvar",
            objective="maximum_ratio",
            alpha=0.01,
            include_benchmark=True,
        )
    )

    # The minimum drawdown portfolios, recorded without their ratio columns.
    for risk_measure, name in (
        ("cdar", "CDaR"),
        ("maximum_drawdown", "Maximum Drawdown"),
        ("average_drawdown", "Average Drawdown"),
    ):
        recorder.capture(
            portfolio_module.get_mean_risk_weights(
                risk_measure=risk_measure, include_benchmark=True
            ).drop(columns=f"{name} Ratio")
        )

    # Holding nothing has no drawdown, so a net exposure of 0 is refused.
    with pytest.raises(InvalidArgumentError, match="Holding nothing has no drawdown"):
        portfolio_module.get_mean_risk_weights(
            risk_measure="cdar",
            net_exposure=0,
            minimum_weight=-1,
            include_benchmark=True,
        )
    with pytest.raises(InvalidArgumentError, match="risk_measure must be one of"):
        portfolio_module.get_mean_risk_weights(risk_measure="cvaR")


def test_get_risk_parity_weights_risk_measure(recorder, portfolio_module):
    table = portfolio_module.get_risk_parity_weights(
        risk_measure="cvar", include_benchmark=True
    )
    recorder.capture(table)
    assert np.allclose(table["CVaR Contribution"].iloc[:-1], 1 / 3, atol=1e-3)
    recorder.capture(
        portfolio_module.get_risk_parity_weights(
            risk_measure="mad",
            risk_budget={"AAPL": 0.5, "MSFT": 0.3, "Benchmark": 0.2},
            include_benchmark=True,
        )
    )


def test_get_hierarchical_weights_with_other_risk_measures(recorder, portfolio_module):
    table = portfolio_module.get_hierarchical_risk_parity_weights(
        risk_measure="cvar", include_benchmark=True
    )
    recorder.capture(table)
    assert "CVaR" in table.columns
    recorder.capture(
        portfolio_module.get_hierarchical_equal_risk_contribution_weights(
            risk_measure="cdar",
            within_clusters="equal",
            clusters=2,
            include_benchmark=True,
        )
    )
    recorder.capture(
        portfolio_module.get_nested_clustered_optimization_weights(
            risk_measure="mad",
            objective="risk_parity",
            clusters=2,
            include_benchmark=True,
        )
    )
    recorder.capture(
        portfolio_module.get_hierarchical_equal_risk_contribution_weights(
            cluster_criterion="standardized_silhouette", include_benchmark=True
        )
    )


def test_get_schur_complementary_weights(recorder, portfolio_module):
    table = portfolio_module.get_schur_complementary_weights(include_benchmark=True)
    recorder.capture(table)
    # With three assets one half of the first split is a single asset, which leaves
    # nothing to augment, so the weights are those of Hierarchical Risk Parity.
    pd.testing.assert_frame_equal(
        table,
        portfolio_module.get_hierarchical_risk_parity_weights(include_benchmark=True),
    )


def test_get_stacking_weights(recorder, portfolio_module):
    table = portfolio_module.get_stacking_weights(include_benchmark=True)
    recorder.capture(table)
    assert table.loc["Portfolio", "Weight"] == pytest.approx(1, abs=1e-4)
    recorder.capture(
        portfolio_module.get_stacking_weights(
            methods="minimum_variance,risk_parity,equal_weight",
            final_method="inverse_volatility",
            folds=None,
            include_benchmark=True,
        )
    )
    with pytest.raises(InvalidArgumentError, match="methods must be one of"):
        portfolio_module.get_stacking_weights(methods=["random"])


def test_get_black_litterman_weights(recorder, portfolio_module):
    market = {"AAPL": 2.0, "MSFT": 1.5}
    recorder.capture(
        portfolio_module.get_black_litterman_weights(market_weights=market)
    )
    recorder.capture(
        portfolio_module.get_black_litterman_weights(
            views={"MSFT": 0.2, "AAPL-MSFT": -0.05},
            view_confidences={"MSFT": 0.8},
            market_weights=market,
        )
    )


def test_get_risk_contributions(recorder, portfolio_module):
    recorder.capture(portfolio_module.get_risk_contributions())
    contributions = portfolio_module.get_risk_contributions(
        weights={"AAPL": 0.7, "MSFT": 0.3}
    )
    recorder.capture(contributions)
    assert contributions.loc["Total", "Percentage Contribution"] == pytest.approx(1)


def test_get_risk_contributions_unknown_asset(portfolio_module):
    with pytest.raises(InvalidArgumentError, match="not loaded: TSLA"):
        portfolio_module.get_risk_contributions(weights={"TSLA": 1.0})


def _offline_construction(test_toolkit) -> PortfolioConstruction:
    """A Portfolio Construction module whose outside data comes from fixed frames."""
    days = pd.period_range("2020-02-14", "2020-03-31", freq="D")
    rng = np.random.default_rng(3)
    prices = pd.DataFrame(
        100 * np.cumprod(1 + rng.normal(-0.005, 0.02, (len(days), 5)), axis=0),
        index=days,
        columns=["AAPL", "MSFT", "SPY", "XLK", "XLV"],
    )
    # The 13-week Treasury bill yield, in percent, that cash earns in a stress test.
    prices["^IRX"] = 1.5
    # The sector funds of the attribution cover the date range of the assets.
    fund_days = pd.bdate_range("2019-12-31", "2022-12-30").to_period("D")
    sector_funds = pd.DataFrame(
        100 * np.cumprod(1 + rng.normal(0.0003, 0.012, (len(fund_days), 2)), axis=0),
        index=fund_days,
        columns=["XLK", "XLV"],
    )

    def price_function(tickers, start, end):
        if set(tickers) <= set(sector_funds.columns):
            return sector_funds.reindex(columns=tickers)
        return prices.reindex(columns=tickers)

    profile = pd.DataFrame(
        {
            "AAPL": {
                "Sector": "Technology",
                "Country": "US",
                "Market Capitalization": 3,
            },
            "MSFT": {
                "Sector": "Technology",
                "Country": "US",
                "Market Capitalization": 2,
            },
        }
    )

    def funds(kind, tickers):
        if "SPY" in tickers:
            return pd.DataFrame(
                {"SPY": {"Technology": 0.4, "Healthcare": 0.6}}
                if kind == "sector"
                else {"SPY": {"United States": 0.97, "Ireland": 0.03}}
            )
        return pd.DataFrame()

    original = test_toolkit.portfolio
    return PortfolioConstruction(
        tickers=["AAPL", "MSFT"],
        historical_data=original._historical_data,
        risk_free_rate_data=original._risk_free_rate_data,
        benchmark_name="SPY",
        price_function=price_function,
        profile_function=lambda: profile,
        fund_function=funds,
    )


def test_get_stress_test(recorder, test_toolkit):
    construction = _offline_construction(test_toolkit)
    recorder.capture(
        construction.get_stress_test(
            weights={"AAPL": 0.6, "MSFT": 0.4},
            scenarios={"Crash": ("2020-02-19", "2020-03-23")},
        )
    )


def test_get_look_through_exposure(recorder, test_toolkit):
    construction = _offline_construction(test_toolkit)
    recorder.capture(construction.get_look_through_exposure())
    recorder.capture(construction.get_look_through_exposure(by="country"))
    recorder.capture(construction.get_look_through_exposure(by="holdings"))
    with pytest.raises(InvalidArgumentError, match="by must be one of"):
        construction.get_look_through_exposure(by="industry")


def test_look_through_includes_the_benchmark_only_when_requested(test_toolkit):
    portfolio = _offline_construction(test_toolkit)
    report = portfolio.get_look_through_exposure
    assert report().loc["Technology", "Exposure"] == 1
    # The two stocks are in Technology and the fund has 40% in Technology.
    assert report(include_benchmark=True).loc["Technology", "Exposure"] == 0.8

    weights = {"AAPL": 0.5, "Benchmark": 0.5}
    sector = report(weights, include_benchmark=True)
    assert sector.loc["Technology"].tolist() == pytest.approx([0.7, 0.4, 0.3])
    # The option is where the other portfolio methods have it, before the rounding,
    # so a number of decimals given there as before is refused, not taken for a yes.
    assert report(weights, "sector", True).equals(sector)
    with pytest.raises(InvalidArgumentError, match="has to be True or False"):
        report(None, "sector", 2)
    country = report(weights, by="country", include_benchmark=True)
    assert country.loc["United States"].tolist() == pytest.approx([0.985, 0.97, 0.015])
    assert report().loc["Technology", "Exposure"] == 1


def test_look_through_uses_the_benchmark_ticker_in_portfolio_weights(test_toolkit):
    portfolio = _offline_construction(test_toolkit)
    weights = {"AAPL": 0.4, "SPY": 0.6}
    portfolio._portfolio_weights = {"daily": pd.DataFrame([weights])}
    report = portfolio.get_look_through_exposure
    assert report(include_benchmark=True).loc["Technology", "Exposure"] == 0.64
    assert report(weights, include_benchmark=True).equals(
        report(include_benchmark=True)
    )


def test_look_through_adds_direct_and_fund_holdings(test_toolkit):
    portfolio = _offline_construction(test_toolkit)
    portfolio._fund_function = lambda kind, tickers: pd.DataFrame(
        {"SPY": {"AAPL": 0.1, "MSFT": 0.9}} if "SPY" in tickers else {}
    )
    holdings = portfolio.get_look_through_exposure(
        {"AAPL": 0.5, "Benchmark": 0.5}, by="holdings", include_benchmark=True
    )
    assert holdings["Exposure"].to_dict() == pytest.approx({"AAPL": 0.55, "MSFT": 0.45})


def test_look_through_asks_the_benchmark_fund_once(test_toolkit):
    portfolio = _offline_construction(test_toolkit)
    funds, asked = portfolio._fund_function, []
    portfolio._fund_function = lambda kind, tickers: (
        asked.append(kind) if "SPY" in tickers else None
    ) or funds(kind, tickers)
    # A fund against itself has no active exposure, whatever a second request would give.
    itself = portfolio.get_look_through_exposure(
        {"Benchmark": 1}, include_benchmark=True
    )
    assert (itself["Active Exposure"] == 0).all()
    assert asked == ["sector"]
    # Nor is a fund without sector weights asked twice whether it is a fund.
    funds, asked[:] = _fund_without_weights, []
    portfolio.get_look_through_exposure({"Benchmark": 1}, include_benchmark=True)
    assert asked == ["sector", "information"]


def _fund_without_weights(kind, tickers):
    return pd.DataFrame(
        {"SPY": {"Symbol": "SPY"}} if kind == "information" and "SPY" in tickers else {}
    )


def test_look_through_takes_the_benchmark_as_a_fund(test_toolkit, caplog):
    portfolio = _offline_construction(test_toolkit)
    report = portfolio.get_look_through_exposure
    weights = {"AAPL": 0.5, "Benchmark": 0.5}
    with pytest.raises(InvalidArgumentError, match="same asset"):
        report({"Benchmark": 0.5, "SPY": 0.5}, include_benchmark=True)
    # A fund without sector weights is "Unclassified", as an asset without them is.
    portfolio._fund_function = _fund_without_weights
    assert report(weights, include_benchmark=True)["Exposure"].to_dict() == {
        "Technology": 0.5,
        "Unclassified": 0.5,
    }
    assert "is available for SPY, so its weight counts as Unclassified" in caplog.text
    # An index or a stock is no fund: with a weight, long or short, it has nothing to
    # look through.
    portfolio._benchmark_name = "^GSPC"
    for by, given in (
        ("sector", weights),
        ("holdings", weights),
        ("sector", {"AAPL": 1.5, "Benchmark": -0.5}),
    ):
        with pytest.raises(InvalidArgumentError, match="No fund data"):
            report(given, by=by, include_benchmark=True)
    portfolio._benchmark_name = None
    with pytest.raises(InvalidArgumentError, match="benchmark_ticker"):
        report(include_benchmark=True)


def test_look_through_leaves_out_a_benchmark_without_a_weight(test_toolkit):
    portfolio = _offline_construction(test_toolkit)
    portfolio._benchmark_name = "^GSPC"
    funds, asked = portfolio._fund_function, []
    portfolio._fund_function = lambda kind, tickers: asked.append(
        (kind, *tickers)
    ) or funds(kind, tickers)
    report = portfolio.get_look_through_exposure

    def same_as_without(weights=None, by="sector"):
        without, requests = report(weights, by), asked.copy()
        del asked[:]
        assert report(weights, by, include_benchmark=True).equals(without)
        # Nor is anything more asked: an index is not looked up as a fund.
        assert asked == requests
        del asked[:]

    # Weights that leave the benchmark out, and a Portfolio that does not hold it.
    same_as_without({"AAPL": 1})
    same_as_without({"AAPL": 1}, by="holdings")
    portfolio._portfolio_weights = {"daily": pd.DataFrame([{"AAPL": 0.4, "MSFT": 0.6}])}
    same_as_without()


def test_look_through_tells_a_failed_request_from_no_fund(test_toolkit, monkeypatch):
    portfolio = _offline_construction(test_toolkit)
    monkeypatch.setenv("FINANCETOOLKIT_STRICT_ERRORS", "1")

    def unanswered(kind, tickers):  # noqa: ARG001
        report_request_failure()
        return pd.DataFrame()

    # A rate limit leaves a fund without fund data, which does not make it an index.
    portfolio._fund_function = unanswered
    for by in ("sector", "holdings"):
        with pytest.raises(ValueError, match="could not be retrieved") as error:
            portfolio.get_look_through_exposure(
                {"AAPL": 0.5, "Benchmark": 0.5}, by, include_benchmark=True
            )
        assert not isinstance(error.value, InvalidArgumentError)

    # The request of another asset that failed does not make an index a fund to wait
    # for, and the index is asked on its own, once: a second request could fail too.
    asked = []

    def others_unanswered(kind, tickers):
        asked.append((kind, *tickers))
        if tickers != ["^GSPC"]:
            report_request_failure()
        return pd.DataFrame()

    portfolio._fund_function, portfolio._benchmark_name = others_unanswered, "^GSPC"
    for by in ("sector", "holdings"):
        with pytest.raises(InvalidArgumentError, match="No fund data"):
            portfolio.get_look_through_exposure(
                {"AAPL": 0.5, "Benchmark": 0.5}, by, include_benchmark=True
            )
        assert [request for request in asked if "^GSPC" in request] == [
            (by, "AAPL", "MSFT", "^GSPC"),
            ("information", "^GSPC"),
        ]
        del asked[:]

    # A fund whose weights were not answered is a fund still, as any other asset is.
    def weights_unanswered(kind, tickers):
        if kind != "information":
            report_request_failure()
        return _fund_without_weights(kind, tickers)

    portfolio._fund_function, portfolio._benchmark_name = weights_unanswered, "SPY"
    for by, row in (("sector", "Unclassified"), ("holdings", "SPY")):
        exposure = portfolio.get_look_through_exposure(
            {"AAPL": 0.5, "Benchmark": 0.5}, by, include_benchmark=True
        )
        assert exposure.loc[row, "Exposure"] == 0.5


def test_get_brinson_attribution(recorder, test_toolkit):
    construction = _offline_construction(test_toolkit)
    attribution = construction.get_brinson_attribution()
    recorder.capture(attribution)
    total = attribution.loc["Total"]
    assert total["Total Effect"] == pytest.approx(
        total["Portfolio Return"] - total["Benchmark Return"], abs=1e-3
    )


def test_get_brinson_attribution_linked(recorder, test_toolkit):
    construction = _offline_construction(test_toolkit)
    weights = {"AAPL": 0.6, "MSFT": 0.4}
    single = construction.get_brinson_attribution(weights=weights, rounding=16)
    effects = ["Allocation Effect", "Selection Effect", "Interaction Effect"]

    for period, linking in [("monthly", "carino"), ("quarterly", "menchero")]:
        linked = construction.get_brinson_attribution(
            weights=weights, period=period, linking=linking, rounding=16
        )
        recorder.capture(linked.round(6))
        total = linked.loc["Total"]
        # The linked effects add up to the compounded excess return, and buy and hold
        # over the sub-periods compounds to the returns of the whole range.
        assert total["Total Effect"] == pytest.approx(
            total["Portfolio Return"] - total["Benchmark Return"], abs=1e-12
        )
        assert total[effects].sum() == pytest.approx(total["Total Effect"], abs=1e-12)
        assert total["Total Effect"] == pytest.approx(
            single.loc["Total", "Total Effect"], abs=1e-12
        )
        pd.testing.assert_frame_equal(
            linked.iloc[:, :4], single.iloc[:, :4], check_exact=False, atol=1e-12
        )
        # The weights drift, so the effects differ from those of one period.
        assert not np.allclose(linked[effects], single[effects])


def test_get_brinson_attribution_invalid_period_and_linking(test_toolkit):
    construction = _offline_construction(test_toolkit)
    with pytest.raises(InvalidArgumentError, match="period must be weekly"):
        construction.get_brinson_attribution(period="hourly")
    with pytest.raises(InvalidArgumentError, match="linking must be one of"):
        construction.get_brinson_attribution(period="monthly", linking="frongello")


def test_get_brinson_attribution_looks_through_funds(test_toolkit):
    # MSFT stands in for a fund: its profile names the issuer's sector, while its sector
    # weightings split it over Technology and Healthcare.
    construction = _offline_construction(test_toolkit)
    construction._profile_function = lambda: pd.DataFrame(
        {"AAPL": {"Sector": "Technology"}, "MSFT": {"Sector": "Financial Services"}}
    )
    spy_and_fund = {
        "SPY": {"Technology": 0.4, "Healthcare": 0.6},
        "MSFT": {"Technology": 0.5, "Healthcare": 0.5},
    }
    construction._fund_function = lambda kind, tickers: pd.DataFrame(
        {ticker: spy_and_fund[ticker] for ticker in tickers if ticker in spy_and_fund}
    )
    attribution = construction.get_brinson_attribution(
        weights={"AAPL": 0.5, "MSFT": 0.5}
    )

    assert "Financial Services" not in attribution.index
    assert attribution.loc["Technology", "Portfolio Weight"] == pytest.approx(0.75)
    assert attribution.loc["Healthcare", "Portfolio Weight"] == pytest.approx(0.25)

    # Linked over weeks, the fund's slices drift with its return and the effects still add
    # up to the excess return of the whole range.
    for linking in ("carino", "menchero"):
        linked = construction.get_brinson_attribution(
            weights={"AAPL": 0.5, "MSFT": 0.5},
            period="weekly",
            linking=linking,
            rounding=16,
        )
        pd.testing.assert_frame_equal(
            linked.iloc[:, :4],
            construction.get_brinson_attribution(
                weights={"AAPL": 0.5, "MSFT": 0.5}, rounding=16
            ).iloc[:, :4],
            check_exact=False,
            atol=1e-12,
        )
        total = linked.loc["Total"]
        assert total["Total Effect"] == pytest.approx(
            total["Portfolio Return"] - total["Benchmark Return"], abs=1e-12
        )
        assert linked["Total Effect"].iloc[:-1].sum() == pytest.approx(
            total["Total Effect"], abs=1e-12
        )


def test_get_stress_test_notes_a_scenario_before_any_listing(test_toolkit, caplog):
    construction = _offline_construction(test_toolkit)
    with caplog.at_level("WARNING", logger="financetoolkit"):
        stress = construction.get_stress_test(
            weights={"AAPL": 0.6, "MSFT": 0.4},
            scenarios={"Early": ("2019-01-02", "2019-02-01")},
        )

    assert stress.loc["Early", "Coverage"] == 0
    assert np.isnan(stress.loc["Early", "Portfolio Return"])
    assert "No price data is available for the Early" in caplog.text


def test_brinson_attribution_leaves_out_an_asset_without_a_start_price(
    test_toolkit, caplog
):
    construction = _offline_construction(test_toolkit)
    daily = construction._historical_data["daily"].copy()
    daily.loc[daily.index[:10], ("Adj Close", "MSFT")] = np.nan
    construction._historical_data = {"daily": daily}

    with caplog.at_level("WARNING", logger="financetoolkit"):
        attribution = construction.get_brinson_attribution(
            weights={"AAPL": 0.5, "MSFT": 0.5}
        )

    # MSFT would otherwise count with half the weight and a return over a shorter span.
    assert attribution.loc["Technology", "Portfolio Weight"] == pytest.approx(1)
    assert "No price data is available for MSFT" in caplog.text


def test_weights_with_a_negative_sum_are_refused(test_toolkit):
    construction = _offline_construction(test_toolkit)

    with pytest.raises(ValueError, match="positive net weight"):
        construction._resolve_weights({"AAPL": -0.5, "MSFT": -0.5}, ["AAPL", "MSFT"])


def test_brinson_attribution_keeps_an_asset_closed_on_the_first_day(test_toolkit):
    construction = _offline_construction(test_toolkit)
    daily = construction._historical_data["daily"].copy()
    # A holiday on MSFT's exchange: no price on the first two days of the range.
    daily.loc[daily.index[:2], ("Adj Close", "MSFT")] = np.nan
    construction._historical_data = {"daily": daily}

    attribution = construction.get_brinson_attribution(
        weights={"AAPL": 0.5, "MSFT": 0.5}
    )

    # Both assets keep their weight; MSFT starts at its first price.
    assert attribution.loc["Technology", "Portfolio Weight"] == pytest.approx(1)
    prices = daily["Adj Close"]
    expected = 0.5 * (prices["AAPL"].iloc[-1] / prices["AAPL"].iloc[0] - 1) + 0.5 * (
        prices["MSFT"].iloc[-1] / prices["MSFT"].iloc[2] - 1
    )
    assert attribution.loc["Technology", "Portfolio Return"] == pytest.approx(
        expected, abs=1e-4
    )


@pytest.mark.parametrize(
    "method",
    [
        "get_minimum_variance_weights",
        "get_maximum_sharpe_weights",
        "get_risk_parity_weights",
        "get_hierarchical_risk_parity_weights",
        "get_inverse_volatility_weights",
        "get_black_litterman_weights",
        "get_maximum_diversification_weights",
        "get_minimum_tracking_error_weights",
        "get_growth_optimal_weights",
        "get_hierarchical_equal_risk_contribution_weights",
        "get_nested_clustered_optimization_weights",
        "get_resampled_efficient_weights",
    ],
)
@pytest.mark.parametrize(
    "covariance",
    [
        "sample",
        "ledoit_wolf",
        "ledoit_wolf_constant_correlation",
        "ledoit_wolf_single_factor",
        "oas",
        "shrunk",
        "semicovariance",
        "exponential",
        "denoised",
        "denoised_spectral",
        "denoised_shrink",
        "gerber",
        "jlogo",
        "geodesic",
        "regime_adjusted_ew",
    ],
)
def test_the_optimizers_take_a_covariance_estimator(
    portfolio_module, method, covariance
):
    # Black-Litterman needs market weights, which come from FMP profiles otherwise.
    extra = (
        {"market_weights": {"AAPL": 2.0, "MSFT": 1.5}} if "litterman" in method else {}
    )
    # Fewer resamples keep the resampled weights quick.
    extra |= {"resamples": 50} if "resampled" in method else {}
    weights = getattr(portfolio_module, method)(covariance=covariance, **extra)[
        "Weight"
    ].drop("Portfolio", errors="ignore")

    assert weights.sum() == pytest.approx(1, abs=1e-4)
    assert (weights >= -1e-8).all()


def test_a_covariance_estimator_changes_the_weights_and_their_risk(portfolio_module):
    sample = portfolio_module.get_minimum_variance_weights(rounding=10)
    exponential = portfolio_module.get_minimum_variance_weights(
        covariance="exponential", covariance_span=20, rounding=10
    )
    contributions = portfolio_module.get_risk_contributions(
        covariance="oas", rounding=10
    )

    assert not np.allclose(sample["Weight"], exponential["Weight"])
    assert not np.allclose(
        sample.loc["Portfolio", "Volatility"],
        exponential.loc["Portfolio", "Volatility"],
    )
    assert contributions.loc["Total", "Percentage Contribution"] == pytest.approx(1)


@pytest.mark.parametrize(
    ("method", "extra"),
    [
        ("get_minimum_variance_weights", {}),
        ("get_maximum_sharpe_weights", {}),
        ("get_mean_variance_weights", {}),
        ("get_mean_risk_weights", {"risk_measure": "cvar"}),
        ("get_maximum_diversification_weights", {}),
        ("get_growth_optimal_weights", {}),
        ("get_risk_parity_weights", {}),
        ("get_hierarchical_equal_risk_contribution_weights", {}),
        ("get_mean_risk_weights", {"risk_measure": "cdar"}),
        ("get_maximum_omega_weights", {}),
        (
            "get_mean_risk_weights",
            {"risk_measure": "cvar", "objective": "maximum_ratio"},
        ),
        ("get_resampled_efficient_weights", {"resamples": 50}),
    ],
)
def test_sector_and_country_bounds_come_from_the_profiles(test_toolkit, method, extra):
    construction = _offline_construction(test_toolkit)
    by_sector = getattr(construction, method)(
        include_benchmark=True,
        sector_bounds={"Technology": (0, 0.6)},
        rounding=10,
        **extra,
    )
    # The country is named by its code in the profile; both the code and the name work.
    by_country = getattr(construction, method)(
        include_benchmark=True, country_bounds={"US": [0.2, 0.5]}, rounding=10, **extra
    )
    by_name = getattr(construction, method)(
        include_benchmark=True,
        country_bounds={"United States": [0.2, 0.5]},
        rounding=10,
        **extra,
    )

    assert by_sector.loc[["AAPL", "MSFT"], "Weight"].sum() <= 0.6 + 1e-8
    assert 0.2 - 1e-8 <= by_country.loc[["AAPL", "MSFT"], "Weight"].sum() <= 0.5 + 1e-8
    pd.testing.assert_frame_equal(by_country, by_name)
    assert by_sector.loc["Portfolio", "Weight"] == pytest.approx(1)


def _construction_with_a_fund(
    test_toolkit, fund: dict, funds: tuple[str, ...] | None = None
) -> PortfolioConstruction:
    """
    AAPL as a US stock and MSFT standing in for a fund registered in Ireland. With funds,
    the profiles mark those tickers as an ETF and the others as a stock, as the provider's
    isEtf and isFund do; without, they do not tell a stock from a fund.
    """
    construction = _offline_construction(test_toolkit)
    profiles = {
        "AAPL": {"Sector": "Technology", "Country": "US"},
        "MSFT": {"Sector": "Financial Services", "Country": "IE"},
    }
    if funds is not None:
        for ticker, profile in profiles.items():
            profile.update({"isEtf": ticker in funds, "isFund": False})
    construction._profile_function = lambda: pd.DataFrame(profiles)
    construction._fund_function = lambda kind, tickers: pd.DataFrame(
        {
            ticker: fund[ticker][kind]
            for ticker in tickers
            if kind in fund.get(ticker, {})
        }
    )
    return construction


def test_look_through_asks_the_fund_data_of_funds_only(test_toolkit):
    """A stock the profiles mark as one is not asked for fund weightings, which it never has."""
    construction = _construction_with_a_fund(
        test_toolkit,
        {"MSFT": {"country": {"United States": 0.9, "Japan": 0.1}}},
        funds=("MSFT",),
    )
    fund_function = construction._fund_function
    asked = []

    def recording(kind, tickers):
        asked.append((kind, list(tickers)))
        return fund_function(kind, tickers)

    construction._fund_function = recording

    exposures = construction._get_exposures(["AAPL", "MSFT"], "country")

    assert asked == [("country", ["MSFT"])]
    assert exposures["MSFT"].to_dict() == {"United States": 0.9, "Japan": 0.1}
    assert exposures["AAPL"].to_dict() == {"United States": 1.0}


def test_sector_and_country_bounds_can_look_through_funds(test_toolkit):
    construction = _construction_with_a_fund(
        test_toolkit,
        {
            "MSFT": {
                "country": {"United States": 0.9, "Japan": 0.1},
                "sector": {"Technology": 0.3, "Healthcare": 0.7},
            },
            "SPY": {"sector": {"Technology": 0.4, "Healthcare": 0.6}},
        },
    )
    held = {"MSFT": 0.95, "AAPL": 0.05}
    capped = {
        "minimum_weight": held,
        "maximum_weight": held,
        "country_bounds": {"US": (0, 0.05)},
        "rounding": 10,
    }

    # By its profile the fund is Irish, so only the stock's 5% counts as United States.
    by_profile = construction.get_minimum_variance_weights(**capped)
    assert by_profile.loc["MSFT", "Weight"] == pytest.approx(0.95)
    # Looked through, the portfolio holds 0.95 * 0.9 + 0.05 = 90.5% there, which a cap of
    # 5% cannot hold, at these weights or any other.
    shares = construction._get_constraints(
        ["AAPL", "MSFT"], country_bounds={"US": (0, 0.05)}, look_through=True
    )["groups"]["Country"]["United States"]
    assert shares @ pd.Series(held) == pytest.approx(0.905)
    infeasible = "No weights meet all the constraints together"
    with pytest.raises(InvalidArgumentError, match=infeasible):
        construction.get_minimum_variance_weights(look_through=True, **capped)
    with pytest.raises(InvalidArgumentError, match=infeasible):
        construction.get_minimum_variance_weights(
            look_through=True, country_bounds={"US": (0, 0.05)}
        )

    # A cap the fund can meet binds on what the portfolio holds: 0.9 w_fund + w_stock.
    weights = construction.get_minimum_variance_weights(
        look_through=True, country_bounds={"United States": (0, 0.92)}, rounding=10
    )["Weight"]
    assert 0.9 * weights["MSFT"] + weights["AAPL"] == pytest.approx(0.92)
    assert weights["Portfolio"] == pytest.approx(1)

    # The benchmark is looked through as the fund it is: 0.7 of the fund and 0.6 of the
    # benchmark are Healthcare, none of the stock.
    weights = construction.get_minimum_variance_weights(
        include_benchmark=True,
        look_through=True,
        sector_bounds={"Healthcare": (0, 0.3)},
        rounding=10,
    )["Weight"]
    assert 0.7 * weights["MSFT"] + 0.6 * weights["Benchmark"] <= 0.3 + 1e-8
    # The sector of the fund's manager is no sector of the portfolio.
    with pytest.raises(
        InvalidArgumentError, match="No asset has the Sector 'Financial Services'"
    ):
        construction.get_minimum_variance_weights(
            look_through=True, sector_bounds={"Financial Services": (0, 0.5)}
        )


def test_look_through_bounds_name_the_assets_they_cannot_check(test_toolkit, caplog):
    # The fund has fund information but no country weights (a gold fund has none).
    construction = _construction_with_a_fund(
        test_toolkit, {"MSFT": {"information": {"Fund Name": "A fund"}}}
    )
    with caplog.at_level("WARNING", logger="financetoolkit"):
        weights = construction.get_minimum_variance_weights(
            look_through=True, country_bounds={"US": (0, 0.2)}, rounding=10
        )["Weight"]

    # Only the stock counts towards the United States, and the answer says so: the MCP
    # server shows the warning among its notes.
    assert weights["AAPL"] == pytest.approx(0.2)
    message = next(
        record.message
        for record in caplog.records
        if "bounds cannot be checked" in record.message
    )
    assert message == (
        "No country data is available for MSFT, so the country bounds cannot be checked "
        "for them: their weight counts as Unclassified."
    )
    assert diagnostics_model.missing_data_notes([message]) == [message]
    # Which is its row in the exposure report, and a group the bounds can name.
    assert construction.get_minimum_variance_weights(
        look_through=True, country_bounds={"Unclassified": (0, 0.3)}, rounding=10
    )["Weight"]["MSFT"] == pytest.approx(0.3)


def test_look_through_leaves_the_positions_of_the_arguments(test_toolkit):
    # A call that passes its arguments by position means what it did: the eighth is the
    # net exposure, so 40% stays in cash.
    construction = _offline_construction(test_toolkit)
    weights = construction.get_minimum_variance_weights(
        "daily", "sample", 180, 0, 1, None, None, 0.6
    )["Weight"]
    assert weights[["AAPL", "MSFT"]].sum() == pytest.approx(0.6, abs=1e-3)
    assert weights["Cash"] == pytest.approx(0.4, abs=1e-3)

    # Which holds for every optimizer and for the check of given weights: look_through
    # is passed by name only.
    optimizers = [
        signature
        for name in dir(PortfolioConstruction)
        if "look_through"
        in (
            signature := (
                inspect.signature(getattr(PortfolioConstruction, name))
                if name.startswith("get_")
                else inspect.Signature()
            )
        ).parameters
    ]
    assert len(optimizers) == 16  # noqa: PLR2004
    assert all(
        signature.parameters["look_through"].kind is inspect.Parameter.KEYWORD_ONLY
        for signature in optimizers
    )


def test_look_through_bounds_count_a_fund_as_the_exposure_report_does(test_toolkit):
    held = {"MSFT": 0.95, "AAPL": 0.05}
    fixed = {
        "minimum_weight": held,
        "maximum_weight": held,
        "look_through": True,
        "rounding": 10,
    }

    def united_states(construction, by="country", row="United States"):
        return construction.get_look_through_exposure(weights=held, by=by).loc[
            row, "Exposure"
        ]

    # A country a fund names by its code is the country of the stocks and of the bounds.
    construction = _construction_with_a_fund(
        test_toolkit, {"MSFT": {"country": {"US": 0.9, "Ireland": 0.1}}}
    )
    assert united_states(construction) == pytest.approx(0.905)
    with pytest.raises(InvalidArgumentError, match="No weights meet all"):
        construction.get_minimum_variance_weights(
            country_bounds={"United States": (0, 0.05)}, **fixed
        )
    assert not construction.get_minimum_variance_weights(
        country_bounds={"United States": (0, 0.91)}, **fixed
    ).empty

    # Weights of a fund that sum to more than one are scaled down: 0.95 * 0.5 + 0.05.
    construction = _construction_with_a_fund(
        test_toolkit, {"MSFT": {"country": {"United States": 0.6, "Ireland": 0.6}}}
    )
    assert united_states(construction) == pytest.approx(0.525)
    assert not construction.get_minimum_variance_weights(
        country_bounds={"United States": (0, 0.55)}, **fixed
    ).empty
    with pytest.raises(InvalidArgumentError, match="No weights meet all"):
        construction.get_minimum_variance_weights(
            country_bounds={"United States": (0, 0.5)}, **fixed
        )

    # The part of a fund its weights leave out is "Other", 0.95 * 0.2, which has bounds too.
    construction = _construction_with_a_fund(
        test_toolkit, {"MSFT": {"country": {"United States": 0.8}}}
    )
    assert united_states(construction, row="Other") == pytest.approx(0.19)
    assert not construction.get_minimum_variance_weights(
        country_bounds={"Other": (0, 0.2)}, **fixed
    ).empty
    with pytest.raises(InvalidArgumentError, match="No weights meet all"):
        construction.get_minimum_variance_weights(
            country_bounds={"Other": (0, 0.18)}, **fixed
        )


def test_the_exposure_report_names_a_country_and_other_once(test_toolkit):
    # A fund and a benchmark that give the same country by its code hold the same: there
    # is no difference between the "United States" of the one and the "US" of the other.
    construction = _construction_with_a_fund(
        test_toolkit,
        {"MSFT": {"country": {"US": 1.0}}, "SPY": {"country": {"US": 1.0}}},
    )
    report = construction.get_look_through_exposure(weights={"MSFT": 1.0}, by="country")
    assert report.index.tolist() == ["United States"]
    assert report.loc["United States"].tolist() == [1.0, 1.0, 0.0]

    # Two funds that each name an "Other" and leave a part out: 0.5 * (0.1 + 0.3) and
    # 0.5 * (0.2 + 0.1) are one "Other" of 35%, in the report and for the bounds.
    construction = _construction_with_a_fund(
        test_toolkit,
        {
            "AAPL": {"country": {"US": 0.6, "Other": 0.1}},
            "MSFT": {"country": {"US": 0.7, "Other": 0.2}},
        },
    )
    held = {"AAPL": 0.5, "MSFT": 0.5}
    report = construction.get_look_through_exposure(weights=held, by="country")
    assert report["Exposure"].to_dict() == pytest.approx(
        {"United States": 0.65, "Other": 0.35}
    )
    fixed = {"minimum_weight": held, "maximum_weight": held, "look_through": True}
    assert not construction.get_minimum_variance_weights(
        country_bounds={"Other": (0, 0.351)}, **fixed
    ).empty
    with pytest.raises(InvalidArgumentError, match="No weights meet all"):
        construction.get_minimum_variance_weights(
            country_bounds={"Other": (0, 0.349)}, **fixed
        )

    # A fund against itself as the benchmark has no active exposure: the weights of the
    # benchmark are spread as those of the fund, the part they leave out as "Other" and
    # weights above one scaled down.
    for weightings, expected in (
        ({"US": 0.6, "Other": 0.1}, {"United States": 0.6, "Other": 0.4}),
        ({"US": 0.6, "Ireland": 0.6}, {"United States": 0.5, "Ireland": 0.5}),
    ):
        construction = _construction_with_a_fund(
            test_toolkit,
            {"MSFT": {"country": weightings}, "SPY": {"country": weightings}},
        )
        report = construction.get_look_through_exposure(
            weights={"MSFT": 1.0}, by="country"
        )
        assert report["Benchmark Exposure"].to_dict() == pytest.approx(expected)
        assert (report["Active Exposure"] == 0).all()


def test_look_through_bounds_name_the_funds_counted_by_their_profile(
    test_toolkit, caplog
):
    def profile_notes():
        return [
            record.getMessage()
            for record in caplog.records
            if "company profile" in record.getMessage()
        ]

    # No fund data at all for the fund registered in Ireland, which its profile marks as an
    # ETF: the bounds count it as Irish and a cap on the United States holds, which the
    # answer says: the MCP server shows the warning among its notes. The stock counts by
    # its profile, which is right, so it is not named.
    construction = _construction_with_a_fund(test_toolkit, {}, funds=("MSFT",))
    held = {"MSFT": 0.95, "AAPL": 0.05}
    with caplog.at_level("WARNING", logger="financetoolkit"):
        weights = construction.get_minimum_variance_weights(
            minimum_weight=held,
            maximum_weight=held,
            country_bounds={"US": (0, 0.05)},
            look_through=True,
        )

    assert not weights.empty
    assert profile_notes() == [
        "No fund data is available for MSFT: the country bounds read the company profile "
        "instead, as for a stock. Of a fund, the profile holds where it is registered and "
        "the sector of its manager, not what it holds."
    ]
    assert diagnostics_model.missing_data_notes(profile_notes()) == profile_notes()

    # One note per kind of bound, where its data is read.
    caplog.clear()
    with caplog.at_level("WARNING", logger="financetoolkit"):
        construction.get_minimum_variance_weights(
            sector_bounds={"Technology": (0, 1)},
            country_bounds={"US": (0, 1)},
            look_through=True,
        )
    assert [note.split(" read ")[0] for note in profile_notes()] == [
        "No fund data is available for MSFT: the sector bounds",
        "No fund data is available for MSFT: the country bounds",
    ]

    # Profiles without the marks do not tell a stock from a fund, so both are named.
    caplog.clear()
    unmarked = _construction_with_a_fund(test_toolkit, {})
    with caplog.at_level("WARNING", logger="financetoolkit"):
        unmarked.get_minimum_variance_weights(
            country_bounds={"US": (0, 1)}, look_through=True
        )
    assert [note.split(":")[0] for note in profile_notes()] == [
        "No fund data is available for AAPL, MSFT"
    ]

    # Nothing is said of stocks only, of a fund with weights or without look_through.
    caplog.clear()
    with caplog.at_level("WARNING", logger="financetoolkit"):
        _construction_with_a_fund(
            test_toolkit, {}, funds=()
        ).get_minimum_variance_weights(country_bounds={"US": (0, 1)}, look_through=True)
        _construction_with_a_fund(
            test_toolkit,
            {"MSFT": {"country": {"United States": 1.0}}},
            funds=("MSFT",),
        ).get_minimum_variance_weights(country_bounds={"US": (0, 1)}, look_through=True)
        construction.get_minimum_variance_weights(country_bounds={"US": (0, 1)})
    assert profile_notes() == []

    # A refusal raises its own reason, and the note is still logged where the data is
    # read: 60% in the United States cannot meet a cap of 50%.
    caplog.clear()
    held = {"MSFT": 0.4, "AAPL": 0.6}
    with (
        caplog.at_level("WARNING", logger="financetoolkit"),
        pytest.raises(InvalidArgumentError) as refusal,
    ):
        construction.get_minimum_variance_weights(
            minimum_weight=held,
            maximum_weight=held,
            country_bounds={"US": (0, 0.5)},
            look_through=True,
        )
    assert len(profile_notes()) == 1
    assert "No weights meet all the constraints together" in str(refusal.value)
    assert "company profile" not in str(refusal.value)


def test_the_weight_limit_check_can_look_through_funds(test_toolkit):
    construction = _construction_with_a_fund(
        test_toolkit, {"MSFT": {"country": {"United States": 0.9, "Japan": 0.1}}}
    )
    held = {"MSFT": 0.95, "AAPL": 0.05}

    # By its profile the fund is Irish: only the stock's 5% counts, within a cap of 5%.
    by_profile = construction.get_weight_limit_check(
        held, country_bounds={"US": (0, 0.05)}, rounding=10
    )
    assert by_profile.loc["Country United States", "Value"] == pytest.approx(0.05)
    assert by_profile.loc["Country United States", "Result"] == "Within"
    # Looked through, the weights hold 0.95 * 0.9 + 0.05 = 90.5% there.
    looked_through = construction.get_weight_limit_check(
        held, country_bounds={"US": (0, 0.05)}, rounding=10, look_through=True
    )
    assert looked_through.loc["Country United States", "Value"] == pytest.approx(0.905)
    assert (
        looked_through.loc["Country United States", "Result"]
        == "85.5 percentage points over"
    )


def test_look_through_keeps_a_holding_that_is_also_the_benchmark(test_toolkit):
    # A fund that is both a holding and the benchmark is two positions of the same fund.
    construction = _construction_with_a_fund(
        test_toolkit, {"MSFT": {"country": {"United States": 1.0}}}
    )
    construction._benchmark_name = "MSFT"
    held = {"MSFT": 0.95, "AAPL": 0.0, "Benchmark": 0.05}
    fixed = {
        "minimum_weight": held,
        "maximum_weight": held,
        "include_benchmark": True,
        "look_through": True,
    }

    with pytest.raises(
        InvalidArgumentError, match="No weights meet all the constraints together"
    ):
        construction.get_minimum_variance_weights(
            country_bounds={"US": (0, 0.05)}, **fixed
        )
    assert not construction.get_minimum_variance_weights(
        country_bounds={"US": (0, 1)}, **fixed
    ).empty


def test_per_asset_bounds_and_long_short_exposures(test_toolkit):
    construction = _offline_construction(test_toolkit)
    capped = construction.get_maximum_sharpe_weights(
        include_benchmark=True, maximum_weight={"AAPL": 0.2}, rounding=10
    )
    long_short = construction.get_minimum_variance_weights(
        include_benchmark=True, minimum_weight=-0.5, gross_exposure=1.2, rounding=10
    )
    frontier = construction.get_efficient_frontier(
        points=3,
        include_benchmark=True,
        minimum_weight=-0.5,
        net_exposure=0.5,
        gross_exposure=1.5,
        rounding=10,
    )
    hierarchical = construction.get_hierarchical_risk_parity_weights(
        include_benchmark=True, maximum_weight={"AAPL": 0.2}, rounding=10
    )

    assert capped.loc["AAPL", "Weight"] == pytest.approx(0.2)
    weights = long_short["Weight"].drop("Portfolio")
    assert weights.sum() == pytest.approx(1)
    assert weights.abs().sum() <= 1.2 + 1e-8
    assets = frontier[["AAPL", "MSFT", "Benchmark"]]
    assert np.allclose(assets.sum(axis=1), 0.5)
    assert (assets.abs().sum(axis=1) <= 1.5 + 1e-8).all()
    assert hierarchical.loc["AAPL", "Weight"] <= 0.2 + 1e-10


def test_unsupported_or_impossible_constraints_are_refused(test_toolkit):
    construction = _offline_construction(test_toolkit)

    # Constraints that cannot hold are a mistake in the call, so they raise.
    with pytest.raises(InvalidArgumentError, match="No asset has the Sector 'Energy'"):
        construction.get_minimum_variance_weights(sector_bounds={"Energy": (0, 0.5)})
    with pytest.raises(InvalidArgumentError, match="cannot sum to one"):
        construction.get_minimum_variance_weights(
            maximum_weight={"AAPL": 0.3, "MSFT": 0.3}
        )
    with pytest.raises(InvalidArgumentError, match="long positions only"):
        construction.get_risk_parity_weights(minimum_weight=-0.1)
    with pytest.raises(TypeError, match="gross_exposure"):
        construction.get_hierarchical_risk_parity_weights(gross_exposure=1.5)
    with pytest.raises(TypeError, match="sector_bounds"):
        construction.get_hierarchical_risk_parity_weights(
            sector_bounds={"Technology": (0, 0.5)}
        )
    with pytest.raises(InvalidArgumentError, match="long positions only"):
        construction.get_hierarchical_equal_risk_contribution_weights(
            minimum_weight=-0.1
        )
    with pytest.raises(TypeError, match="maximum_weight"):
        construction.get_nested_clustered_optimization_weights(maximum_weight=0.5)


def test_fractional_kelly_with_a_net_exposure_holds_the_rest_in_cash(test_toolkit):
    construction = _offline_construction(test_toolkit)
    table = construction.get_growth_optimal_weights(
        fraction=0.5, net_exposure=0.8, rounding=10
    )

    assert table.loc[["AAPL", "MSFT"], "Weight"].sum() == pytest.approx(0.4)
    assert table.loc["Cash", "Weight"] == pytest.approx(0.6)


def test_l2_regularization(recorder, portfolio_module):
    recorder.capture(
        portfolio_module.get_minimum_variance_weights(l2_regularization=0.05)
    )
    recorder.capture(
        portfolio_module.get_maximum_sharpe_weights(
            maximum_weight=0.8, l2_regularization=0.05
        )
    )
    recorder.capture(portfolio_module.get_mean_variance_weights(l2_regularization=0.05))
    recorder.capture(
        portfolio_module.get_efficient_frontier(points=4, l2_regularization=0.05)
    )

    # A higher γ brings the weights closer to equal weights.
    distances = [
        (
            portfolio_module.get_minimum_variance_weights(
                l2_regularization=gamma, rounding=10
            )["Weight"].drop("Portfolio")
            - 0.5
        )
        .abs()
        .sum()
        for gamma in (0.0, 0.05, 1.0)
    ]
    assert distances == sorted(distances, reverse=True)
    with pytest.raises(InvalidArgumentError, match="cannot be negative"):
        portfolio_module.get_minimum_variance_weights(l2_regularization=-1)


def test_get_optimization_backtest(recorder, portfolio_module):
    summary = portfolio_module.get_optimization_backtest(transaction_cost=0.001)
    recorder.capture(summary)
    assert {"Equal Weight", "Benchmark"} <= set(summary.index)
    assert summary.loc["Equal Weight", "Average Turnover"] > 0
    assert np.isnan(summary.loc["Benchmark", "Average Turnover"])

    returns = portfolio_module.get_optimization_backtest(
        methods="minimum_variance,minimum_cvar",
        rebalancing="quarterly",
        output="returns",
    )
    recorder.capture(returns.iloc[-20:])
    assert list(returns.columns) == [
        "Minimum Variance",
        "Minimum CVaR",
        "Equal Weight",
        "Benchmark",
    ]
    weights = portfolio_module.get_optimization_backtest(
        methods=["mean_variance"], expected_returns="bayes_stein", output="weights"
    )
    recorder.capture(weights)
    assert np.allclose(weights.T.groupby(level=0).sum().T, 1, atol=1e-3)


def test_the_backtest_runs_the_mean_risk_and_random_portfolios(
    recorder, portfolio_module
):
    methods = "minimum_mad,minimum_semideviation,random"
    summary = portfolio_module.get_optimization_backtest(
        methods=methods, rebalancing="quarterly", transaction_cost=0.001
    )
    recorder.capture(summary)
    assert list(summary.index) == [
        "Minimum MAD",
        "Minimum Semideviation",
        "Random",
        "Equal Weight",
        "Benchmark",
    ]
    weights = portfolio_module.get_optimization_backtest(
        methods=methods, rebalancing="quarterly", maximum_weight=0.7, output="weights"
    )
    recorder.capture(weights)
    assert np.allclose(weights.T.groupby(level=0).sum().T, 1, atol=1e-6)
    assert (weights[["Minimum MAD", "Minimum Semideviation"]] <= 0.7 + 1e-6).all().all()

    # One generator seeded at 0 per backtest: the random portfolios are the successive
    # draws of that generator (to the Toolkit's rounding), the same on every run.
    generator = np.random.default_rng(0)
    draws = [
        optimization_model.get_random_weights(weights["Random"].columns, generator)
        for _ in weights.index
    ]
    np.testing.assert_allclose(weights["Random"], draws, atol=1e-4)


def test_get_optimization_backtest_refuses_unknown_methods(portfolio_module):
    with pytest.raises(InvalidArgumentError, match="Unknown methods: best"):
        portfolio_module.get_optimization_backtest(methods="best")
    with pytest.raises(InvalidArgumentError, match="too short"):
        portfolio_module.get_optimization_backtest(lookback=2)


def test_get_risk_contributions_to_the_expected_shortfall(recorder, portfolio_module):
    contributions = portfolio_module.get_risk_contributions(
        weights={"AAPL": 0.7, "MSFT": 0.3}, risk_measure="cvar", rounding=8
    )
    recorder.capture(contributions)
    returns = portfolio_module._get_returns("daily", False)
    portfolio = returns["AAPL"] * 0.7 + returns["MSFT"] * 0.3
    # The tail of 5% of the periods holds a fraction of its boundary period, as in the
    # Rockafellar-Uryasev CVaR the optimizers minimize.
    tail = 0.05 * len(portfolio)
    assert tail != int(tail)
    losses = (-portfolio).sort_values(ascending=False).to_numpy()
    shortfall = (
        losses[: int(tail)].sum() + (tail - int(tail)) * losses[int(tail)]
    ) / tail
    assert contributions.loc["Total", "Risk Contribution"] == pytest.approx(
        shortfall, abs=1e-8
    )


def test_get_diversification_metrics(recorder, portfolio_module):
    metrics = portfolio_module.get_diversification_metrics()
    recorder.capture(metrics)
    assert metrics["Effective Number of Assets"] == pytest.approx(2)
    assert 1 <= metrics["Effective Number of Bets"] <= 2  # noqa: PLR2004


def test_expected_return_estimators_change_the_expected_returns(portfolio_module):
    tables = {
        method: portfolio_module.get_mean_variance_weights(
            expected_returns=method, include_benchmark=True, rounding=8
        )
        for method in ("mean", "exponential", "capm", "bayes_stein")
    }
    returns = portfolio_module._get_returns("daily", True)
    assert np.allclose(
        tables["mean"]["Expected Return"].drop("Portfolio"), returns.mean() * 252
    )
    # The benchmark's beta to itself is one, so CAPM gives it its own average return.
    assert tables["capm"].loc["Benchmark", "Expected Return"] == pytest.approx(
        tables["mean"].loc["Benchmark", "Expected Return"]
    )
    for method in ("exponential", "capm", "bayes_stein"):
        assert not np.allclose(
            tables[method]["Expected Return"], tables["mean"]["Expected Return"]
        )


def test_current_weights_add_the_turnover_and_limit_it(portfolio_module):
    current = {"AAPL": 0.2, "MSFT": 0.8}
    free = portfolio_module.get_minimum_variance_weights(current_weights=current)
    capped = portfolio_module.get_minimum_variance_weights(
        current_weights=current, maximum_turnover=0.1, rounding=8
    )

    assert free.loc["Portfolio", "Turnover"] > 0.1  # noqa: PLR2004
    assert capped.loc["Portfolio", "Turnover"] == pytest.approx(0.1)
    assert capped.loc["AAPL", "Turnover"] == pytest.approx(
        abs(capped.loc["AAPL", "Weight"] - 0.2)
    )
    assert "Turnover" not in portfolio_module.get_minimum_variance_weights().columns
    # A turnover limit or cost without current weights or a Portfolio to take them from.
    with pytest.raises(InvalidArgumentError, match="needs the current weights"):
        portfolio_module.get_minimum_variance_weights(maximum_turnover=0.1)
    with pytest.raises(InvalidArgumentError, match="needs the current weights"):
        portfolio_module.get_maximum_sharpe_weights(transaction_cost=0.01)


def test_a_transaction_cost_trades_less(portfolio_module):
    current = {"AAPL": 0.2, "MSFT": 0.8}
    free = portfolio_module.get_mean_variance_weights(
        current_weights=current, include_benchmark=True
    )
    costly = portfolio_module.get_mean_variance_weights(
        current_weights=current, transaction_cost=0.02, include_benchmark=True
    )
    assert costly.loc["Portfolio", "Turnover"] < free.loc["Portfolio", "Turnover"]


def test_the_backtest_leaves_out_days_on_which_none_of_the_assets_traded(
    portfolio_module, monkeypatch
):
    daily = portfolio_module._historical_data["daily"].copy()
    # Only the benchmark's market is open on this day.
    closed = daily.index[-30]
    daily.loc[closed, [("Return", "AAPL"), ("Return", "MSFT")]] = np.nan
    monkeypatch.setitem(portfolio_module._historical_data, "daily", daily)

    returns = portfolio_module.get_optimization_backtest(
        methods="minimum_variance", output="returns"
    )

    assert closed not in returns.index
    assert returns.index[-1] == daily.index[-1]


def test_get_resampled_efficient_weights(recorder, portfolio_module):
    table = portfolio_module.get_resampled_efficient_weights(
        resamples=100, include_benchmark=True
    )
    recorder.capture(table)
    recorder.capture(
        portfolio_module.get_resampled_efficient_weights(
            objective="minimum_variance",
            resamples=100,
            resampling="bootstrap",
            include_benchmark=True,
        )
    )
    assert table.loc["Portfolio", "Weight"] == pytest.approx(1)
    assert (table["Weight Standard Deviation"].drop("Portfolio") > 0).all()

    # The same seed gives the same weights, another seed or none other ones.
    same = portfolio_module.get_resampled_efficient_weights(
        resamples=100, include_benchmark=True
    )
    pd.testing.assert_frame_equal(table, same)
    other = portfolio_module.get_resampled_efficient_weights(
        resamples=100, seed=None, include_benchmark=True
    )
    assert not np.allclose(table["Weight"], other["Weight"])

    # The average of weights within the bounds is within them.
    capped = portfolio_module.get_resampled_efficient_weights(
        resamples=50, maximum_weight=0.4, include_benchmark=True, rounding=10
    )
    assert (capped["Weight"].drop("Portfolio") <= 0.4 + 1e-8).all()
    with pytest.raises(InvalidArgumentError, match="objective must be one of"):
        portfolio_module.get_resampled_efficient_weights(objective="best")
    with pytest.raises(InvalidArgumentError, match="resampling must be one of"):
        portfolio_module.get_resampled_efficient_weights(resampling="jackknife")


def test_the_backtest_runs_the_clustering_drawdown_and_ratio_optimizers(
    recorder, portfolio_module
):
    methods = [
        "hierarchical_equal_risk_contribution",
        "nested_clustered_optimization",
        "minimum_drawdown",
        "maximum_omega",
        "maximum_cvar_ratio",
    ]
    summary = portfolio_module.get_optimization_backtest(
        methods=methods, rebalancing="quarterly", transaction_cost=0.001
    )
    recorder.capture(summary)
    assert list(summary.index) == [
        "Hierarchical Equal Risk Contribution",
        "Nested Clustered Optimization",
        "Minimum Drawdown",
        "Maximum Omega",
        "Maximum CVaR Ratio",
        "Equal Weight",
        "Benchmark",
    ]
    weights = portfolio_module.get_optimization_backtest(
        methods=methods, rebalancing="quarterly", maximum_weight=0.7, output="weights"
    )
    assert np.allclose(weights.T.groupby(level=0).sum().T, 1, atol=1e-6)
    # The ratio optimizers find no weights on a date on which no asset had a return
    # above zero, and keep their drifted weights there.
    bounded = ["Hierarchical Equal Risk Contribution", "Minimum Drawdown"]
    assert (weights[bounded] <= 0.7 + 1e-6).all().all()


@pytest.mark.parametrize(
    ("method", "extra"),
    [
        ("get_mean_risk_weights", {"risk_measure": "cdar"}),
        ("get_maximum_omega_weights", {}),
        (
            "get_mean_risk_weights",
            {"risk_measure": "cvar", "objective": "maximum_ratio"},
        ),
    ],
)
def test_the_drawdown_and_ratio_optimizers_limit_the_turnover(
    portfolio_module, method, extra
):
    current = {"AAPL": 0.2, "MSFT": 0.6, "Benchmark": 0.2}
    free = getattr(portfolio_module, method)(
        current_weights=current, include_benchmark=True, rounding=10, **extra
    )
    capped = getattr(portfolio_module, method)(
        current_weights=current,
        maximum_turnover=0.1,
        include_benchmark=True,
        rounding=10,
        **extra,
    )
    assert free.loc["Portfolio", "Turnover"] > 0.1  # noqa: PLR2004
    assert capped.loc["Portfolio", "Turnover"] == pytest.approx(0.1, abs=1e-7)
    assert capped.loc["Portfolio", "Weight"] == pytest.approx(1)


@pytest.mark.parametrize(
    ("method", "column", "extra"),
    [
        ("get_maximum_omega_weights", "Omega Ratio", {}),
        (
            "get_mean_risk_weights",
            "CVaR Ratio",
            {"risk_measure": "cvar", "objective": "maximum_ratio"},
        ),
        (
            "get_nested_clustered_optimization_weights",
            None,
            {"objective": "maximum_sharpe"},
        ),
    ],
)
def test_the_ratio_optimizers_take_an_expected_return_estimator(
    portfolio_module, method, column, extra
):
    mean = getattr(portfolio_module, method)(include_benchmark=True, **extra)
    shrunk = getattr(portfolio_module, method)(
        expected_returns="bayes_stein", include_benchmark=True, **extra
    )
    assert not np.allclose(mean["Weight"], shrunk["Weight"])
    assert not np.allclose(mean["Expected Return"], shrunk["Expected Return"])
    if column is not None:
        # The ratio reported is the one maximized, on the expected returns used, so no
        # asset alone beats the portfolio.
        assert (
            shrunk[column].drop("Portfolio").max()
            <= shrunk.loc["Portfolio", column] + 1e-8
        )


def test_get_risk_contributions_of_historical_measures(recorder, portfolio_module):
    for risk_measure in ("semideviation", "mad", "cdar"):
        contributions = portfolio_module.get_risk_contributions(
            weights={"AAPL": 0.7, "MSFT": 0.3}, risk_measure=risk_measure, rounding=10
        )
        recorder.capture(contributions)
        assert contributions.loc["Total", "Percentage Contribution"] == pytest.approx(1)
        assert contributions.loc["Total", "Risk Contribution"] == pytest.approx(
            contributions["Risk Contribution"].drop("Total").sum()
        )


def test_get_portfolio_risk_metrics(recorder, portfolio_module):
    recorder.capture(portfolio_module.get_portfolio_risk_metrics())
    metrics = portfolio_module.get_portfolio_risk_metrics(
        weights={"AAPL": 0.7, "MSFT": 0.3}, period="weekly", alpha=0.1
    )
    recorder.capture(metrics)
    assert list(metrics.columns) == ["Portfolio", "Benchmark"]


def test_get_discrete_allocation(recorder, portfolio_module):
    recorder.capture(portfolio_module.get_discrete_allocation())
    allocation = portfolio_module.get_discrete_allocation(
        weights={"AAPL": 0.7, "MSFT": 0.3}, portfolio_value=2000, method="greedy"
    )
    recorder.capture(allocation)
    assert allocation.loc["Total", "Amount"] == pytest.approx(2000)
    # The latest traded closing price, not the dividend-adjusted one.
    closes = portfolio_module._historical_data["daily"]["Close"]
    assert allocation.loc["AAPL", "Price"] == pytest.approx(closes["AAPL"].iloc[-1])


def test_get_discrete_allocation_invalid_method(portfolio_module):
    with pytest.raises(InvalidArgumentError, match="method must be one of"):
        portfolio_module.get_discrete_allocation(method="round")


def test_the_ledoit_wolf_targets_shrink_the_sample_covariance(portfolio_module):
    # With two assets the constant correlation target is the sample covariance itself.
    returns = portfolio_module._get_returns("daily", include_benchmark=True)
    benchmark = portfolio_module._get_benchmark_returns("daily")
    sample = returns.cov(ddof=0).to_numpy() * 252

    for covariance in ("ledoit_wolf_constant_correlation", "ledoit_wolf_single_factor"):
        _, _, matrix, _ = portfolio_module._get_inputs(
            "daily", True, covariance=covariance
        )
        # The targets keep every variance, so only the covariances move.
        assert np.allclose(np.diag(matrix), np.diag(sample))
        assert not np.allclose(matrix, sample)

    _, factor = optimization_model.get_ledoit_wolf_single_factor_covariance(
        returns, benchmark
    )
    assert 0 < factor <= 1


def test_get_mean_variance_weights_with_a_target_volatility(portfolio_module):
    table = portfolio_module.get_mean_variance_weights(
        target_volatility=0.35, rounding=10
    )
    assert table.loc["Portfolio", "Volatility"] == pytest.approx(0.35, abs=1e-6)
    assert table.loc["Portfolio", "Weight"] == pytest.approx(1)

    # A target below the lowest volatility, or with a target return, is refused.
    with pytest.raises(InvalidArgumentError, match="below the lowest volatility"):
        portfolio_module.get_mean_variance_weights(target_volatility=0.01)
    with pytest.raises(InvalidArgumentError, match="not both"):
        portfolio_module.get_mean_variance_weights(
            target_return=0.25, target_volatility=0.35
        )


@pytest.mark.parametrize(
    "method",
    [
        "get_hierarchical_risk_parity_weights",
        "get_hierarchical_equal_risk_contribution_weights",
        "get_nested_clustered_optimization_weights",
    ],
)
def test_the_clustering_optimizers_take_a_codependence(portfolio_module, method):
    default = getattr(portfolio_module, method)(include_benchmark=True)
    pearson = getattr(portfolio_module, method)(
        codependence="pearson", include_benchmark=True
    )
    pd.testing.assert_frame_equal(default, pearson)

    for codependence in ("spearman", "kendall"):
        weights = getattr(portfolio_module, method)(
            codependence=codependence, include_benchmark=True
        )["Weight"]
        assert weights.drop("Portfolio").sum() == pytest.approx(1, abs=1e-4)

    with pytest.raises(InvalidArgumentError, match="codependence must be one of"):
        getattr(portfolio_module, method)(codependence="euclidean")


def test_black_litterman_with_the_market_risk_aversion(portfolio_module):
    market = {"AAPL": 2.0, "MSFT": 1.5}
    table = portfolio_module.get_black_litterman_weights(
        market_weights=market, risk_aversion="market", rounding=10
    )
    returns, _, covariance, risk_free_rate = portfolio_module._get_inputs(
        "daily", False
    )
    benchmark = portfolio_module._get_benchmark_returns("daily").reindex(returns.index)
    delta = (benchmark.mean() * 252 - risk_free_rate) / (benchmark.var() * 252)
    weights = pd.Series(market) / sum(market.values())

    assert np.allclose(
        table["Implied Return"],
        delta * covariance @ weights + risk_free_rate,
    )
    # Without views the weights are the market weights, and the posterior volatility is
    # that of (1 + tau) times the covariance.
    assert np.allclose(table["Weight"], weights, atol=1e-5)
    assert np.allclose(
        table["Posterior Volatility"], np.sqrt(1.05 * np.diag(covariance))
    )
    with pytest.raises(InvalidArgumentError, match="a number or 'market'"):
        portfolio_module.get_black_litterman_weights(
            market_weights=market, risk_aversion="equilibrium"
        )


def test_an_asset_without_weight_does_not_shorten_the_sample(test_toolkit):
    # A third asset listed halfway through the range, as a ticker with a short history.
    construction = _offline_construction(test_toolkit)
    data = construction._historical_data["daily"]
    returns = data["Return"]
    late = returns["MSFT"].copy()
    late.iloc[: len(late) // 2] = np.nan
    construction._historical_data = {
        "daily": pd.concat(
            [data, pd.concat({"Return": late.to_frame("LATE")}, axis=1)], axis=1
        )
    }
    construction._tickers = [*construction._tickers, "LATE"]
    weights = {"AAPL": 0.5, "MSFT": 0.5}

    metrics = construction.get_portfolio_risk_metrics(weights=weights, rounding=12)
    portfolio = returns[["AAPL", "MSFT"]].dropna() @ pd.Series(weights)
    assert metrics.loc["Annualized Volatility", "Portfolio"] == pytest.approx(
        portfolio.std() * np.sqrt(252)
    )

    contributions = construction.get_risk_contributions(weights=weights, rounding=12)
    assert contributions.index.tolist() == ["AAPL", "MSFT", "Total"]
    assert contributions.loc["Total", "Risk Contribution"] == pytest.approx(
        portfolio.std() * np.sqrt(252)
    )

    # An optimizer chooses among every loaded asset, so all of them decide the periods.
    assert len(construction._get_returns("daily", False)) == late.notna().sum()


def test_get_brinson_attribution_keeps_a_sector_whose_fund_starts_later(
    test_toolkit, caplog
):
    construction = _offline_construction(test_toolkit)
    prices = construction._price_function

    def late_healthcare_fund(tickers, start, end):
        funds = prices(tickers, start, end)
        funds.loc[: pd.Period("2021-01-04", freq="D"), "XLV"] = np.nan
        return funds

    complete = construction.get_brinson_attribution(rounding=16)
    construction._price_function = late_healthcare_fund
    with caplog.at_level("WARNING", logger="financetoolkit"):
        attribution = construction.get_brinson_attribution(rounding=16)

    assert "Healthcare (XLV, first price on 2021-01-05)" in caplog.text
    # Healthcare keeps its weight of 0.6 and has no return over the range, rather than the
    # return of its fund from 2021-01-05.
    assert attribution.loc["Healthcare", "Benchmark Weight"] == pytest.approx(0.6)
    assert np.isnan(attribution.loc["Healthcare", "Benchmark Return"])
    assert attribution.loc["Technology", "Benchmark Return"] == pytest.approx(
        complete.loc["Technology", "Benchmark Return"]
    )
    assert attribution.loc["Total", ["Benchmark Return", "Total Effect"]].isna().all()
    assert attribution.loc["Total", "Portfolio Return"] == pytest.approx(
        complete.loc["Total", "Portfolio Return"]
    )

    # Linked over years, 2021 and 2022 have a Healthcare return but 2020 does not, so the
    # compounded benchmark return and the linked effects stay unknown.
    linked = construction.get_brinson_attribution(period="yearly", rounding=16)
    assert linked.loc["Healthcare", "Benchmark Weight"] == pytest.approx(0.6)
    assert np.isnan(linked.loc["Healthcare", "Benchmark Return"])
    assert linked.loc["Total", "Allocation Effect":].isna().all()

    # From the fund's first price onwards the attribution is complete.
    construction._start_date = "2021-01-05"
    later = construction.get_brinson_attribution(period="yearly", rounding=16)
    assert later.notna().loc["Total"].all()
    assert later.loc["Total", "Total Effect"] == pytest.approx(
        later.loc["Total", "Portfolio Return"] - later.loc["Total", "Benchmark Return"],
        abs=1e-12,
    )


def test_get_expected_returns_estimate(recorder, portfolio_module):
    table = portfolio_module.get_expected_returns_estimate(include_benchmark=True)
    recorder.capture(table)
    recorder.capture(
        portfolio_module.get_expected_returns_estimate(
            method=["exponential", "exponential_geometric"], span=60, adjust=False
        )
    )
    weights = portfolio_module.get_mean_variance_weights(
        expected_returns="james_stein", include_benchmark=True
    )
    assert np.allclose(
        weights["Expected Return"].drop("Portfolio"), table["James-Stein"], atol=1e-4
    )


def test_get_covariance_estimate(recorder, portfolio_module):
    recorder.capture(portfolio_module.get_covariance_estimate(include_benchmark=True))
    for method in ("shrunk", "gerber", "denoised_shrink", "detoned"):
        recorder.capture(
            portfolio_module.get_covariance_estimate(
                method=method, include_benchmark=True, rounding=6
            )
        )
    correlation = portfolio_module.get_covariance_estimate(
        method="gerber", gerber_statistic=2, correlation=True, include_benchmark=True
    )
    assert np.allclose(np.diag(correlation), 1)


def test_get_codependence_matrix(recorder, portfolio_module):
    recorder.capture(portfolio_module.get_codependence_matrix(include_benchmark=True))
    for method in ("distance", "mutual_information", "lower_tail"):
        recorder.capture(
            portfolio_module.get_codependence_matrix(
                method=method, include_benchmark=True
            )
        )
    distance = portfolio_module.get_codependence_matrix(
        method="mutual_information", distance=True, include_benchmark=True
    )
    recorder.capture(distance)
    assert np.allclose(np.diag(distance), 0)


def test_get_asset_clusters(recorder, portfolio_module):
    recorder.capture(portfolio_module.get_asset_clusters(include_benchmark=True))
    recorder.capture(
        portfolio_module.get_asset_clusters(
            method="ftca", threshold=0.7, include_benchmark=True
        )
    )
    recorder.capture(
        portfolio_module.get_asset_clusters(
            cluster_criterion="standardized_silhouette", include_benchmark=True
        )
    )
    with pytest.raises(InvalidArgumentError, match="method must be one of"):
        portfolio_module.get_asset_clusters(method="k_means")


def test_get_coskewness_and_cokurtosis_matrix(recorder, portfolio_module):
    coskewness = portfolio_module.get_coskewness_matrix()
    recorder.capture(coskewness)
    recorder.capture(portfolio_module.get_coskewness_matrix(method="exponential"))
    cokurtosis = portfolio_module.get_cokurtosis_matrix()
    recorder.capture(cokurtosis)
    recorder.capture(portfolio_module.get_cokurtosis_matrix(method="semi"))
    # The diagonal of the standardized matrices is each asset's moment skewness and
    # (non-excess) kurtosis.
    returns = portfolio_module._get_returns("daily", False)
    assert coskewness.loc["AAPL", ("AAPL", "AAPL")] == pytest.approx(
        returns["AAPL"].skew()
        * (len(returns) - 2)
        / np.sqrt(len(returns) * (len(returns) - 1)),
        abs=1e-4,
    )
    assert cokurtosis.shape == (2, 8)


def test_get_estimation_uncertainty(recorder, portfolio_module):
    table = portfolio_module.get_estimation_uncertainty(n_bootstrap=200)
    recorder.capture(table)
    assert (table["Lower"] < table["Expected Return"]).all()
    assert (table["Upper"] > table["Expected Return"]).all()
    recorder.capture(
        portfolio_module.get_estimation_uncertainty(
            method="normal", n_bootstrap=200, output="covariance", rounding=6
        )
    )


@pytest.mark.parametrize(
    "expected_returns",
    ["geometric", "exponential_geometric", "james_stein", "bodnar_okhrin_parolya"],
)
def test_the_optimizers_take_the_shrunk_and_compounded_expected_returns(
    portfolio_module, expected_returns
):
    table = portfolio_module.get_mean_variance_weights(
        expected_returns=expected_returns, include_benchmark=True, rounding=8
    )
    assert table["Weight"].drop("Portfolio").sum() == pytest.approx(1, abs=1e-4)
    assert np.allclose(
        table["Expected Return"].drop("Portfolio"),
        portfolio_module.get_expected_returns_estimate(
            method=expected_returns, include_benchmark=True, rounding=8
        ).iloc[:, 0],
    )


@pytest.fixture
def fama_french(monkeypatch, portfolio_module):
    """
    Offline daily Fama and French five factors (and the risk free rate) on the days of the
    test data: the market factor follows the Benchmark, the others are noise.
    """
    from financetoolkit.performance import performance_model  # noqa: PLC0415

    returns = portfolio_module._historical_data["daily"]["Return"].fillna(0)
    rng = np.random.default_rng(11)
    factors = pd.DataFrame(
        rng.normal(0.0001, 0.005, (len(returns), 4)),
        index=returns.index,
        columns=["SMB", "HML", "RMW", "CMA"],
    )
    factors.insert(
        0, "Mkt-RF", returns["Benchmark"] + rng.normal(0, 0.002, len(returns))
    )
    factors["HML"] += 0.3 * returns["MSFT"]
    factors["RF"] = 0.0001
    monkeypatch.setattr(
        performance_model, "obtain_fama_and_french_dataset", lambda **_: factors
    )
    portfolio_module._factor_datasets.clear()
    yield factors.drop(columns="RF")
    portfolio_module._factor_datasets.clear()


def test_get_factor_loadings(recorder, portfolio_module, fama_french):
    table = portfolio_module.get_factor_loadings(include_benchmark=True, rounding=6)
    recorder.capture(table)
    # The Benchmark is the market factor without the noise.
    assert table.loc["Benchmark", "Mkt-RF"] == pytest.approx(1, abs=0.05)
    recorder.capture(
        portfolio_module.get_factor_loadings(
            selection="forward", period="monthly", rounding=6
        )
    )
    recorder.capture(portfolio_module.get_factor_loadings(selection="pcr", rounding=6))


def test_get_covariance_estimate_factor(recorder, portfolio_module, fama_french):
    covariance = portfolio_module.get_covariance_estimate(method="factor", rounding=8)
    recorder.capture(covariance)
    recorder.capture(
        portfolio_module.get_covariance_estimate(
            method="factor", factor_selection="backward", rounding=8
        )
    )
    weights = portfolio_module.get_minimum_variance_weights(
        covariance="factor", rounding=8
    )
    assert weights["Weight"].drop("Portfolio").sum() == pytest.approx(1, abs=1e-6)


def test_get_covariance_estimate_robust(recorder, portfolio_module):
    for method in (
        "minimum_covariance_determinant",
        "jlogo",
        "geodesic",
        "regime_adjusted_ew",
    ):
        recorder.capture(
            portfolio_module.get_covariance_estimate(
                method=method, include_benchmark=True, rounding=8
            )
        )
    recorder.capture(
        portfolio_module.get_covariance_estimate(
            method="regime_adjusted_ew", half_life=20, rounding=8
        )
    )
    # With three assets the TMFG links every pair, so j-LoGo is the sample covariance.
    assert np.allclose(
        portfolio_module.get_covariance_estimate(
            method="jlogo", include_benchmark=True, rounding=10
        ),
        portfolio_module.get_covariance_estimate(include_benchmark=True, rounding=10),
    )
    # The robust estimate is reproducible and feeds the optimizers.
    weights = portfolio_module.get_minimum_variance_weights(
        covariance="minimum_covariance_determinant", period="weekly", rounding=8
    )
    assert weights["Weight"].drop("Portfolio").sum() == pytest.approx(1, abs=1e-6)


def test_get_risk_contributions_rolling(recorder, portfolio_module):
    table = portfolio_module.get_risk_contributions(
        weights={"AAPL": 0.7, "MSFT": 0.3}, rolling=60, rounding=8
    )
    recorder.capture(table["Percentage Contribution"])
    static = portfolio_module.get_risk_contributions(
        weights={"AAPL": 0.7, "MSFT": 0.3}, rounding=8
    )
    assert list(table["Percentage Contribution"].columns) == ["AAPL", "MSFT", "Total"]
    assert table["Percentage Contribution"]["Total"].eq(1).all()
    assert static.shape == (3, 6)

    with pytest.raises(InvalidArgumentError, match="rolling is available"):
        portfolio_module.get_risk_contributions(risk_measure="cvar", rolling=60)
    with pytest.raises(InvalidArgumentError, match="rolling must be between"):
        portfolio_module.get_risk_contributions(rolling=1)


def test_get_risk_contributions_finite_differences(recorder, portfolio_module):
    for measure in ("maximum_drawdown", "kurtosis", "evar"):
        table = portfolio_module.get_risk_contributions(
            weights={"AAPL": 0.7, "MSFT": 0.3}, risk_measure=measure, rounding=8
        )
        recorder.capture(table)
        assert table.loc["Total", "Percentage Contribution"] == pytest.approx(1)


def test_get_factor_risk_contributions(recorder, portfolio_module, fama_french):
    table = portfolio_module.get_factor_risk_contributions(rounding=8)
    recorder.capture(table)
    total = portfolio_module.get_risk_contributions(rounding=8)
    assert table.loc["Total", "Risk Contribution"] == pytest.approx(
        total.loc["Total", "Risk Contribution"], rel=1e-5
    )
    recorder.capture(
        portfolio_module.get_factor_risk_contributions(
            weights={"AAPL": 0.7, "MSFT": 0.3}, risk_measure="cvar", rounding=8
        )
    )


def test_get_factor_attribution(recorder, portfolio_module, fama_french):
    table = portfolio_module.get_factor_attribution(rounding=8)
    recorder.capture(table.iloc[:20])
    assert np.allclose(
        table["Common Return"] + table["Specific Return"], table["Total Return"]
    )
    recorder.capture(
        portfolio_module.get_factor_attribution(
            weights={"AAPL": 0.7, "MSFT": 0.3}, period="monthly", rounding=8
        )
    )


def test_get_entropy_pooling(recorder, portfolio_module):
    table = portfolio_module.get_entropy_pooling(
        views={"AAPL": 0.05}, volatility_views={"MSFT": 0.3}, rounding=6
    )
    recorder.capture(table)
    # The posterior covariance is on the basis the views are imposed on, so the volatility
    # view comes back exactly, on daily as on monthly returns.
    assert table.loc["MSFT", "Posterior Volatility"] == pytest.approx(0.3, abs=1e-6)
    monthly = portfolio_module.get_entropy_pooling(
        volatility_views={"MSFT": 0.3}, period="monthly", rounding=10
    )
    assert monthly.loc["MSFT", "Posterior Volatility"] == pytest.approx(0.3, abs=1e-7)
    recorder.capture(
        portfolio_module.get_entropy_pooling(
            views={"AAPL": 0.05}, output="summary", rounding=6
        )
    )
    recorder.capture(
        portfolio_module.get_entropy_pooling(
            opinions=[{"views": {"AAPL": 0.05}}, {"views": {"MSFT": (">=", 0.4)}}],
            pooling="logarithmic",
            rounding=6,
        )
    )


def test_get_return_contributions(recorder, portfolio_module):
    table = portfolio_module.get_return_contributions(period="yearly", rounding=8)
    recorder.capture(table)
    assert np.allclose(
        table.drop(columns="Portfolio").sum(axis=1), table["Portfolio"], atol=1e-7
    )
    recorder.capture(
        portfolio_module.get_return_contributions(
            weights={"AAPL": 0.7, "MSFT": 0.3}, period="quarterly", rounding=8
        )
    )


def test_get_black_litterman_weights_with_factor_views(
    recorder, portfolio_module, fama_french
):
    market = {"AAPL": 2.0, "MSFT": 1.5}
    recorder.capture(
        portfolio_module.get_black_litterman_weights(
            market_weights=market,
            method="augmented",
            views={"MSFT": 0.2},
            factor_views={"HML": 0.03},
        )
    )
    recorder.capture(
        portfolio_module.get_black_litterman_weights(
            method="bayesian", factor_views={"HML": 0.03, "SMB-HML": 0.01}
        )
    )
    # Factor views need the augmented or Bayesian method.
    with pytest.raises(InvalidArgumentError, match="Factor views need"):
        portfolio_module.get_black_litterman_weights(
            market_weights=market, factor_views={"HML": 0.03}
        )


def test_get_critical_line_weights(recorder, portfolio_module):
    table = portfolio_module.get_critical_line_weights(include_benchmark=True)
    recorder.capture(table)
    # The minimum variance portfolio is the last corner and the least volatile one.
    assert (
        table.loc["Minimum Variance", "Volatility"] <= table["Volatility"].min() + 1e-4
    )
    assert (
        table.loc["Maximum Sharpe", "Sharpe Ratio"]
        >= table["Sharpe Ratio"].max() - 1e-4
    )
    recorder.capture(
        portfolio_module.get_critical_line_weights(
            maximum_weight=0.5, include_benchmark=True
        )
    )


def test_get_worst_case_mean_variance_weights(recorder, portfolio_module):
    table = portfolio_module.get_worst_case_mean_variance_weights(
        confidence_level=0.5, include_benchmark=True
    )
    recorder.capture(table)
    assert (table["Worst-Case Return"] <= table["Expected Return"] + 1e-4).all()
    recorder.capture(
        portfolio_module.get_worst_case_mean_variance_weights(
            uncertainty="ellipsoid", objective="utility", include_benchmark=True
        )
    )
    target = portfolio_module.get_worst_case_mean_variance_weights(
        objective="minimum_variance", target_return=-0.16, include_benchmark=True
    )
    recorder.capture(target)
    assert target.loc["Portfolio", "Worst-Case Return"] >= -0.16 - 1e-4


def test_get_distributionally_robust_cvar_weights(recorder, portfolio_module):
    table = portfolio_module.get_distributionally_robust_cvar_weights(
        include_benchmark=True
    )
    recorder.capture(table)
    assert (table["Worst-Case CVaR"] >= table["CVaR"] - 1e-4).all()
    recorder.capture(
        portfolio_module.get_distributionally_robust_cvar_weights(
            wasserstein_radius=0.0, risk_aversion=5.0, include_benchmark=True
        )
    )


def test_hierarchical_weights_on_the_dbht(recorder, portfolio_module):
    # Three assets form one bubble of the TMFG, so the DBHT holds a single cluster.
    herc = portfolio_module.get_hierarchical_equal_risk_contribution_weights(
        linkage_method="dbht", include_benchmark=True
    )
    recorder.capture(herc)
    assert (herc["Cluster"].drop("Portfolio") == 1).all()
    recorder.capture(
        portfolio_module.get_hierarchical_risk_parity_weights(
            linkage_method="dbht", codependence="spearman", include_benchmark=True
        )
    )
    recorder.capture(
        portfolio_module.get_nested_clustered_optimization_weights(
            linkage_method="dbht", include_benchmark=True
        )
    )
    recorder.capture(
        portfolio_module.get_schur_complementary_weights(
            linkage_method="dbht", include_benchmark=True
        )
    )
    recorder.capture(
        portfolio_module.get_asset_clusters(
            linkage_method="dbht", codependence="distance", include_benchmark=True
        )
    )


def _synthetic_construction(
    index: pd.PeriodIndex, assets: int = 3, end_date: str | None = None
) -> tuple[PortfolioConstruction, pd.DataFrame]:
    """A Portfolio Construction module on random daily returns and a 3% risk free rate."""
    rng = np.random.default_rng(5)
    returns = pd.DataFrame(
        rng.normal(0.0008, 0.015, (len(index), assets)),
        index=index,
        columns=["A", "B", "C"][:assets],
    )
    construction = PortfolioConstruction(
        tickers=returns.columns.tolist(),
        historical_data={"daily": pd.concat({"Return": returns}, axis=1)},
        risk_free_rate_data={"daily": pd.Series(0.03, index=index)},
        rounding=None,
        end_date=end_date,
    )
    return construction, returns


def test_without_company_profiles_the_error_names_the_sources(monkeypatch):
    monkeypatch.setenv("FINANCETOOLKIT_STRICT_ERRORS", "1")
    construction, _ = _synthetic_construction(
        pd.bdate_range("2022-01-03", periods=300).to_period("D")
    )
    calls = []
    construction._profile_function = lambda: calls.append(1)
    construction._fund_function = lambda by, assets: None
    cases = [
        (
            lambda: construction.get_black_litterman_weights(views={"A": 0.1}),
            "market_weights",
        ),
        (
            lambda: construction.get_minimum_variance_weights(
                sector_bounds={"Technology": (0, 0.4)}
            ),
            "minimum_weight and maximum_weight",
        ),
        (
            lambda: construction.get_minimum_variance_weights(
                country_bounds={"US": (0, 0.4)}
            ),
            "minimum_weight and maximum_weight",
        ),
        (construction.get_look_through_exposure, 'by="holdings"'),
    ]
    for call, alternative in cases:
        with pytest.raises(ValueError, match="nor Yahoo Finance") as error:
            call()
        assert alternative in str(error.value)
    # Nothing is cached, so every call asks for the profiles again.
    assert len(calls) == len(cases)
    assert construction._profile is None
    # The alternatives work without the profiles.
    assert not construction.get_black_litterman_weights(
        views={"A": 0.1}, market_weights={"A": 1, "B": 1, "C": 1}
    ).empty
    assert not construction.get_look_through_exposure(by="holdings").empty


def test_return_contributions_start_when_every_asset_held_has_a_return():
    index = pd.bdate_range("2022-01-03", periods=300).to_period("D")
    construction, returns = _synthetic_construction(index)
    # C is listed on the 101st day; B has no trade on one day after that.
    returns.iloc[:100, 2] = np.nan
    returns.iloc[150, 1] = np.nan
    construction._historical_data["daily"] = pd.concat({"Return": returns}, axis=1)
    table = construction.get_return_contributions(
        weights={"A": 0.5, "B": 0.3, "C": 0.2}, period="daily"
    )
    # The days before C's listing are left out instead of counting as returns of 0.
    assert table.index[0] == returns.index[100]
    assert len(table) == len(returns) - 100
    np.testing.assert_allclose(
        table["Portfolio"], returns.iloc[100:].fillna(0) @ [0.5, 0.3, 0.2]
    )
    assert table.loc[returns.index[150], "B"] == 0
    # Without C the sample is the whole range.
    assert (
        len(
            construction.get_return_contributions(
                weights={"A": 0.5, "B": 0.5}, period="daily"
            )
        )
        == len(returns) - 1
    )


def test_a_net_exposure_other_than_one_holds_the_rest_in_cash():
    construction, _ = _synthetic_construction(
        pd.bdate_range("2022-01-03", periods=300).to_period("D")
    )
    assets = ["A", "B", "C"]
    full = construction.get_maximum_sharpe_weights(maximum_weight=2.0)

    for net_exposure in (0.5, 1.5):
        table = construction.get_maximum_sharpe_weights(
            maximum_weight=2.0, net_exposure=net_exposure
        )
        weights = table.loc[assets, "Weight"]
        np.testing.assert_allclose(
            weights, net_exposure * full.loc[assets, "Weight"], atol=1e-6
        )
        assert table.loc["Cash", "Weight"] == pytest.approx(1 - net_exposure)
        assert table.loc["Cash", "Expected Return"] == pytest.approx(0.03)
        assert table.loc["Portfolio", "Weight"] == pytest.approx(1)
        assert table.loc["Portfolio", "Expected Return"] == pytest.approx(
            weights @ table.loc[assets, "Expected Return"] + (1 - net_exposure) * 0.03
        )
        # The same mix of assets has the same Sharpe ratio, the one maximized.
        assert table.loc["Portfolio", "Sharpe Ratio"] == pytest.approx(
            full.loc["Portfolio", "Sharpe Ratio"], rel=1e-6
        )
    assert "Cash" not in full.index


def test_a_market_neutral_minimum_risk_portfolio_holds_nothing():
    construction, _ = _synthetic_construction(
        pd.bdate_range("2022-01-03", periods=300).to_period("D")
    )
    assets = ["A", "B", "C"]
    neutral = {"minimum_weight": -1.0, "net_exposure": 0.0, "gross_exposure": 2.0}
    tables = [
        construction.get_minimum_variance_weights(**neutral),
        construction.get_mean_risk_weights(risk_measure="mad", **neutral),
        construction.get_mean_risk_weights(risk_measure="cvar", **neutral),
        construction.get_distributionally_robust_cvar_weights(**neutral),
    ]
    for table in tables:
        # The least risky market neutral portfolio holds nothing: it has no volatility to
        # share out, so the risk contributions and the Sharpe ratio are NaN.
        np.testing.assert_allclose(table.loc[assets, "Weight"], 0, atol=1e-6)
        assert table.loc["Cash", "Weight"] == pytest.approx(1)
        assert table.loc["Portfolio", "Volatility"] == pytest.approx(0, abs=1e-9)
        assert table["Risk Contribution"].isna().all()
        assert np.isnan(table.loc["Portfolio", "Sharpe Ratio"])


def test_the_transaction_cost_is_shown_and_taken_from_the_expected_return():
    construction, _ = _synthetic_construction(
        pd.bdate_range("2022-01-03", periods=300).to_period("D")
    )
    current = {"A": 0.6, "B": 0.4}
    gross = construction.get_maximum_sharpe_weights(current_weights=current)
    table = construction.get_maximum_sharpe_weights(
        current_weights=current, transaction_cost=0.02
    )
    portfolio = table.loc["Portfolio"]
    assets = ["A", "B", "C"]
    cost = 0.02 * portfolio["Turnover"]
    before_cost = table.loc[assets, "Weight"] @ table.loc[assets, "Expected Return"]

    assert "Transaction Cost" not in gross.columns
    assert cost > 0
    assert portfolio["Transaction Cost"] == pytest.approx(cost)
    np.testing.assert_allclose(
        table.loc[assets, "Transaction Cost"], 0.02 * table.loc[assets, "Turnover"]
    )
    assert portfolio["Expected Return"] == pytest.approx(before_cost - cost)
    assert portfolio["Sharpe Ratio"] == pytest.approx(
        (before_cost - cost - 0.03) / portfolio["Volatility"]
    )


def test_returns_on_every_calendar_day_are_annualized_with_365_days():
    construction, returns = _synthetic_construction(
        pd.period_range("2023-01-01", "2024-12-31", freq="D"), assets=2
    )
    table = construction.get_maximum_sharpe_weights()
    np.testing.assert_allclose(
        table.loc[["A", "B"], "Expected Return"], returns.mean() * 365
    )

    options = {"methods": "equal_weight", "lookback": 20, "rebalancing": "yearly"}
    path = construction.get_optimization_backtest(output="returns", **options)[
        "Equal Weight"
    ].dropna()
    summary = construction.get_optimization_backtest(**options).loc["Equal Weight"]
    assert summary["Annualized Return"] == pytest.approx(
        (1 + path).prod() ** (365 / len(path)) - 1
    )
    assert summary["Annualized Volatility"] == pytest.approx(path.std() * np.sqrt(365))


@pytest.mark.parametrize("last_rate", [0.03, None])
def test_backtest_sharpe_ratios_only_use_rates_on_days_with_returns(last_rate):
    index = pd.bdate_range("2023-01-02", periods=120).to_period("D")
    construction, returns = _synthetic_construction(index, assets=2)
    # The benchmark starts ten days before the end. Earlier rates count only for
    # the equal weight portfolio, even when the last ten quotes are missing.
    daily = construction._historical_data["daily"]
    daily["Return", "Benchmark"] = returns.mean(axis=1).iloc[-10:]
    rates = pd.Series(0.07, index=index, dtype="Float64")
    rates.iloc[-10:] = last_rate
    construction._risk_free_rate_data["daily"] = rates

    options = {"methods": "equal_weight", "lookback": 20}
    paths = construction.get_optimization_backtest(output="returns", **options)
    summary = construction.get_optimization_backtest(**options)

    for name, rate in {
        "Equal Weight": rates.loc[paths.index].mean(),
        "Benchmark": last_rate or 0,
    }.items():
        path = paths[name].dropna()
        assert summary.loc[name, "Sharpe Ratio"] == pytest.approx(
            (path.mean() * 252 - rate) / (path.std() * np.sqrt(252))
        )


def test_risk_metrics_measure_the_benchmark_over_its_own_dates():
    # Assets with returns on every calendar day, and a benchmark that only trades on the
    # weekdays of the last 60 days, when the risk free rate is lower.
    index = pd.period_range("2023-01-01", periods=200, freq="D")
    construction, returns = _synthetic_construction(index, assets=2)
    recent = index[-60:]
    weekdays = recent[recent.dayofweek < 5]  # noqa: PLR2004
    construction._historical_data["daily"]["Return", "Benchmark"] = returns.mean(
        axis=1
    ).loc[weekdays]
    rates = pd.Series(0.07, index=index)
    rates.iloc[-60:] = 0.03
    construction._risk_free_rate_data["daily"] = rates

    metrics = construction.get_portfolio_risk_metrics(
        weights={returns.columns[0]: 0.5, returns.columns[1]: 0.5}, rounding=12
    )
    benchmark = construction._get_benchmark_returns("daily", index).dropna()
    assert len(benchmark) == len(weekdays)
    assert metrics.loc["Annualized Volatility", "Benchmark"] == pytest.approx(
        benchmark.std() * np.sqrt(252)
    )
    assert metrics.loc["Sharpe Ratio", "Benchmark"] == pytest.approx(
        (benchmark.mean() * 252 - 0.03) / (benchmark.std() * np.sqrt(252))
    )
    portfolio = returns.mean(axis=1)
    assert metrics.loc["Sharpe Ratio", "Portfolio"] == pytest.approx(
        (portfolio.mean() * 365 - rates.mean()) / (portfolio.std() * np.sqrt(365))
    )


def test_the_backtest_runs_to_the_end_of_the_data(caplog):
    index = pd.bdate_range("2022-01-03", periods=200).to_period("D")
    construction, returns = _synthetic_construction(index)
    daily = construction._historical_data["daily"]
    # One market is closed on the last day, the others are open.
    daily.loc[index[-1], ("Return", "A")] = np.nan
    options = {"methods": "equal_weight", "lookback": 40, "output": "returns"}

    path = construction.get_optimization_backtest(**options)["Equal Weight"]
    assert path.index[-1] == index[-1]
    # Equal weights from the last month end, drifted, with A at 0% on the last day.
    held = daily["Return"].loc[path.index[path.index > "2022-09-30"]].fillna(0)
    value = (1 + held).cumprod().sum(axis=1)
    assert path.iloc[-1] == pytest.approx(value.iloc[-1] / value.iloc[-2] - 1)
    assert "has no returns after" not in caplog.text

    # An asset whose returns stop months before the end is held at 0% and said so.
    daily.loc[index[-80:], ("Return", "C")] = np.nan
    path = construction.get_optimization_backtest(**options)["Equal Weight"]
    assert path.index[-1] == index[-1]
    assert "C has no returns after" in caplog.text


def test_a_backtest_strategy_whose_bounds_cannot_be_met_is_refused():
    construction, _ = _synthetic_construction(
        pd.bdate_range("2022-01-03", periods=200).to_period("D")
    )
    options = {"methods": "minimum_variance", "lookback": 40, "maximum_weight": 0.3}

    # Bounds no weights can meet fail every rebalancing date alike: a mistake in the call.
    for output in ("summary", "weights"):
        with pytest.raises(InvalidArgumentError, match="cannot sum to one"):
            construction.get_optimization_backtest(output=output, **options)


def test_get_covariance_estimate_split_and_robust(recorder, portfolio_module):
    for method in ("denoised_detoned", "nercome", "mm", "rocke"):
        covariance = portfolio_module.get_covariance_estimate(
            method=method, include_benchmark=True, rounding=8
        )
        recorder.capture(covariance)
        eigenvalues = np.linalg.eigvalsh(covariance.to_numpy())
        if method == "denoised_detoned":
            # The market component is removed, so the matrix is singular.
            assert eigenvalues.min() == pytest.approx(0, abs=1e-6)
        else:
            assert eigenvalues.min() > 0
    # The robust estimates feed the optimizers.
    weights = portfolio_module.get_minimum_variance_weights(
        covariance="rocke", include_benchmark=True
    )
    assert weights["Weight"].drop("Portfolio").sum() == pytest.approx(1, abs=1e-6)


def test_get_covariance_estimate_ccc_garch(recorder, portfolio_module):
    # Rounded to 6 decimals: the GARCH legs come from a multi-start likelihood fit whose
    # optimum moves by about 1e-8 (relative) under 1e-12 changes of the returns.
    covariance = portfolio_module.get_covariance_estimate(
        method="ccc_garch", rounding=6
    )
    recorder.capture(covariance)
    coskewness = portfolio_module.get_coskewness_matrix(method="ccc_garch", rounding=6)
    recorder.capture(coskewness)
    # The constant correlations are those of the standardized residuals, below the
    # sample correlation of returns that share volatility bursts.
    correlation = covariance.loc["AAPL", "MSFT"] / np.sqrt(
        covariance.loc["AAPL", "AAPL"] * covariance.loc["MSFT", "MSFT"]
    )
    assert 0 < correlation < 1


def test_get_random_matrix_statistics(recorder, portfolio_module):
    summary = portfolio_module.get_random_matrix_statistics(include_benchmark=True)
    recorder.capture(summary)
    eigenvalues = portfolio_module.get_random_matrix_statistics(
        output="eigenvalues", include_benchmark=True
    )
    recorder.capture(eigenvalues)
    assert eigenvalues["Eigenvalue"].sum() == pytest.approx(3, abs=1e-3)
    assert summary["Signal Eigenvalues"].iloc[0] == eigenvalues["Signal"].sum()
    with pytest.raises(InvalidArgumentError, match="output must be one of"):
        portfolio_module.get_random_matrix_statistics(output="pdf")


def test_get_expected_returns_estimate_centroid(recorder, portfolio_module):
    table = portfolio_module.get_expected_returns_estimate(
        ranking=["MSFT", "Benchmark", "AAPL"], include_benchmark=True
    )
    recorder.capture(table)
    assert table["Centroid"]["MSFT"] > 0 > table["Centroid"]["AAPL"]
    assert table["Centroid"]["Benchmark"] == pytest.approx(0)
    recorder.capture(
        portfolio_module.get_expected_returns_estimate(
            method="centroid",
            ranking={"AAPL": 2.0, "MSFT": 2.0, "Benchmark": 1.0},
            include_benchmark=True,
        )
    )
    # Without a ranking every other estimator is shown, and the centroid alone says what to pass.
    assert "Centroid" not in portfolio_module.get_expected_returns_estimate().columns
    with pytest.raises(InvalidArgumentError, match="ranking="):
        portfolio_module.get_expected_returns_estimate(method="centroid")


def test_get_codependence_matrix_angular_and_gnpr(recorder, portfolio_module):
    for method in ("absolute_angular", "squared_angular", "gnpr"):
        recorder.capture(
            portfolio_module.get_codependence_matrix(
                method=method, include_benchmark=True
            )
        )
    distance = portfolio_module.get_codependence_matrix(
        method="gnpr", gnpr_theta=1.0, distance=True, include_benchmark=True
    )
    recorder.capture(distance)
    assert np.allclose(np.diag(distance), 0)


def test_get_asset_clusters_onc(recorder, portfolio_module):
    clusters = portfolio_module.get_asset_clusters(method="onc", include_benchmark=True)
    recorder.capture(clusters)
    for seed in (1, 2):
        assert clusters.equals(
            portfolio_module.get_asset_clusters(
                method="onc", seed=seed, include_benchmark=True
            )
        )
    weights = portfolio_module.get_nested_clustered_optimization_weights(
        cluster_criterion="onc", include_benchmark=True
    )
    recorder.capture(weights)
    assert (weights["Cluster"].drop("Portfolio") == clusters["Cluster"]).all()
    with pytest.raises(InvalidArgumentError, match="HERC splits its weight"):
        portfolio_module.get_hierarchical_equal_risk_contribution_weights(
            cluster_criterion="onc"
        )


def test_get_entropy_pooling_ranking(recorder, portfolio_module):
    # The history has AAPL above MSFT; the opposite ranking pulls them level.
    table = portfolio_module.get_entropy_pooling(ranking=["MSFT", "AAPL"], rounding=6)
    recorder.capture(table)
    assert (
        table.loc["MSFT", "Posterior Return"] >= table.loc["AAPL", "Posterior Return"]
    )
    unchanged = portfolio_module.get_entropy_pooling(
        ranking=["AAPL", "MSFT"], output="summary"
    )
    assert unchanged["Relative Entropy"].iloc[0] == pytest.approx(0, abs=1e-10)
    recorder.capture(
        portfolio_module.get_entropy_pooling(
            opinions=[{"ranking": ["MSFT", "AAPL"]}, {"views": {"AAPL": 0.3}}],
            rounding=6,
        )
    )


@pytest.fixture(scope="module")
def constant_price_portfolio():
    """The offline Toolkit's portfolio module with a constant price for MSFT."""
    from financetoolkit import Toolkit

    historical = pd.read_pickle("tests/datasets/historical_dataset.pickle").drop(
        columns=["Return", "Cumulative Return"], level=0
    )
    for column in ["Open", "High", "Low", "Close", "Adj Close"]:
        historical[(column, "MSFT")] = 100.0
    toolkit = Toolkit(
        tickers=["AAPL", "MSFT"],
        historical=historical,
        convert_currency=False,
        start_date="2019-12-31",
        end_date="2023-01-01",
        sleep_timer=False,
    )
    toolkit._daily_risk_free_rate = pd.read_pickle(
        "tests/datasets/risk_free_rate.pickle"
    )
    toolkit._daily_treasury_data = pd.read_pickle("tests/datasets/treasury_data.pickle")
    return toolkit.portfolio


@pytest.mark.parametrize(
    "method",
    [
        "get_minimum_variance_weights",
        "get_mean_variance_weights",
        "get_mean_risk_weights",
        "get_distributionally_robust_cvar_weights",
        "get_optimization_backtest",
    ],
)
def test_an_asset_without_volatility_has_no_sharpe_ratio(
    constant_price_portfolio, method
):
    table = getattr(constant_price_portfolio, method)()
    numbers = table.select_dtypes("number").to_numpy(float)

    assert not table.empty
    assert not np.isinf(numbers).any()


@pytest.mark.parametrize(
    ("method", "arguments", "name"),
    [
        ("get_minimum_variance_weights", {"covariance": "bogus"}, "covariance"),
        ("get_optimization_backtest", {"covariance": "bogus"}, "covariance"),
        ("get_codependence_matrix", {"covariance": "bogus"}, "covariance"),
        (
            "get_hierarchical_risk_parity_weights",
            {"linkage_method": "bogus"},
            "linkage_method",
        ),
        (
            "get_schur_complementary_weights",
            {"linkage_method": "bogus"},
            "linkage_method",
        ),
        ("get_stacking_weights", {"final_method": "bogus"}, "final_method"),
        ("get_stacking_weights", {"methods": "minimum_variance,bogus"}, "methods"),
        ("get_covariance_estimate", {"factor_selection": "bogus"}, "factor_selection"),
        ("get_entropy_pooling", {"pooling": "bogus"}, "pooling"),
        ("get_codependence_matrix", {"bins": "bogus"}, "bins"),
        ("get_codependence_matrix", {"alpha": 1.5}, "alpha"),
    ],
)
def test_an_unknown_option_raises(portfolio_module, method, arguments, name):
    with pytest.raises(InvalidArgumentError, match=name):
        getattr(portfolio_module, method)(**arguments)


def test_equal_weights_are_not_reported_as_rescaled(portfolio_module, caplog):
    with caplog.at_level("INFO"):
        portfolio_module.get_risk_contributions()

    assert "The weights sum to" not in caplog.text


def test_missing_profiles_are_reported_once(portfolio_module, monkeypatch, caplog):
    monkeypatch.setattr(portfolio_module, "_profile_function", lambda: None)
    monkeypatch.setattr(
        portfolio_module, "_fund_function", lambda kind, tickers: pd.DataFrame()
    )
    with caplog.at_level("ERROR"):
        assert portfolio_module.get_look_through_exposure().empty

    errors = [record for record in caplog.records if record.levelname == "ERROR"]
    assert len(errors) == 1
    assert "neither Financial Modeling Prep nor Yahoo" in errors[0].getMessage()


def test_a_fund_without_weightings_for_want_of_a_key_is_named(
    portfolio_module, monkeypatch, caplog
):
    # Yahoo Finance gives the profiles without a key, but not the countries of a fund, nor the
    # sectors of a bond fund.
    profile = pd.DataFrame(
        {
            "AAPL": ["Technology", "United States", False, False],
            "MSFT": [None, None, True, False],
        },
        index=["Sector", "Country", "isEtf", "isFund"],
    )
    monkeypatch.setattr(portfolio_module, "_profile", None)
    monkeypatch.setattr(portfolio_module, "_profile_function", lambda: profile)
    monkeypatch.setattr(
        portfolio_module, "_fund_function", lambda kind, tickers: pd.DataFrame()
    )

    exposure = portfolio_module.get_look_through_exposure(
        weights={"AAPL": 0.4, "MSFT": 0.6}
    )

    assert exposure["Exposure"].to_dict() == {"Unclassified": 0.6, "Technology": 0.4}
    assert (
        "No sector weightings data is available for the funds MSFT, so" in caplog.text
    )

    portfolio_module.get_look_through_exposure(
        weights={"AAPL": 0.4, "MSFT": 0.6}, by="country"
    )
    assert (
        "No country weightings data is available for the funds MSFT (Financial"
        in caplog.text
    )


def test_a_fund_without_weightings_of_the_kind_is_unclassified(test_toolkit, caplog):
    # MSFT stands in for a gold fund: it has fund information but no country weightings,
    # and its profile names where the fund is registered, which is not what it holds.
    construction = _offline_construction(test_toolkit)
    construction._profile_function = lambda: pd.DataFrame(
        {"AAPL": {"Country": "US"}, "MSFT": {"Country": "IE"}}
    )
    construction._benchmark_name = None
    construction._fund_function = lambda kind, tickers: (
        pd.DataFrame({"MSFT": {"Name": "Gold Fund", "Asset Class": "Commodity"}})
        if kind == "information"
        else pd.DataFrame()
    )

    exposure = construction.get_look_through_exposure(
        weights={"AAPL": 0.7, "MSFT": 0.3}, by="country"
    )["Exposure"]

    assert exposure.to_dict() == pytest.approx(
        {"United States": 0.7, "Unclassified": 0.3}
    )
    assert "Ireland" not in exposure.index
    assert (
        "No country weightings data is available for the funds MSFT, so their weight counts as Unclassified."
        in caplog.text
    )


def test_fund_holdings_without_a_symbol_stay_apart():
    holdings = pd.DataFrame(
        {
            "Name": ["Treasury 2030", "Gold", "Apple"],
            "ISIN": ["US912", "", "US037"],
            "Weight": [0.6, 0.3, 0.1],
        },
        index=pd.MultiIndex.from_tuples(
            [("BND", ""), ("BND", ""), ("BND", "AAPL")], names=[None, "Asset"]
        ),
    )

    weights = funds_model.get_fund_weights(
        "holdings",
        ["BND"],
        api_key="key",
        own_tickers=["BND"],
        own_fund_data=lambda dataset: holdings,
        start="2026-01-01",
        end="2026-11-27",
        other_toolkit=None,
    )

    assert weights["BND"].to_dict() == {"AAPL": 0.1, "Gold": 0.3, "US912": 0.6}


def _closing_construction(
    returns: pd.DataFrame, currencies: dict[str, str] | None = None
) -> PortfolioConstruction:
    """A Portfolio Construction module on given daily returns, with closes and currencies."""
    closes = (1 + returns.fillna(0)).cumprod() * 100
    return PortfolioConstruction(
        tickers=returns.columns.tolist(),
        historical_data={
            "daily": pd.concat({"Return": returns, "Close": closes}, axis=1)
        },
        risk_free_rate_data={"daily": pd.Series(0.03, index=returns.index)},
        currency_function=(lambda: pd.Series(currencies)) if currencies else None,
        rounding=None,
    )


def test_returns_of_a_closed_market_day_are_carried_into_the_next_day():
    index = pd.period_range("2024-01-01", periods=8, freq="D")
    returns = pd.DataFrame(
        {
            "A": [0.01, 0.02, -0.01, 0.03, 0.01, -0.02, 0.01, 0.02],
            "B": [0.02, -0.01, np.nan, 0.01, 0.02, 0.01, -0.01, 0.01],
        },
        index=index,
    )
    sample = _closing_construction(returns)._get_returns("daily", False)

    # The day B's market was closed is left out, and A's return on it compounds into the next day.
    assert index[2] not in sample.index
    assert sample.loc[index[3], "A"] == pytest.approx(0.99 * 1.03 - 1)
    assert sample.loc[index[3], "B"] == pytest.approx(0.01)
    assert sample.loc[index[0], "A"] == 0.01
    assert ((1 + sample["A"]).prod()) == pytest.approx((1 + returns["A"]).prod())


def test_a_late_listing_names_the_dates_of_the_sample(caplog):
    index = pd.period_range("2024-01-01", periods=30, freq="D")
    rng = np.random.default_rng(3)
    returns = pd.DataFrame(
        rng.normal(0, 0.01, (30, 2)), index=index, columns=["A", "B"]
    )
    returns.iloc[:10, 1] = np.nan

    with caplog.at_level("WARNING", logger="financetoolkit"):
        sample = _closing_construction(returns)._get_returns("daily", False)

    assert len(sample) == 20
    message = caplog.records[-1].getMessage()
    assert message.startswith("The sample starts on 2024-01-11")
    assert "B had no return before it" in message
    assert diagnostics_model.MISSING_DATA_PATTERN.search(message)


def test_get_returns_handles_duplicate_dates_at_first_valid_index(caplog):
    dates = pd.DatetimeIndex(
        [
            "2024-01-01",
            "2024-01-01",
            "2024-01-02",
            "2024-01-01",
            "2024-01-03",
            "2024-01-04",
        ]
    )
    returns = pd.DataFrame(
        {
            "A": [np.nan, np.nan, 0.01, 0.02, 0.03, 0.04],
            "B": [0.01, 0.02, 0.01, -0.01, 0.02, 0.01],
        },
        index=dates,
    )

    with caplog.at_level("WARNING", logger="financetoolkit"):
        sample = _closing_construction(returns)._get_returns("daily", False)

    assert len(sample) == 4
    assert sample.iloc[0]["A"] == pytest.approx(0.01)
    assert not caplog.records


def test_weights_below_one_hold_the_rest_as_cash_at_the_risk_free_rate(caplog):
    construction, returns = _synthetic_construction(
        pd.period_range("2024-01-01", periods=300, freq="B")
    )
    full = {"A": 0.5, "B": 0.3, "C": 0.2}
    partial = {asset: 0.8 * weight for asset, weight in full.items()}

    with caplog.at_level("WARNING", logger="financetoolkit"):
        invested = construction.get_portfolio_risk_metrics(weights=full)["Portfolio"]
        held = construction.get_portfolio_risk_metrics(weights=partial)["Portfolio"]
        levered = construction.get_portfolio_risk_metrics(
            weights={asset: 1.25 * weight for asset, weight in full.items()}
        )["Portfolio"]

    expected = returns @ pd.Series(partial) + 0.2 * 0.03 / 252
    assert held["Annualized Return"] == pytest.approx(
        (1 + expected).prod() ** (252 / len(expected)) - 1
    )
    assert held["Annualized Volatility"] == pytest.approx(
        0.8 * invested["Annualized Volatility"]
    )
    assert levered["Annualized Volatility"] == pytest.approx(
        1.25 * invested["Annualized Volatility"]
    )
    # The excess return and its volatility scale together.
    assert held["Sharpe Ratio"] == pytest.approx(invested["Sharpe Ratio"])
    assert "The weights sum to 0.8000: the rest, 0.2000, is held as cash" in caplog.text
    assert "The weights sum to 1.2500: the rest, 0.2500, is borrowed" in caplog.text
    assert all(
        diagnostics_model.MISSING_DATA_PATTERN.search(record.getMessage())
        for record in caplog.records
        if record.getMessage().startswith("The weights sum to")
    )


def test_diversification_metrics_scale_the_weights_to_one(caplog):
    construction, _ = _synthetic_construction(
        pd.period_range("2024-01-01", periods=300, freq="B")
    )
    with caplog.at_level("WARNING", logger="financetoolkit"):
        partial = construction.get_diversification_metrics(weights={"A": 0.4, "B": 0.4})
    full = construction.get_diversification_metrics(weights={"A": 0.5, "B": 0.5})

    pd.testing.assert_series_equal(partial, full)
    assert "The weights sum to 0.8000 and are scaled to one" in caplog.text


def test_return_contributions_add_a_cash_column():
    construction, _ = _synthetic_construction(
        pd.period_range("2024-01-01", periods=300, freq="D")
    )
    table = construction.get_return_contributions(
        weights={"A": 0.5, "B": 0.25}, period="daily"
    )

    # A quarter in cash earns the 3% risk free rate over the 365 days of a calendar year.
    assert table["Cash"].to_numpy() == pytest.approx(0.25 * 0.03 / 365)
    pd.testing.assert_series_equal(
        table.drop(columns="Portfolio").sum(axis=1),
        table["Portfolio"],
        check_names=False,
    )


def test_discrete_allocation_keeps_the_cash_the_weights_leave():
    index = pd.period_range("2024-01-01", periods=10, freq="B")
    returns = pd.DataFrame(0.0, index=index, columns=["A", "B"])
    construction = _closing_construction(returns)

    held = construction.get_discrete_allocation(
        weights={"A": 0.4, "B": 0.4}, portfolio_value=10000
    )
    borrowed = construction.get_discrete_allocation(
        weights={"A": 0.75, "B": 0.5}, portfolio_value=10000
    )

    assert held.loc[["A", "B"], "Shares"].tolist() == [40, 40]
    assert held.loc[
        "Leftover Cash", ["Amount", "Target Weight"]
    ].tolist() == pytest.approx([2000, 0.2])
    assert borrowed.loc[
        "Leftover Cash", ["Amount", "Target Weight"]
    ].tolist() == pytest.approx([-2500, -0.25])
    assert borrowed.loc["Total", "Amount"] == pytest.approx(10000)


def test_assets_in_different_currencies_are_noted(caplog):
    index = pd.period_range("2024-01-01", periods=10, freq="B")
    rng = np.random.default_rng(4)
    returns = pd.DataFrame(
        rng.normal(0, 0.01, (10, 2)), index=index, columns=["SPY", "ULVR.L"]
    )
    construction = _closing_construction(returns, {"SPY": "USD", "ULVR.L": "GBp"})

    with caplog.at_level("WARNING", logger="financetoolkit"):
        construction.get_portfolio_risk_metrics()

    message = next(
        record.getMessage()
        for record in caplog.records
        if "currencies" in record.getMessage()
    )
    assert "(SPY: USD, ULVR.L: GBp)" in message
    assert diagnostics_model.MISSING_DATA_PATTERN.search(message)


def test_a_discrete_allocation_across_currencies_is_refused():
    index = pd.period_range("2024-01-01", periods=10, freq="B")
    returns = pd.DataFrame(0.0, index=index, columns=["VOD.L", "BARC.L"])
    construction = _closing_construction(returns, {"VOD.L": "GBp", "BARC.L": "GBP"})

    with pytest.raises(InvalidArgumentError, match="VOD.L: GBp, BARC.L: GBP"):
        construction.get_discrete_allocation()


def test_assets_in_one_currency_are_allocated_without_a_note(caplog):
    index = pd.period_range("2024-01-01", periods=10, freq="B")
    returns = pd.DataFrame(0.0, index=index, columns=["A", "B"])
    construction = _closing_construction(returns, {"A": "EUR", "B": "EUR"})

    with caplog.at_level("WARNING", logger="financetoolkit"):
        construction.get_discrete_allocation()

    assert "currencies" not in caplog.text


def test_get_stress_test_holds_cash_at_the_treasury_bill_yield(test_toolkit):
    construction = _offline_construction(test_toolkit)
    weights = {"AAPL": 0.6, "MSFT": 0.4}
    scenarios = {"Crash": ("2020-02-19", "2020-03-23")}
    invested = construction.get_stress_test(
        weights=weights, scenarios=scenarios, rounding=12
    )
    held = construction.get_stress_test(
        weights={asset: 0.5 * weight for asset, weight in weights.items()},
        scenarios=scenarios,
        rounding=12,
    )

    assert "Cash" not in invested.columns
    assert held.loc["Crash", "Cash"] == pytest.approx(1.015 ** (33 / 365) - 1)
    assert held.loc["Crash", "Portfolio Return"] == pytest.approx(
        0.5 * invested.loc["Crash", "Portfolio Return"]
        + 0.5 * held.loc["Crash", "Cash"],
        abs=1e-4,
    )


def test_look_through_exposure_adds_a_cash_row(test_toolkit):
    construction = _offline_construction(test_toolkit)
    exposure = construction.get_look_through_exposure(
        weights={"AAPL": 0.5, "MSFT": 0.3}
    )

    assert exposure.loc["Cash", "Exposure"] == pytest.approx(0.2)
    assert exposure["Exposure"].sum() == pytest.approx(1)


def test_the_benchmark_return_of_a_day_an_asset_did_not_trade_is_carried():
    index = pd.bdate_range("2022-01-03", periods=300).to_period("D")
    construction, returns = _synthetic_construction(index, assets=2)
    benchmark = returns.mean(axis=1).rename("Benchmark")
    # A's market is closed on two days, one of them with a large fall of the benchmark.
    closed = index[[100, 200]]
    returns.loc[closed, "A"] = np.nan
    benchmark.loc[closed[0]] = -0.05
    construction._historical_data = {
        "daily": pd.concat({"Return": returns.assign(Benchmark=benchmark)}, axis=1)
    }

    kept = construction._get_returns("daily", False).index
    carried = construction._get_benchmark_returns("daily", kept)

    assert carried.index.equals(kept)
    # No return of the benchmark is lost, and a day after a kept day keeps its own return.
    assert (1 + carried).prod() == pytest.approx((1 + benchmark).prod())
    assert carried[index[101]] == pytest.approx(
        (1 - 0.05) * (1 + benchmark[index[101]]) - 1
    )
    assert carried[index[50]] == benchmark[index[50]]

    # A portfolio of the benchmark held as an asset returns what the Benchmark column does.
    metrics = construction.get_portfolio_risk_metrics(
        weights={"Benchmark": 0.999, "A": 0.001}, include_benchmark=True, rounding=8
    )
    assert metrics.loc["Annualized Return", "Portfolio"] == pytest.approx(
        metrics.loc["Annualized Return", "Benchmark"], abs=5e-4
    )


def test_fund_sectors_under_other_names_are_read_as_those_of_the_profiles():
    sectors = pd.DataFrame(
        {
            "CSPX.L": {
                "Information Technology": 0.35,
                "Financials": 0.13,
                "Health Care": 0.1,
                "Technology": 0.02,
                "Industrials": 0.4,
            }
        }
    )

    weights = funds_model.get_fund_weights(
        "sector",
        ["CSPX.L"],
        api_key="key",
        own_tickers=["CSPX.L"],
        own_fund_data=lambda dataset: sectors,
        start="2026-01-01",
        end="2026-11-27",
        other_toolkit=None,
    )

    assert weights["CSPX.L"].to_dict() == pytest.approx(
        {
            "Technology": 0.37,
            "Financial Services": 0.13,
            "Healthcare": 0.1,
            "Industrials": 0.4,
        }
    )


def test_brinson_attribution_warns_when_benchmark_sectors_have_no_sector_fund(
    test_toolkit, caplog
):
    construction = _offline_construction(test_toolkit)
    construction._fund_function = lambda kind, tickers: pd.DataFrame(
        {"SPY": {"Technology": 0.4, "Healthcare": 0.3, "Gold Miners": 0.3}}
        if tickers == ["SPY"]
        else {}
    )

    with caplog.at_level("WARNING", logger="financetoolkit"):
        attribution = construction.get_brinson_attribution()

    assert "Gold Miners" not in attribution.index
    message = next(
        record.message
        for record in caplog.records
        if record.message.startswith("No sector fund data is available")
    )
    assert "Gold Miners (30.0% of SPY)" in message
    assert diagnostics_model.missing_data_notes([message]) == [message]


def test_black_litterman_market_weights_are_market_caps_in_one_currency(caplog):
    construction, _ = _synthetic_construction(
        pd.bdate_range("2022-01-03", periods=300).to_period("D")
    )
    construction._profile_function = lambda: pd.DataFrame(
        {
            "A": {"Market Capitalization": 100.0, "Currency": "USD"},
            "B": {"Market Capitalization": 1000.0, "Currency": "DKK"},
            "C": {"Market Capitalization": 100.0, "Currency": "EUR"},
        }
    )
    construction._market_cap_function = lambda: (
        pd.Series({"A": 100.0, "B": 150.0, "C": 125.0}),
        "USD",
    )

    with caplog.at_level("WARNING", logger="financetoolkit"):
        table = construction.get_black_litterman_weights(rounding=8)

    assert table["Market Weight"].to_dict() == pytest.approx(
        {"A": 100 / 375, "B": 150 / 375, "C": 125 / 375}
    )
    message = next(
        record.message
        for record in caplog.records
        if record.message.startswith("The market weights are")
    )
    assert "of today in USD" in message
    assert diagnostics_model.missing_data_notes([message]) == [message]


def test_given_weights_are_checked_against_the_limits_of_the_optimizers(test_toolkit):
    construction = _offline_construction(test_toolkit)

    table = construction.get_weight_limit_check(
        weights={"AAPL": 0.38, "MSFT": 0.32, "Benchmark": 0.3},
        maximum_weight=0.3,
        sector_bounds={"Technology": (0, 0.6)},
        country_bounds={"United States": (0, 0.8)},
        current_weights={"AAPL": 0.3, "MSFT": 0.3, "Benchmark": 0.4},
        maximum_turnover=0.1,
        include_benchmark=True,
    )

    assert table.index.name == "Limit"
    assert table.loc["Weight AAPL"].tolist() == [
        0.38,
        0.0,
        0.3,
        0.08,
        "8 percentage points over",
    ]
    assert table["Result"].to_dict() == {
        "Weight AAPL": "8 percentage points over",
        "Weight MSFT": "2 percentage points over",
        "Weight Benchmark": "Within",
        "Sector Technology": "10 percentage points over",
        # The country reads as the bounds name it, as for the optimizers.
        "Country United States": "Within",
        "Net Exposure": "Within",
        # The trades from the current weights, 0.08 + 0.02 + 0.1, against 0.1.
        "Turnover": "10 percentage points over",
    }


def test_a_weight_check_does_not_scale_or_complete_the_weights(test_toolkit):
    construction = _offline_construction(test_toolkit)

    # An asset left out has a weight of 0 and the rest is not scaled to one.
    half = construction.get_weight_limit_check(weights={"AAPL": 0.5})
    market_neutral = construction.get_weight_limit_check(
        weights={"AAPL": 0.5, "MSFT": -0.5}, minimum_weight=-0.5, net_exposure=0
    )

    assert half["Value"].tolist() == [0.5, 0.0, 0.5]
    assert half.loc["Net Exposure", "Result"] == "50 percentage points under"
    assert (market_neutral["Result"] == "Within").all()
    # Without weights, those of the Portfolio the Toolkit came from. Without such a
    # Portfolio there are none: equal weights would pass a cap of 60% for holdings
    # nobody has, so the check is refused, whatever the limits.
    no_weights = "there are no weights to check: pass the weights"
    with pytest.raises(InvalidArgumentError, match=no_weights):
        construction.get_weight_limit_check(maximum_weight=0.6)
    with pytest.raises(InvalidArgumentError, match=no_weights):
        construction.get_weight_limit_check()
    with pytest.raises(InvalidArgumentError, match="not loaded: TSLA"):
        construction.get_weight_limit_check(weights={"TSLA": 1.0})
    with pytest.raises(
        InvalidArgumentError, match="The weights of AAPL are not numbers"
    ):
        construction.get_weight_limit_check(weights={"AAPL": None, "MSFT": 1.0})
    with pytest.raises(InvalidArgumentError, match="needs the current weights"):
        construction.get_weight_limit_check(weights={"AAPL": 1.0}, maximum_turnover=0.1)


def test_a_weight_check_reads_the_weights_of_the_portfolio_as_they_are(test_toolkit):
    # A Portfolio that is half invested: its weights are checked as they are, not scaled to
    # one, and the turnover is measured from the same weights, so nothing is traded.
    construction = _offline_construction(test_toolkit)
    days = pd.period_range("2020-03-30", "2020-03-31", freq="D")
    limits = {"net_exposure": 0.5, "maximum_weight": 0.4, "maximum_turnover": 0.01}

    for held in ({"AAPL": 0.2, "MSFT": 0.3}, {"AAPL": 0.5, "MSFT": -0.5}):
        construction._portfolio_weights = {
            "daily": pd.DataFrame([held, held], index=days)
        }
        if held["MSFT"] < 0:
            limits = {"net_exposure": 0, "minimum_weight": -0.5}
        stored = construction.get_weight_limit_check(**limits)
        given = construction.get_weight_limit_check(
            weights=held,
            current_weights=held if "maximum_turnover" in limits else None,
            **limits,
        )

        assert stored["Value"].tolist()[:2] == list(held.values())
        assert (stored["Result"] == "Within").all()
        pd.testing.assert_frame_equal(stored, given)


def test_a_weight_check_does_not_read_an_unknown_weight_of_the_portfolio_as_zero(
    test_toolkit, caplog
):
    # The Portfolio does not know the latest weight of MSFT, which does not make it 0.
    construction = _offline_construction(test_toolkit)
    days = pd.period_range("2020-03-30", "2020-03-31", freq="D")
    stored = {"AAPL": 0.4, "MSFT": float("nan")}
    construction._portfolio_weights = {
        "daily": pd.DataFrame([stored, stored], index=days)
    }
    target = {"AAPL": 0.4, "MSFT": 0.0}
    reason = "The latest weights of the Portfolio are unknown for MSFT"

    # Neither as the weights to check nor as the weights to trade from.
    for limits, instead in (
        ({"net_exposure": 0.4}, "pass the weights to check instead"),
        ({"weights": target, "maximum_turnover": 0.0}, "pass current_weights instead"),
    ):
        caplog.clear()
        with caplog.at_level("ERROR", logger="financetoolkit"):
            assert construction.get_weight_limit_check(**limits).empty
        assert reason in caplog.text
        assert instead in caplog.text

    # Weights that are given are checked, and trade from the weights that are given.
    given = construction.get_weight_limit_check(
        weights=target, current_weights=target, maximum_turnover=0.0, net_exposure=0.4
    )
    assert (given["Result"] == "Within").all()
    assert not construction.get_weight_limit_check(weights=target).empty

    # An unknown weight of an asset that is not checked, the benchmark, is not in the way.
    stored = {"AAPL": 0.45, "MSFT": 0.55, "Benchmark": float("nan")}
    construction._portfolio_weights = {
        "daily": pd.DataFrame([stored, stored], index=days)
    }
    for limits in (
        {},
        {"weights": {"AAPL": 0.45, "MSFT": 0.55}, "maximum_turnover": 0},
    ):
        table = construction.get_weight_limit_check(**limits)
        assert table["Value"].tolist() == [0.45, 0.55, 1.0, 0.0][: len(table)]
        assert table["Result"].isin(["Within", "No limit"]).all()
    caplog.clear()
    with caplog.at_level("ERROR", logger="financetoolkit"):
        assert construction.get_weight_limit_check(include_benchmark=True).empty
    assert "are unknown for SPY" in caplog.text


def test_a_weight_check_compares_as_the_optimizers_do(test_toolkit):
    construction = _offline_construction(test_toolkit)

    # Within the tolerance of the optimizers at the limit itself, outside just beyond it.
    at_the_limit = construction.get_weight_limit_check(
        weights={"AAPL": 0.50000001, "MSFT": 0.49999999}, maximum_weight=0.5
    )
    beyond = construction.get_weight_limit_check(
        weights={"AAPL": 0.5000001, "MSFT": 0.4999999}, maximum_weight=0.5
    )
    assert (at_the_limit["Result"] == "Within").all()
    assert beyond.loc["Weight AAPL", "Result"] == "0.00001 percentage points over"

    # A difference smaller than the rounding is not shown as 0 next to its Result.
    small = construction.get_weight_limit_check(
        weights={"AAPL": 0.30004, "MSFT": 0.69996}, maximum_weight={"AAPL": 0.3}
    )
    assert small.loc["Weight AAPL", "Result"] == "0.004 percentage points over"
    assert small.loc["Weight AAPL", "Difference"] == pytest.approx(0.00004)
    assert small.loc["Weight AAPL", "Value"] == 0.3  # noqa: PLR2004

    # Limits no weights can meet together are not refused, as an optimizer refuses them:
    # each row checks its own limit.
    halves = {"AAPL": 0.5, "MSFT": 0.5}
    concentrated = construction.get_weight_limit_check(
        weights=halves, maximum_weight=0.3
    )
    assert concentrated["Result"].tolist()[:2] == ["20 percentage points over"] * 2

    # Limits that cannot be read are refused, with the words of the optimizers.
    unreadable = [
        ({"maximum_weight": float("nan")}, "maximum_weight is not a number"),
        (
            {"minimum_weight": {"AAPL": float("nan")}},
            "minimum_weight is not a number for AAPL",
        ),
        (
            {"current_weights": {"AAPL": float("nan"), "MSFT": 1.0}},
            "current_weights is not a number for AAPL",
        ),
        ({"net_exposure": float("nan")}, "net_exposure is not a number"),
        (
            {"minimum_weight": 0.6, "maximum_weight": 0.4},
            "The minimum weight is above the maximum weight for AAPL, MSFT",
        ),
        (
            {"current_weights": {"AAPL": 1.0}, "maximum_turnover": -0.1},
            "The maximum turnover cannot be negative",
        ),
    ]
    for limits, reason in unreadable:
        with pytest.raises(InvalidArgumentError) as refusal:
            construction.get_weight_limit_check(weights=halves, **limits)
        assert reason in str(refusal.value)


def test_the_weights_of_an_optimizer_pass_a_check_of_its_limits(test_toolkit):
    construction = _offline_construction(test_toolkit)
    limits = {
        "maximum_weight": {"AAPL": 0.2},
        "sector_bounds": {"Technology": (0.3, 0.5)},
        "current_weights": {"AAPL": 0.4, "MSFT": 0.4, "Benchmark": 0.2},
        "maximum_turnover": 0.8,
        "include_benchmark": True,
    }

    optimal = construction.get_minimum_variance_weights(rounding=10, **limits)[
        "Weight"
    ].drop("Portfolio")
    check = construction.get_weight_limit_check(weights=optimal.to_dict(), **limits)

    assert (check["Result"] == "Within").all()
    # The weights held now are outside two of the limits the optimizer was given.
    held = construction.get_weight_limit_check(
        weights=limits["current_weights"], **limits
    )
    assert held["Result"][held["Result"] != "Within"].to_dict() == {
        "Weight AAPL": "20 percentage points over",
        "Sector Technology": "30 percentage points over",
    }


def test_weights_naming_the_benchmark_say_it_is_left_out(test_toolkit):
    construction = _offline_construction(test_toolkit)
    construction._benchmark_name = "SPY"
    reason = (
        r"not loaded: SPY\. SPY is the benchmark, so it is left out as a ticker, also as "
        r"an asset of a portfolio of the tickers; set benchmark_ticker to another ticker"
    )

    with pytest.raises(InvalidArgumentError, match=reason):
        construction.get_risk_contributions(weights={"AAPL": 0.5, "SPY": 0.5})
    with pytest.raises(InvalidArgumentError, match=reason):
        construction.get_weight_limit_check(weights={"AAPL": 0.5, "SPY": 0.5})

    # Another unknown asset is only named.
    with pytest.raises(InvalidArgumentError) as error:
        construction.get_weight_limit_check(weights={"AAPL": 0.5, "TSLA": 0.5})
    assert str(error.value) == "The weights name assets that are not loaded: TSLA."
