"""Every method of a function with several methods has a block of its own in the docstring.

The documentation gives every method a page of its own, built from the block that explains it: a
paragraph opening with its name ("The Price Bands are ...") and its formula ("The formula for the
Price Bands ..."). The option label under Args names that block ("price_bands" (Price Bands, ...)),
so the pages can be matched to the options.
"""

import ast
import re
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent / "financetoolkit"

# The packages written this way, and the functions of other packages that are; the rest join as
# their docstrings move to this layout.
CONVERTED_PACKAGES = ("financetoolkit/technicals/",)
CONVERTED_FUNCTIONS = {
    "get_volatility",
    "get_value_at_risk",
    "get_conditional_value_at_risk",
    "get_garch",
    "get_hill_estimator",
    "get_hurst_exponent",
    "get_fractal_dimension",
    "get_lyapunov_exponent",
    "get_price_impact",
    "get_bid_ask_spread",
    "get_zero_trading_days",
    "get_unit_root_test",
    "get_engle_granger_cointegration",
    "get_cointegrating_regression",
    "get_long_memory_test",
    "get_two_sample_t_test",
    "get_heteroskedasticity_test",
    "get_durbin_watson_test",
    "get_non_nested_test",
    "get_ramsey_reset_test",
    "get_chow_test",
    "get_normality_test",
    "get_ljung_box_test",
    "get_variance_ratio_test",
    "get_cusum_test",
    "get_exponential_smoothing_forecast",
    "get_seasonal_decomposition",
    "get_forecast_error",
    "get_directional_accuracy_test",
    "get_data_snooping_test",
    "get_ols",
    "get_binary_choice_regression",
    "get_entropy",
    "get_spectral_density",
    "get_beta",
    "get_alpha",
    "get_sharpe_ratio",
    "get_sortino_ratio",
    "get_market_timing_model",
    "get_sharpe_ratio_difference_test",
    "get_momentum",
    "get_appraisal_ratio",
    "get_duration",
    "get_nelson_siegel_svensson",
    "get_term_premium",
    "get_fitted_bond_curve",
    "get_altman_z_score",
    "get_merton_distance_to_default",
    "get_dupont_analysis",
    "get_beneish_m_score",
    "get_accrual_quality",
    "get_earnings_attributes",
    "get_implied_cost_of_capital",
    "get_economic_value_added",
    "get_unlevered_beta",
    "get_gordon_growth_model",
    "get_spread_option",
    "get_binomial_model",
    "get_american_option",
    "get_asian_option",
    "get_volatility_surface",
    "get_expected_returns_estimate",
    "get_covariance_estimate",
    "get_codependence_matrix",
    "get_asset_clusters",
    "get_black_litterman_weights",
    "get_risk_contributions",
    "get_mean_risk_weights",
    "get_risk_parity_weights",
    "get_taylor_rule",
    "get_money_supply",
    "get_natural_rate_of_interest",
    "get_operating_profitability",
    "get_enterprise_book_to_price",
    "get_research_and_development_ratio",
    "get_fixed_asset_age",
    "get_asset_liquidity",
    "get_dividend_events",
    "get_dividend_growth",
    "get_firm_age",
    "get_net_external_financing",
    "get_dividend_payout_ratio",
    "get_investment_to_assets",
}

# Functions whose options are settings of one measure rather than measures of their own.
ONE_MEASURE = {
    "get_inertia",
    "get_psychological_line",
    "get_relative_volatility_index",
    "get_relative_volume",
    "get_event_filter",
    "get_sample_weights",
    "get_bet_sizes",
    "get_local_volatility_surface",
    "get_inventory_turnover_ratio",
    "get_working_capital_turnover_ratio",
    "get_net_borrowing_cost",
    "get_income_quality_ratio",
    "get_dirty_surplus",
    "get_debt_to_assets_ratio",
    "get_capex_coverage_ratio",
    "get_capex_dividend_coverage_ratio",
    "get_debt_to_capital_ratio",
    "get_debt_to_market_cap_ratio",
    "get_cash_interest_coverage_ratio",
    "get_debt_to_enterprise_value_ratio",
    "get_price_to_cash_flow_ratio",
    "get_shareholder_yield",
}


def get_method_options(docstring: str) -> list[tuple[str, str]]:
    """The values of the method argument with the name their label starts with."""
    found = re.search(r"\n\s*method \([^)]*\):(.*?)Defaults to", docstring, re.DOTALL)
    if not found:
        return []
    text = " ".join(found.group(1).split())
    return [
        (value, label.split(", ")[0].strip())
        for value, label in re.findall(r'"([a-z_0-9]+)" \(([^)]+)\)', text)
    ]


def get_unnamed_blocks() -> list[str]:
    """Every option of a converted controller whose label names no block of the description."""
    problems = []
    for path in sorted(PACKAGE.rglob("*_controller.py")):
        relative = path.relative_to(PACKAGE.parent).as_posix()
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, ast.FunctionDef) or node.name in ONE_MEASURE:
                continue
            if not (
                relative.startswith(CONVERTED_PACKAGES)
                or node.name in CONVERTED_FUNCTIONS
            ):
                continue
            if not any(argument.arg == "method" for argument in node.args.args):
                continue
            docstring = ast.get_docstring(node) or ""
            description = " ".join(docstring.split("\nArgs:")[0].split())
            for value, name in get_method_options(docstring):
                opens = re.search(rf"(?:^|\. |: )The {re.escape(name)}\b", description)
                formula = re.search(
                    rf"The formula for the {re.escape(name)}\b", description
                )
                if not (opens and formula):
                    problems.append(f"{relative}::{node.name} {value!r} names {name!r}")
    return problems


def test_every_method_option_names_its_block():
    problems = get_unnamed_blocks()

    assert not problems, "\n".join(problems)
