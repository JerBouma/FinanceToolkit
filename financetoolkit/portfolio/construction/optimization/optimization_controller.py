"""Portfolio Optimization Module"""

__docformat__ = "google"

import functools
from typing import Literal

import numpy as np
import pandas as pd

from financetoolkit.portfolio.construction.attribution import attribution_model
from financetoolkit.portfolio.construction.optimization import (
    estimation_model,
    optimization_model,
)
from financetoolkit.portfolio.helpers import (
    BENCHMARK_TICKER,
    PORTFOLIO_TICKER,
    check_weight_assets,
)
from financetoolkit.utilities.dataframe_model import filter_shown_columns
from financetoolkit.utilities.error_model import (
    InvalidArgumentError,
    check_option,
    handle_errors,
    validate_alpha,
)
from financetoolkit.utilities.logger_model import get_logger
from financetoolkit.utilities.sources_model import track_sources

# ruff: noqa: E501

logger = get_logger()

# The largest gap between the sum of the weights and one that is not shown as cash, well
# above the rounding of the solvers.
CASH_TOLERANCE = 1e-6

# The optimizers that stacking combines, with the names they are shown under.
STACKING_METHODS = {
    "minimum_variance": "Minimum Variance",
    "maximum_sharpe": "Maximum Sharpe",
    "risk_parity": "Risk Parity",
    "inverse_volatility": "Inverse Volatility",
    "maximum_diversification": "Maximum Diversification",
    "hierarchical_risk_parity": "Hierarchical Risk Parity",
    "hierarchical_equal_risk_contribution": "Hierarchical Equal Risk Contribution",
    "nested_clustered_optimization": "Nested Clustered Optimization",
    "schur_complementary": "Schur Complementary",
    "minimum_cvar": "Minimum CVaR",
    "minimum_drawdown": "Minimum Drawdown",
    "minimum_mad": "Minimum MAD",
    "minimum_semideviation": "Minimum Semideviation",
    "equal_weight": "Equal Weight",
}
DEFAULT_STACKING_METHODS = (
    "inverse_volatility",
    "maximum_diversification",
    "hierarchical_risk_parity",
    "minimum_cvar",
)


@filter_shown_columns
@track_sources
class OptimizationConstruction:
    """
    Portfolio optimizers that set the weights of the assets of a Toolkit.

    They are minimum variance, maximum Sharpe, mean-variance, the efficient frontier, risk
    parity, hierarchical and nested clustered methods, inverse volatility, CVaR, drawdown,
    Omega, mean-risk (MAD, semideviation, Gini and other risk measures), the critical line
    algorithm, worst-case mean-variance, distributionally robust CVaR, diversification,
    tracking error, growth optimal, resampled and Black-Litterman weights.
    """

    def _get_current_weights(
        self,
        current_weights: dict[str, float] | None,
        assets: list[str],
        needed: bool,
    ) -> pd.Series | None:
        """
        The weights held now that the turnover is measured from: as given, otherwise,
        when a maximum turnover or transaction cost needs them, the latest weights of the
        Portfolio the Toolkit came from. None when neither applies.
        """
        if current_weights is not None:
            return pd.Series(current_weights, dtype=float)
        if needed and self._portfolio_weights:
            latest = self._portfolio_weights.get("daily", pd.DataFrame())
            if not latest.empty:
                return latest.iloc[-1].reindex(assets).fillna(0).astype(float)
        return None

    @staticmethod
    def _add_turnover(
        table: pd.DataFrame, weights: pd.Series, current: pd.Series | None
    ) -> pd.DataFrame:
        """
        The table with a Turnover column, $$abs(w_i - w_{0,i})$$ per asset and their sum for the
        portfolio, when there are current weights.
        """
        if current is None:
            return table
        traded = (weights - current.reindex(weights.index).fillna(0)).abs()
        table["Turnover"] = traded
        table.loc[PORTFOLIO_TICKER, "Turnover"] = traded.sum()
        return table

    def _weights_table(
        self,
        weights: pd.Series,
        expected_returns: pd.Series,
        covariance: pd.DataFrame,
        risk_free_rate: float,
        rounding: int | None,
        current: pd.Series | None = None,
        transaction_cost: float = 0.0,
    ) -> pd.DataFrame:
        """
        The weights with, per asset and for the portfolio, the expected return, volatility,
        Sharpe ratio and share of the portfolio's risk. Weights that do not sum to one leave
        the rest, 1 - Σw, in a Cash row at the risk free rate (negative when borrowed above
        a net exposure of one), so the portfolio's expected return and Sharpe ratio include
        it. With current weights it adds the Turnover, and with a transaction cost the
        Transaction Cost, the cost times $$abs(w_i - w_{0,i})$$ per asset, which the portfolio's
        expected return and Sharpe ratio are after, as the optimizers that take it maximize.
        """
        assets = weights
        cash = 1 - float(weights.sum())
        if abs(cash) > CASH_TOLERANCE:
            weights = pd.concat([weights, pd.Series({"Cash": cash})])
            expected_returns = pd.concat(
                [expected_returns, pd.Series({"Cash": risk_free_rate})]
            )
            with_cash = covariance.index.append(pd.Index(["Cash"]))
            covariance = covariance.reindex(
                index=with_cash, columns=with_cash, fill_value=0.0
            )
        volatility = pd.Series(np.sqrt(np.diag(covariance)), index=covariance.index)
        # An asset without volatility (cash, a constant price) has no Sharpe ratio rather
        # than an infinite one, as the Portfolio row has none without volatility.
        risky_volatility = volatility.where(
            volatility > optimization_model.ZERO_VOLATILITY_TOLERANCE
        )
        statistics = optimization_model.get_portfolio_statistics(
            weights, expected_returns, covariance, risk_free_rate
        )
        # A portfolio without volatility (a market neutral optimum that holds nothing) has
        # no risk to share out, so its risk contributions are NaN, as is its Sharpe ratio.
        if statistics["Volatility"] > optimization_model.ZERO_VOLATILITY_TOLERANCE:
            shares = optimization_model.get_risk_contributions(weights, covariance)[
                "Percentage Contribution"
            ]
        else:
            shares = pd.Series(np.nan, index=weights.index)
        table = pd.DataFrame(
            {
                "Weight": weights,
                "Expected Return": expected_returns,
                "Volatility": volatility,
                "Sharpe Ratio": (expected_returns - risk_free_rate) / risky_volatility,
                "Risk Contribution": shares,
            }
        )
        table.loc[PORTFOLIO_TICKER] = [
            weights.sum(),
            statistics["Expected Return"],
            statistics["Volatility"],
            statistics["Sharpe Ratio"],
            shares.sum(min_count=1),
        ]
        table = self._add_turnover(table, assets, current)
        if transaction_cost and current is not None:
            costs = transaction_cost * table["Turnover"].drop(PORTFOLIO_TICKER)
            table["Transaction Cost"] = costs
            table.loc[PORTFOLIO_TICKER, "Transaction Cost"] = costs.sum()
            table.loc[PORTFOLIO_TICKER, "Expected Return"] -= costs.sum()
            if not np.isnan(statistics["Sharpe Ratio"]):
                table.loc[PORTFOLIO_TICKER, "Sharpe Ratio"] = (
                    table.loc[PORTFOLIO_TICKER, "Expected Return"] - risk_free_rate
                ) / statistics["Volatility"]
        return self._round(table, rounding)

    def _get_constraints(
        self,
        assets: list[str],
        minimum_weight: float | dict[str, float] = 0.0,
        maximum_weight: float | dict[str, float] = 1.0,
        sector_bounds: dict[str, tuple[float, float]] | None = None,
        country_bounds: dict[str, tuple[float, float]] | None = None,
        look_through: bool = False,
    ) -> dict:
        """
        The weight constraints of the optimizers: the per-asset bounds as given and the
        sector and country bounds with the sector and country of each asset from the
        company profiles, which are only retrieved when a sector or country is bounded.
        Countries can be named in full or by their two-letter code. With `look_through` the
        bounds are on what the assets hold: the share of each asset in every sector or
        country, a fund by its sector or country weights (see `_get_group_shares`).
        """
        bounds = {
            classification: group_bounds
            for classification, group_bounds in (
                ("Sector", sector_bounds),
                ("Country", country_bounds),
            )
            if group_bounds
        }
        groups = None
        alternative = (
            "bound the assets one by one with minimum_weight and maximum_weight"
        )
        if bounds and look_through:
            groups = pd.concat(
                {
                    classification: self._get_group_shares(
                        assets, classification, alternative
                    )
                    for classification in bounds
                },
                axis=1,
            )
        elif bounds:
            groups = pd.DataFrame(
                {
                    classification: self._get_classification(
                        assets, classification, alternative
                    )
                    for classification in bounds
                }
            )
        if "Country" in bounds:
            from financetoolkit.economics.helpers import (  # noqa: PLC0415
                COUNTRY_CODES,
            )

            bounds["Country"] = {
                COUNTRY_CODES.get(country, country): bound
                for country, bound in bounds["Country"].items()
            }
        return {
            "minimum_weight": minimum_weight,
            "maximum_weight": maximum_weight,
            "groups": groups,
            "group_bounds": bounds or None,
        }

    def _get_group_shares(
        self, assets: list[str], classification: str, alternative: str
    ) -> pd.DataFrame:
        """
        The share of each asset in every sector or country with the funds looked through,
        as the look-through exposure spreads its weight (see
        `attribution_model.get_exposure_shares`): a fund by its sector or country weights,
        scaled down when they sum to more than one and with the part they leave out as
        "Other", a stock fully towards its own, and the benchmark as the fund it is. An
        asset without them (a fund without such weights, a stock without a profile) is
        "Unclassified", so the bounds on the sectors or countries cannot be checked for its
        weight, which a logged warning says. An asset without any fund data counts by its
        company profile, as a stock does. That is right for a stock; an asset the profile
        marks as a fund, or does not tell from one (see `_get_known_stocks`), is named in
        a logged warning, as the profile of a fund holds where it is registered and the
        sector of its manager, not what it holds.
        """
        tickers = {
            asset: (
                self._benchmark_name
                if asset == BENCHMARK_TICKER and self._benchmark_name
                else asset
            )
            for asset in assets
        }
        # A fund that is both a holding and the benchmark is retrieved once.
        by_profile: list[str] = []
        exposures = self._get_exposures(
            list(dict.fromkeys(tickers.values())),
            classification.lower(),
            alternative,
            by_profile,
        )
        stocks = self._get_known_stocks(by_profile) if by_profile else []
        unverified = [
            asset
            for asset, ticker in tickers.items()
            if ticker in by_profile and ticker not in stocks
        ]
        if unverified:
            logger.warning(
                "No fund data is available for %s: the %s bounds read the company profile "
                "instead, as for a stock. Of a fund, the profile holds where it is "
                "registered and the sector of its manager, not what it holds.",
                ", ".join(unverified),
                classification.lower(),
            )
        unknown = [
            asset for asset, ticker in tickers.items() if ticker not in exposures
        ]
        if unknown:
            # Worded as the warnings on missing data, which the MCP server shows as notes.
            logger.warning(
                "No %s data is available for %s, so the %s bounds cannot be checked for "
                "them: their weight counts as Unclassified.",
                classification.lower(),
                ", ".join(unknown),
                classification.lower(),
            )
        return (
            pd.DataFrame(
                {
                    asset: attribution_model.get_exposure_shares(exposures.get(ticker))
                    .groupby(level=0)
                    .sum()
                    for asset, ticker in tickers.items()
                }
            )
            .T.reindex(assets)
            .fillna(0.0)
        )

    def _add_hierarchical_risk(
        self,
        table: pd.DataFrame,
        weights: pd.Series,
        returns: pd.DataFrame,
        risk_measure: str,
        alpha: float,
        minimum_acceptable_return: float | str,
        rounding: int | None,
    ) -> pd.DataFrame:
        """
        The table of a hierarchical optimizer with a column of its risk measure per asset
        and for the portfolio, when that is a measure of the returns rather than the
        variance or volatility the table already shows.
        """
        if risk_measure in ("variance", "volatility"):
            return table
        table[optimization_model.HIERARCHICAL_RISK_MEASURES[risk_measure]] = (
            optimization_model.get_mean_risk_measure(
                returns.assign(**{PORTFOLIO_TICKER: returns @ weights}),
                risk_measure,
                alpha,
                minimum_acceptable_return,
            )
        )
        return self._round(table, rounding)

    @handle_errors
    def get_minimum_variance_weights(
        self,
        period: str = "daily",
        covariance: str = "sample",
        covariance_span: int = 180,
        minimum_weight: float | dict[str, float] = 0.0,
        maximum_weight: float | dict[str, float] = 1.0,
        sector_bounds: dict[str, tuple[float, float]] | None = None,
        country_bounds: dict[str, tuple[float, float]] | None = None,
        net_exposure: float = 1.0,
        gross_exposure: float | None = None,
        current_weights: dict[str, float] | None = None,
        maximum_turnover: float | None = None,
        l2_regularization: float = 0.0,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
        *,
        look_through: bool = False,
    ) -> pd.DataFrame:
        """
        Calculate the weights of the minimum variance portfolio: the fully invested portfolio of
        the Toolkit's assets with the lowest volatility.

        The minimum variance portfolio is the fully invested portfolio with the lowest volatility. It uses only the
        covariance matrix, not the expected returns, so the estimation error of the expected returns does not enter
        it.

        The weights minimize w'Σw subject to the weights summing to one and lying between
        the minimum and maximum weight, where Σ is the annualized covariance matrix of the
        returns.

        An L2 regularization γ adds the penalty γ w'w, so the weights minimize
        w'(Σ + γI)w, a ridge on the weights. With the weights summing to one, w'w is the
        squared distance from the equal weights plus 1/N, so a higher γ moves the
        portfolio towards equal weights, which tempers the estimation error in Σ.

        The optimizer never looks at expected returns, so a high weight reflects a low variance and low co-movement with
        the other assets in the sample, not a good return, and an asset with a poor expected return can still hold a
        large weight. With the default bounds the weights are long only and fully invested, and the result is only as
        reliable as the covariance it is built from, so a large weight on an asset with a short or calm history reflects
        that history rather than a lasting safety.

        For more information, see the following papers:

        - Markowitz, H. (1952). "Portfolio Selection." The Journal of Finance, 7(1), 77-91.
        - DeMiguel, V., Garlappi, L., Nogales, F. J. and Uppal, R. (2009). "A Generalized
          Approach to Portfolio Optimization: Improving Performance by Constraining
          Portfolio Norms." Management Science, 55(5), 798-812.
        - Hoerl, A. E. and Kennard, R. W. (1970). "Ridge Regression: Biased Estimation for
          Nonorthogonal Problems." Technometrics, 12(1), 55-67.
        - Lobo, M. S., Fazel, M. and Boyd, S. (2007). "Portfolio Optimization with Linear
          and Fixed Transaction Costs." Annals of Operations Research, 152(1), 341-365.

        Also known as: global minimum variance portfolio, GMV, lowest risk portfolio.

        Referenced against:
        - PyPortfolioOpt, EfficientFrontier.min_volatility: https://pyportfolioopt.readthedocs.io/en/latest/MeanVariance.html#pypfopt.efficient_frontier.EfficientFrontier.min_volatility
        - PyPortfolioOpt, objective_functions.L2_reg: https://pyportfolioopt.readthedocs.io/en/latest/MeanVariance.html#pypfopt.objective_functions.L2_reg
        - skfolio, MeanRisk: https://skfolio.org/generated/skfolio.optimization.MeanRisk.html

        Args:
            period (str, optional): The frequency of the returns the covariance matrix is estimated from. Options
                are: "daily" (daily returns), "weekly" (weekly returns), "monthly" (monthly returns), "quarterly"
                (quarterly returns), "yearly" (yearly returns). Defaults to "daily".
            covariance (str, optional): The estimator of the covariance matrix. The shrinkage and denoised
                estimators stabilize the weights when there are many assets compared to the number of periods.
                Options are: "sample" (the sample covariance, ddof=1), "ledoit_wolf" (shrunk towards the scaled
                identity, Ledoit and Wolf, 2004), "ledoit_wolf_constant_correlation" (shrunk towards the average
                correlation, Ledoit and Wolf, 2004), "ledoit_wolf_single_factor" (shrunk towards the covariance that
                the benchmark as a single factor implies, Ledoit and Wolf, 2003), "oas" (Oracle Approximating
                Shrinkage, Chen et al., 2010), "shrunk" (a fixed 10% towards the scaled identity), "semicovariance"
                (the co-movement below a zero return, Estrada, 2008), "exponential" (exponentially weighted, recent
                periods weigh most, RiskMetrics), "denoised" (the eigenvalues of the correlation matrix that random
                returns could produce averaged, Laloux et al., 2000), "denoised_spectral" (those eigenvalues set to
                zero), "denoised_shrink" (the noise correlations shrunk towards their diagonal, López de Prado,
                2020), "gerber" (co-movements beyond half a standard deviation, Gerber et al., 2022), "factor" (the
                covariance of the Fama and French five factor model with OLS loadings, Fama and French, 1993),
                "minimum_covariance_determinant" (the reweighted covariance of the half of the periods with the
                smallest covariance determinant, robust to outliers, Rousseeuw and Van Driessen, 1999), "jlogo" (the
                sparse inverse covariance on the TMFG planar graph of the correlations, Barfuss et al., 2016),
                "geodesic" (10% towards the scaled identity along the geodesic of the positive definite matrices,
                Bhatia, 2007), "regime_adjusted_ew" (exponentially weighted with a half-life of 40 periods, rescaled
                by the recent realized against predicted risk, Paleologo, 2025), "nercome" (eigenvectors from one
                part of the periods and the variances along them from the other, averaged over random splits, Lam,
                2016), "ccc_garch" (the next-period covariance of GARCH(1, 1) volatilities with constant
                correlations, Bollerslev, 1990), "mm" (the robust MM-estimator, Maronna et al., 2019), "rocke"
                (Rocke's robust S-estimator, Maronna et al., 2019). Defaults to "sample".
            covariance_span (int, optional): The span in periods of the exponentially weighted covariance; the
                weight of a period halves after about span / 2.9 periods. Defaults to 180.
            minimum_weight (float | dict[str, float], optional): The lowest weight of
                every asset, or per asset, e.g. {"AAPL": 0.05} (the others keep 0); a
                negative value allows short positions. Defaults to 0.
            maximum_weight (float | dict[str, float], optional): The highest weight of
                every asset, or per asset, e.g. {"AAPL": 0.3} (the others keep 1).
                Defaults to 1.
            sector_bounds (dict[str, tuple[float, float]] | None, optional): The minimum
                and maximum total weight per sector, e.g. {"Technology": (0, 0.4)}, with
                the sector of each asset from its company profile. Defaults to None.
            country_bounds (dict[str, tuple[float, float]] | None, optional): The minimum
                and maximum total weight per country, named in full or by its two-letter
                code, e.g. {"United States": (0, 0.6)}, with the country of each asset
                from its company profile. Defaults to None.
            net_exposure (float, optional): The sum of the weights: 1 for a fully invested
                portfolio, 0 for a market neutral one (which needs a negative
                minimum_weight). At 0 the portfolio with the lowest variance holds nothing,
                so all weights are 0. The rest, 1 minus the net exposure, is a Cash row at
                the risk free rate (negative when borrowed above one), which the Portfolio's
                Expected Return and Sharpe Ratio include. Defaults to 1.
            gross_exposure (float | None, optional): The highest sum of the absolute
                weights, which limits the leverage of a long-short portfolio, e.g. 1.6 for
                a 130/30 portfolio. Defaults to None, no limit.
            current_weights (dict[str, float] | None, optional): The weights held now,
                e.g. {"AAPL": 0.5, "MSFT": 0.5} (an asset left out is not held), which
                the turnover is measured from; they add a Turnover column, |w_i - w0_i|
                per asset and its sum for the portfolio. Defaults to None, which uses
                the latest weights of the Portfolio the Toolkit came from when a maximum
                turnover or transaction cost needs them.
            maximum_turnover (float | None, optional): The highest turnover
                Σ |w_i - w0_i| from the current weights, e.g. 0.2 to trade at most 10%
                of the portfolio each way. Defaults to None, no limit.
            l2_regularization (float, optional): The weight γ of the L2 penalty γ w'w on
                the weights, in annualized variance units, which pulls the portfolio
                towards equal weights and spreads it over more assets, e.g. 0.05. It is
                PyPortfolioOpt's L2_reg gamma on an annualized covariance matrix; on a
                covariance matrix per period, that gamma is γ divided by the number of
                periods in a year. Defaults to 0, no penalty.
            include_benchmark (bool, optional): Whether to include the benchmark as an
                asset. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.
            look_through (bool, optional): Whether the sector and country bounds count
                a fund by what it holds, its sector or country weights as
                `get_look_through_exposure` shows them, instead of by its profile, which
                holds the sector of its manager and the country it is registered in. Passed
                by name. Defaults to False.

        Returns:
            pd.DataFrame: Per asset and for the portfolio, the Weight, Expected Return,
            Volatility, Sharpe Ratio and Risk Contribution (the share of the portfolio's
            volatility). Returns and volatilities are annualized.

        Notes:
        - The returns are taken between the periods in which every asset has a return: a
          period in which one market is closed is left out and the returns of the other
          assets in it are carried, compounded, into the next period. An asset with a short
          history shortens the sample of all assets, which a logged warning names with the
          dates the sample covers.
        - The returns are in each asset's own listing currency, not converted; a logged
          warning names the currencies when they differ.
        - The expected returns are the historical average returns, annualized; the Sharpe
          ratios use the average risk free rate over the same periods.
        - Every optimizer with weight bounds takes the same constraints. Sector and
          country bounds limit the total weight of the assets in a group (an asset
          without a sector or country, such as the benchmark, is in none). With
          `look_through=True` they limit what the assets hold instead, as
          `get_look_through_exposure` shows it: a fund counts towards each sector or
          country by its share in the fund, $$sum(i=1..N, s_{i,g} * w_i)$$ (shares that sum to
          more than one scaled down, the part a fund leaves out as "Other"), the benchmark
          included when it is a fund, and an asset without such data as "Unclassified",
          which a logged warning names. An asset without any fund data counts by its
          profile, as a stock does; a logged warning names it when the profile marks it
          as a fund or does not tell it from one. A gross
          exposure limit is linearized with one extra variable $$t_i >= abs(w_i)$$ per asset
          ($$t_i >= w_i$$, $$t_i >= -w_i$$ and $$sum(i=1..N, t_i)$$ at most the limit), so the solution stays exact. A
          maximum turnover from the current weights is linearized the same way, with one
          variable $$d_i >= abs(w_i - w_{0,i})$$ per asset and $$sum(i=1..N, d_i)$$ at most the limit (Lobo, Fazel and
          Boyd, 2007). A combination of constraints no portfolio can meet raises an
          error before the optimization runs.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "JNJ", "XOM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.portfolio.get_minimum_variance_weights(
            sector_bounds={"Healthcare": (0, 0.4)}, maximum_weight={"XOM": 0.15}
        )
        ```

        Which returns:

        |           |   Weight |   Expected Return |   Volatility |   Sharpe Ratio |   Risk Contribution |
        |:----------|---------:|------------------:|-------------:|---------------:|--------------------:|
        | AAPL      |   0.1225 |            0.1932 |       0.2786 |         0.5725 |              0.1683 |
        | MSFT      |   0.3275 |            0.2017 |       0.2571 |         0.6534 |              0.4499 |
        | JNJ       |   0.4    |            0.0987 |       0.1673 |         0.3884 |              0.2624 |
        | XOM       |   0.15   |            0.2911 |       0.2702 |         0.9524 |              0.1194 |
        | Portfolio |   1      |            0.1729 |       0.1463 |         0.9513 |              1      |
        """
        _, expected_returns, covariance_matrix, risk_free_rate = self._get_inputs(
            period, include_benchmark, covariance, covariance_span
        )
        current = self._get_current_weights(
            current_weights,
            covariance_matrix.index.tolist(),
            maximum_turnover is not None,
        )
        weights = optimization_model.get_minimum_variance_weights(
            covariance_matrix,
            **self._get_constraints(
                covariance_matrix.index.tolist(),
                minimum_weight,
                maximum_weight,
                sector_bounds,
                country_bounds,
                look_through,
            ),
            net_exposure=net_exposure,
            gross_exposure=gross_exposure,
            current_weights=current,
            maximum_turnover=maximum_turnover,
            l2_regularization=l2_regularization,
        )
        table = self._weights_table(
            weights, expected_returns, covariance_matrix, risk_free_rate, rounding
        )
        return self._round(self._add_turnover(table, weights, current), rounding)

    @handle_errors
    def get_maximum_sharpe_weights(
        self,
        period: str = "daily",
        covariance: str = "sample",
        covariance_span: int = 180,
        expected_returns: str = "mean",
        expected_returns_span: int = 180,
        minimum_weight: float | dict[str, float] = 0.0,
        maximum_weight: float | dict[str, float] = 1.0,
        sector_bounds: dict[str, tuple[float, float]] | None = None,
        country_bounds: dict[str, tuple[float, float]] | None = None,
        net_exposure: float = 1.0,
        gross_exposure: float | None = None,
        current_weights: dict[str, float] | None = None,
        maximum_turnover: float | None = None,
        transaction_cost: float = 0.0,
        l2_regularization: float = 0.0,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
        *,
        look_through: bool = False,
    ) -> pd.DataFrame:
        """
        Calculate the weights of the maximum Sharpe ratio portfolio.

        The maximum Sharpe ratio portfolio is the fully invested portfolio with the highest expected return per unit
        of volatility above the risk free rate. It is the tangency portfolio, where a line from the risk free rate
        touches the efficient frontier.

        The weights maximize $$(w' * mu - r_f) / sqrt(w' * Sigma * w)$$ subject to the weights summing to one
        and lying between the minimum and maximum weight, with $$mu$$ the annualized expected
        returns, $$Sigma$$ the annualized covariance matrix and $$r_f$$ the risk free rate.

        An L2 regularization $$gamma$$ adds the penalty $$gamma * w' * w$$ to the variance in the denominator,
        $$(w' * mu - r_f) / sqrt(w' * (Sigma + gamma * I) * w)$$, which moves the portfolio towards equal weights.

        Read the weights as the mix that the expected returns make most efficient, so the ratio the result reports is an
        in-sample figure built from those expected returns, not a measured outcome. Compare the weights with the minimum
        variance portfolio, since the difference is what the expected returns add, and a difference that rests on a few
        assets with noisy estimates should not be trusted.

        For more information, see the following papers:

        - Tobin, J. (1958). "Liquidity Preference as Behavior Towards Risk." The Review of
          Economic Studies, 25(2), 65-86.
        - Sharpe, W.F. (1966). "Mutual Fund Performance." The Journal of Business, 39(1),
          119-138.
        - DeMiguel, V., Garlappi, L., Nogales, F. J. and Uppal, R. (2009). "A Generalized
          Approach to Portfolio Optimization: Improving Performance by Constraining
          Portfolio Norms." Management Science, 55(5), 798-812.
        - Hoerl, A. E. and Kennard, R. W. (1970). "Ridge Regression: Biased Estimation for
          Nonorthogonal Problems." Technometrics, 12(1), 55-67.

        Also known as: tangency portfolio, optimal risky portfolio, max Sharpe.

        Referenced against:
        - PyPortfolioOpt, EfficientFrontier.max_sharpe: https://pyportfolioopt.readthedocs.io/en/latest/MeanVariance.html#pypfopt.efficient_frontier.EfficientFrontier.max_sharpe
        - PyPortfolioOpt, objective_functions.L2_reg: https://pyportfolioopt.readthedocs.io/en/latest/MeanVariance.html#pypfopt.objective_functions.L2_reg
        - skfolio, MeanRisk (with transaction costs): https://skfolio.org/generated/skfolio.optimization.MeanRisk.html

        Args:
            period (str, optional): The frequency of the returns. Options are: "daily" (daily returns), "weekly"
                (weekly returns), "monthly" (monthly returns), "quarterly" (quarterly returns), "yearly" (yearly
                returns). Defaults to "daily".
            covariance (str, optional): The estimator of the covariance matrix. The shrinkage and denoised
                estimators stabilize the weights when there are many assets compared to the number of periods.
                Options are: "sample" (the sample covariance, ddof=1), "ledoit_wolf" (shrunk towards the scaled
                identity, Ledoit and Wolf, 2004), "ledoit_wolf_constant_correlation" (shrunk towards the average
                correlation, Ledoit and Wolf, 2004), "ledoit_wolf_single_factor" (shrunk towards the covariance that
                the benchmark as a single factor implies, Ledoit and Wolf, 2003), "oas" (Oracle Approximating
                Shrinkage, Chen et al., 2010), "shrunk" (a fixed 10% towards the scaled identity), "semicovariance"
                (the co-movement below a zero return, Estrada, 2008), "exponential" (exponentially weighted, recent
                periods weigh most, RiskMetrics), "denoised" (the eigenvalues of the correlation matrix that random
                returns could produce averaged, Laloux et al., 2000), "denoised_spectral" (those eigenvalues set to
                zero), "denoised_shrink" (the noise correlations shrunk towards their diagonal, López de Prado,
                2020), "gerber" (co-movements beyond half a standard deviation, Gerber et al., 2022), "factor" (the
                covariance of the Fama and French five factor model with OLS loadings, Fama and French, 1993),
                "minimum_covariance_determinant" (the reweighted covariance of the half of the periods with the
                smallest covariance determinant, robust to outliers, Rousseeuw and Van Driessen, 1999), "jlogo" (the
                sparse inverse covariance on the TMFG planar graph of the correlations, Barfuss et al., 2016),
                "geodesic" (10% towards the scaled identity along the geodesic of the positive definite matrices,
                Bhatia, 2007), "regime_adjusted_ew" (exponentially weighted with a half-life of 40 periods, rescaled
                by the recent realized against predicted risk, Paleologo, 2025), "nercome" (eigenvectors from one
                part of the periods and the variances along them from the other, averaged over random splits, Lam,
                2016), "ccc_garch" (the next-period covariance of GARCH(1, 1) volatilities with constant
                correlations, Bollerslev, 1990), "mm" (the robust MM-estimator, Maronna et al., 2019), "rocke"
                (Rocke's robust S-estimator, Maronna et al., 2019). Defaults to "sample".
            covariance_span (int, optional): The span in periods of the exponentially weighted covariance; the
                weight of a period halves after about span / 2.9 periods. Defaults to 180.
            expected_returns (str, optional): The estimator of the expected returns. Options are: "mean" (the
                historical average), "geometric" (the compounded average), "exponential" (the exponentially weighted
                average, recent periods weigh most), "exponential_geometric" (that average compounded over a year),
                "capm" (the returns the Capital Asset Pricing Model implies from each asset's beta to the benchmark,
                Sharpe, 1964), "bayes_stein" (the averages shrunk towards that of the minimum variance portfolio,
                Jorion, 1986), "james_stein" (the averages shrunk towards their grand mean, James and Stein, 1961),
                "bodnar_okhrin_parolya" (the averages and their grand mean combined with optimal weights, Bodnar,
                Okhrin and Parolya, 2019). Defaults to "mean".
            expected_returns_span (int, optional): The span in periods of the exponentially weighted expected
                returns. Defaults to 180.
            minimum_weight (float | dict[str, float], optional): The lowest weight of
                every asset, or per asset, e.g. {"AAPL": 0.05} (the others keep 0); a
                negative value allows short positions. Defaults to 0.
            maximum_weight (float | dict[str, float], optional): The highest weight of
                every asset, or per asset, e.g. {"AAPL": 0.3} (the others keep 1).
                Defaults to 1.
            sector_bounds (dict[str, tuple[float, float]] | None, optional): The minimum
                and maximum total weight per sector, e.g. {"Technology": (0, 0.4)}, with
                the sector of each asset from its company profile. Defaults to None.
            country_bounds (dict[str, tuple[float, float]] | None, optional): The minimum
                and maximum total weight per country, named in full or by its two-letter
                code, e.g. {"United States": (0, 0.6)}, with the country of each asset
                from its company profile. Defaults to None.
            net_exposure (float, optional): The sum of the weights: 1 for a fully invested
                portfolio, 0 for a market neutral one (which needs a negative
                minimum_weight). The rest, 1 minus the net exposure, is a Cash row at the
                risk free rate (negative when borrowed above one), which the Portfolio's
                Expected Return and Sharpe Ratio include. Defaults to 1.
            gross_exposure (float | None, optional): The highest sum of the absolute
                weights, which limits the leverage of a long-short portfolio, e.g. 1.6 for
                a 130/30 portfolio. Defaults to None, no limit.
            current_weights (dict[str, float] | None, optional): The weights held now,
                e.g. {"AAPL": 0.5, "MSFT": 0.5} (an asset left out is not held), which
                the turnover is measured from; they add a Turnover column, |w_i - w0_i|
                per asset and its sum for the portfolio. Defaults to None, which uses
                the latest weights of the Portfolio the Toolkit came from when a maximum
                turnover or transaction cost needs them.
            maximum_turnover (float | None, optional): The highest turnover
                Σ |w_i - w0_i| from the current weights, e.g. 0.2 to trade at most 10%
                of the portfolio each way. Defaults to None, no limit.
            transaction_cost (float, optional): The cost per unit of weight traded
                from the current weights, e.g. 0.001 for 10 basis points, subtracted once
                from the portfolio's annualized expected return. It adds a Transaction
                Cost column, the cost times |w_i - w0_i| per asset and their sum for the
                portfolio, whose Expected Return and Sharpe Ratio are after it. Defaults
                to 0.
            l2_regularization (float, optional): The weight γ of the L2 penalty γ w'w on
                the weights, in annualized variance units, which pulls the portfolio
                towards equal weights and spreads it over more assets, e.g. 0.05. It is
                PyPortfolioOpt's L2_reg gamma on an annualized covariance matrix; on a
                covariance matrix per period, that gamma is γ divided by the number of
                periods in a year. Defaults to 0, no penalty.
            include_benchmark (bool, optional): Whether to include the benchmark as an
                asset. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.
            look_through (bool, optional): Whether the sector and country bounds count
                a fund by what it holds, its sector or country weights as
                `get_look_through_exposure` shows them, instead of by its profile, which
                holds the sector of its manager and the country it is registered in. Passed
                by name. Defaults to False.

        Returns:
            pd.DataFrame: Per asset and for the portfolio, the Weight, Expected Return,
            Volatility, Sharpe Ratio and Risk Contribution. Returns and volatilities are
            annualized.

        Notes:
        - The expected returns are the noisiest input of the optimization, so with the
          historical averages the weights tend to concentrate in the assets that happened
          to do best. A maximum weight, the CAPM or shrunk (Bayes-Stein, James-Stein,
          Bodnar-Okhrin-Parolya) expected returns or the Black-Litterman returns temper
          that.
        - A transaction cost lowers the expected return of the portfolio by the cost
          times the turnover from the current weights, so the optimizer only trades when
          the gain in Sharpe ratio pays for it. The cost
          is taken once from an annualized return, which spreads it over a year of
          holding the portfolio. The Portfolio row shows the expected return and Sharpe
          ratio after the cost, the ones the optimizer maximized.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "JNJ", "XOM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.portfolio.get_maximum_sharpe_weights(maximum_weight=0.4)
        ```

        Which returns:

        |           |   Weight |   Expected Return |   Volatility |   Sharpe Ratio |   Risk Contribution |
        |:----------|---------:|------------------:|-------------:|---------------:|--------------------:|
        | AAPL      |   0.0293 |            0.1933 |       0.2786 |         0.5727 |              0.0287 |
        | MSFT      |   0.3129 |            0.2017 |       0.2572 |         0.6532 |              0.3207 |
        | JNJ       |   0.2578 |            0.0984 |       0.1673 |         0.3867 |              0.1137 |
        | XOM       |   0.4    |            0.291  |       0.2702 |         0.9522 |              0.5369 |
        | Portfolio |   1      |            0.2105 |       0.1568 |         1.1275 |              1      |
        """
        _, expected, covariance_matrix, risk_free_rate = self._get_inputs(
            period,
            include_benchmark,
            covariance,
            covariance_span,
            expected_returns,
            expected_returns_span,
        )
        current = self._get_current_weights(
            current_weights,
            covariance_matrix.index.tolist(),
            maximum_turnover is not None or transaction_cost > 0,
        )
        weights = optimization_model.get_maximum_sharpe_weights(
            expected,
            covariance_matrix,
            risk_free_rate,
            **self._get_constraints(
                covariance_matrix.index.tolist(),
                minimum_weight,
                maximum_weight,
                sector_bounds,
                country_bounds,
                look_through,
            ),
            net_exposure=net_exposure,
            gross_exposure=gross_exposure,
            current_weights=current,
            maximum_turnover=maximum_turnover,
            l2_regularization=l2_regularization,
            transaction_cost=transaction_cost,
        )
        return self._weights_table(
            weights,
            expected,
            covariance_matrix,
            risk_free_rate,
            rounding,
            current,
            transaction_cost,
        )

    @handle_errors
    def get_mean_variance_weights(
        self,
        target_return: float | None = None,
        risk_aversion: float = 2.5,
        period: str = "daily",
        covariance: str = "sample",
        covariance_span: int = 180,
        expected_returns: str = "mean",
        expected_returns_span: int = 180,
        minimum_weight: float | dict[str, float] = 0.0,
        maximum_weight: float | dict[str, float] = 1.0,
        sector_bounds: dict[str, tuple[float, float]] | None = None,
        country_bounds: dict[str, tuple[float, float]] | None = None,
        net_exposure: float = 1.0,
        gross_exposure: float | None = None,
        current_weights: dict[str, float] | None = None,
        maximum_turnover: float | None = None,
        transaction_cost: float = 0.0,
        target_volatility: float | None = None,
        l2_regularization: float = 0.0,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
        *,
        look_through: bool = False,
    ) -> pd.DataFrame:
        """
        Calculate the weights of a mean-variance efficient portfolio.

        A mean-variance efficient portfolio is one that no other portfolio beats on both expected return and
        volatility (Markowitz, 1952). With a target return, it is the portfolio with the lowest volatility that
        expects at least that return. With a target volatility σ*, it is the portfolio with the highest expected return whose
        annualized volatility is at most σ*: max w'μ subject to w'Σw ≤ σ*². Without either, it is the portfolio that
        maximizes the investor's utility, the expected return minus half the risk aversion times the variance: w'μ -
        (λ/2) w'Σw.

        An L2 regularization γ adds the penalty γ w'w, which moves the portfolio towards
        equal weights: with a target return the weights minimize w'(Σ + γI)w, the utility
        becomes w'μ - (λ/2) w'Σw - γ w'w and with a target volatility the weights
        maximize w'μ - γ w'w, with the volatility limit still on w'Σw.

        Above the minimum variance portfolio, a higher target return or a lower risk aversion gives a portfolio with
        more volatility, so the weights trace the frontier as the setting moves. Read a single set of weights against
        the return and volatility it reports rather than against another method's weights, because a different setting
        puts the same method at a different point of the frontier.

        For more information, see the following papers:

        - Markowitz, H. (1952). "Portfolio Selection." The Journal of Finance, 7(1), 77-91.
        - Merton, R. C. (1972). "An Analytic Derivation of the Efficient Portfolio
          Frontier." Journal of Financial and Quantitative Analysis, 7(4), 1851-1872.
        - DeMiguel, V., Garlappi, L., Nogales, F. J. and Uppal, R. (2009). "A Generalized
          Approach to Portfolio Optimization: Improving Performance by Constraining
          Portfolio Norms." Management Science, 55(5), 798-812.
        - Hoerl, A. E. and Kennard, R. W. (1970). "Ridge Regression: Biased Estimation for
          Nonorthogonal Problems." Technometrics, 12(1), 55-67.

        Also known as: Markowitz portfolio, efficient portfolio, quadratic utility
        portfolio.

        Referenced against:
        - PyPortfolioOpt, EfficientFrontier.efficient_return (target return): https://pyportfolioopt.readthedocs.io/en/latest/MeanVariance.html#pypfopt.efficient_frontier.EfficientFrontier.efficient_return
        - PyPortfolioOpt, EfficientFrontier.efficient_risk (target volatility): https://pyportfolioopt.readthedocs.io/en/latest/MeanVariance.html#pypfopt.efficient_frontier.EfficientFrontier.efficient_risk
        - PyPortfolioOpt, EfficientFrontier.max_quadratic_utility (risk aversion): https://pyportfolioopt.readthedocs.io/en/latest/MeanVariance.html#pypfopt.efficient_frontier.EfficientFrontier.max_quadratic_utility
        - PyPortfolioOpt, objective_functions.L2_reg: https://pyportfolioopt.readthedocs.io/en/latest/MeanVariance.html#pypfopt.objective_functions.L2_reg

        Args:
            target_return (float | None, optional): The annualized return the portfolio must
                at least expect, e.g. 0.12 for 12%, with the cash of a net exposure other than one
                at the risk free rate. Defaults to None, which uses the target
                volatility or the risk aversion.
            risk_aversion (float, optional): The investor's risk aversion λ; higher values
                give less risky portfolios. Not used with a target return or target
                volatility. Defaults to 2.5.
            period (str, optional): The frequency of the returns. Options are: "daily" (daily returns), "weekly"
                (weekly returns), "monthly" (monthly returns), "quarterly" (quarterly returns), "yearly" (yearly
                returns). Defaults to "daily".
            covariance (str, optional): The estimator of the covariance matrix. The shrinkage and denoised
                estimators stabilize the weights when there are many assets compared to the number of periods.
                Options are: "sample" (the sample covariance, ddof=1), "ledoit_wolf" (shrunk towards the scaled
                identity, Ledoit and Wolf, 2004), "ledoit_wolf_constant_correlation" (shrunk towards the average
                correlation, Ledoit and Wolf, 2004), "ledoit_wolf_single_factor" (shrunk towards the covariance that
                the benchmark as a single factor implies, Ledoit and Wolf, 2003), "oas" (Oracle Approximating
                Shrinkage, Chen et al., 2010), "shrunk" (a fixed 10% towards the scaled identity), "semicovariance"
                (the co-movement below a zero return, Estrada, 2008), "exponential" (exponentially weighted, recent
                periods weigh most, RiskMetrics), "denoised" (the eigenvalues of the correlation matrix that random
                returns could produce averaged, Laloux et al., 2000), "denoised_spectral" (those eigenvalues set to
                zero), "denoised_shrink" (the noise correlations shrunk towards their diagonal, López de Prado,
                2020), "gerber" (co-movements beyond half a standard deviation, Gerber et al., 2022), "factor" (the
                covariance of the Fama and French five factor model with OLS loadings, Fama and French, 1993),
                "minimum_covariance_determinant" (the reweighted covariance of the half of the periods with the
                smallest covariance determinant, robust to outliers, Rousseeuw and Van Driessen, 1999), "jlogo" (the
                sparse inverse covariance on the TMFG planar graph of the correlations, Barfuss et al., 2016),
                "geodesic" (10% towards the scaled identity along the geodesic of the positive definite matrices,
                Bhatia, 2007), "regime_adjusted_ew" (exponentially weighted with a half-life of 40 periods, rescaled
                by the recent realized against predicted risk, Paleologo, 2025), "nercome" (eigenvectors from one
                part of the periods and the variances along them from the other, averaged over random splits, Lam,
                2016), "ccc_garch" (the next-period covariance of GARCH(1, 1) volatilities with constant
                correlations, Bollerslev, 1990), "mm" (the robust MM-estimator, Maronna et al., 2019), "rocke"
                (Rocke's robust S-estimator, Maronna et al., 2019). Defaults to "sample".
            covariance_span (int, optional): The span in periods of the exponentially weighted covariance; the
                weight of a period halves after about span / 2.9 periods. Defaults to 180.
            expected_returns (str, optional): The estimator of the expected returns. Options are: "mean" (the
                historical average), "geometric" (the compounded average), "exponential" (the exponentially weighted
                average, recent periods weigh most), "exponential_geometric" (that average compounded over a year),
                "capm" (the returns the Capital Asset Pricing Model implies from each asset's beta to the benchmark,
                Sharpe, 1964), "bayes_stein" (the averages shrunk towards that of the minimum variance portfolio,
                Jorion, 1986), "james_stein" (the averages shrunk towards their grand mean, James and Stein, 1961),
                "bodnar_okhrin_parolya" (the averages and their grand mean combined with optimal weights, Bodnar,
                Okhrin and Parolya, 2019). Defaults to "mean".
            expected_returns_span (int, optional): The span in periods of the exponentially weighted expected
                returns. Defaults to 180.
            minimum_weight (float | dict[str, float], optional): The lowest weight of
                every asset, or per asset, e.g. {"AAPL": 0.05} (the others keep 0); a
                negative value allows short positions. Defaults to 0.
            maximum_weight (float | dict[str, float], optional): The highest weight of
                every asset, or per asset, e.g. {"AAPL": 0.3} (the others keep 1).
                Defaults to 1.
            sector_bounds (dict[str, tuple[float, float]] | None, optional): The minimum
                and maximum total weight per sector, e.g. {"Technology": (0, 0.4)}, with
                the sector of each asset from its company profile. Defaults to None.
            country_bounds (dict[str, tuple[float, float]] | None, optional): The minimum
                and maximum total weight per country, named in full or by its two-letter
                code, e.g. {"United States": (0, 0.6)}, with the country of each asset
                from its company profile. Defaults to None.
            net_exposure (float, optional): The sum of the weights: 1 for a fully invested
                portfolio, 0 for a market neutral one (which needs a negative
                minimum_weight). The rest, 1 minus the net exposure, is a Cash row at the
                risk free rate (negative when borrowed above one), which the Portfolio's
                Expected Return and Sharpe Ratio include. Defaults to 1.
            gross_exposure (float | None, optional): The highest sum of the absolute
                weights, which limits the leverage of a long-short portfolio, e.g. 1.6 for
                a 130/30 portfolio. Defaults to None, no limit.
            current_weights (dict[str, float] | None, optional): The weights held now,
                e.g. {"AAPL": 0.5, "MSFT": 0.5} (an asset left out is not held), which
                the turnover is measured from; they add a Turnover column, |w_i - w0_i|
                per asset and its sum for the portfolio. Defaults to None, which uses
                the latest weights of the Portfolio the Toolkit came from when a maximum
                turnover or transaction cost needs them.
            maximum_turnover (float | None, optional): The highest turnover
                Σ |w_i - w0_i| from the current weights, e.g. 0.2 to trade at most 10%
                of the portfolio each way. Defaults to None, no limit.
            transaction_cost (float, optional): The cost per unit of weight traded
                from the current weights, e.g. 0.001 for 10 basis points, subtracted once
                from the portfolio's annualized expected return. It adds a Transaction
                Cost column, the cost times |w_i - w0_i| per asset and their sum for the
                portfolio, whose Expected Return and Sharpe Ratio are after it. Defaults
                to 0.
            target_volatility (float | None, optional): The highest annualized volatility
                of the portfolio (the volatility per period times the square root of the
                number of periods in a year), e.g. 0.15 for 15%. Cannot be combined with
                a target return. Defaults to None, which uses the target return or the
                risk aversion.
            l2_regularization (float, optional): The weight γ of the L2 penalty γ w'w on
                the weights, in annualized variance units, which pulls the portfolio
                towards equal weights and spreads it over more assets, e.g. 0.05. It is
                PyPortfolioOpt's L2_reg gamma on an annualized covariance matrix; on a
                covariance matrix per period, that gamma is γ divided by the number of
                periods in a year. Defaults to 0, no penalty.
            include_benchmark (bool, optional): Whether to include the benchmark as an
                asset. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.
            look_through (bool, optional): Whether the sector and country bounds count
                a fund by what it holds, its sector or country weights as
                `get_look_through_exposure` shows them, instead of by its profile, which
                holds the sector of its manager and the country it is registered in. Passed
                by name. Defaults to False.

        Returns:
            pd.DataFrame: Per asset and for the portfolio, the Weight, Expected Return,
            Volatility, Sharpe Ratio and Risk Contribution.

        Notes:
        - The target return is a lower bound on the expected return, as on the efficient
          frontier of Markowitz (1952) and Merton (1972): a target below the return of the
          minimum variance portfolio within the constraints gives that portfolio. A target
          above the highest return the assets can reach within the constraints raises an
          error that states that return.
        - A target volatility below that of the minimum variance portfolio within the
          constraints raises an error that states that volatility. Above the volatility
          of the highest return portfolio the target does not bind, and that portfolio
          is returned.
        - A target return and a target volatility together are refused: on the efficient
          frontier the one fixes the other.
        - The default risk aversion is 2.5.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "JNJ", "XOM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.portfolio.get_mean_variance_weights(
            target_return=0.3, minimum_weight=-0.5, gross_exposure=1.6
        )
        ```

        Which returns:

        |           |   Weight |   Expected Return |   Volatility |   Sharpe Ratio |   Risk Contribution |
        |:----------|---------:|------------------:|-------------:|---------------:|--------------------:|
        | AAPL      |   0.0057 |            0.1932 |       0.2786 |         0.5725 |              0.0027 |
        | MSFT      |   0.4234 |            0.2017 |       0.2571 |         0.6534 |              0.2149 |
        | JNJ       |  -0.2459 |            0.0987 |       0.1673 |         0.3884 |              0.0022 |
        | XOM       |   0.8168 |            0.2911 |       0.2702 |         0.9524 |              0.7803 |
        | Portfolio |   1      |            0.3    |       0.2521 |         1.0561 |              1      |
        """
        _, expected, covariance_matrix, risk_free_rate = self._get_inputs(
            period,
            include_benchmark,
            covariance,
            covariance_span,
            expected_returns,
            expected_returns_span,
        )
        current = self._get_current_weights(
            current_weights,
            covariance_matrix.index.tolist(),
            maximum_turnover is not None or transaction_cost > 0,
        )
        weights = optimization_model.get_mean_variance_weights(
            expected,
            covariance_matrix,
            (
                target_return - (1 - net_exposure) * risk_free_rate
                if target_return is not None
                else None
            ),
            risk_aversion,
            **self._get_constraints(
                covariance_matrix.index.tolist(),
                minimum_weight,
                maximum_weight,
                sector_bounds,
                country_bounds,
                look_through,
            ),
            net_exposure=net_exposure,
            gross_exposure=gross_exposure,
            current_weights=current,
            maximum_turnover=maximum_turnover,
            l2_regularization=l2_regularization,
            transaction_cost=transaction_cost,
            target_volatility=target_volatility,
        )
        return self._weights_table(
            weights,
            expected,
            covariance_matrix,
            risk_free_rate,
            rounding,
            current,
            transaction_cost,
        )

    @handle_errors
    def get_efficient_frontier(
        self,
        points: int = 20,
        period: str = "daily",
        covariance: str = "sample",
        covariance_span: int = 180,
        expected_returns: str = "mean",
        expected_returns_span: int = 180,
        minimum_weight: float | dict[str, float] = 0.0,
        maximum_weight: float | dict[str, float] = 1.0,
        sector_bounds: dict[str, tuple[float, float]] | None = None,
        country_bounds: dict[str, tuple[float, float]] | None = None,
        net_exposure: float = 1.0,
        gross_exposure: float | None = None,
        current_weights: dict[str, float] | None = None,
        maximum_turnover: float | None = None,
        l2_regularization: float = 0.0,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
        *,
        look_through: bool = False,
    ) -> pd.DataFrame:
        """
        Calculate the efficient frontier: the portfolios with the lowest volatility for every level of expected
        return, and their weights.

        The efficient frontier of Markowitz (1952) is the set of portfolios with the lowest volatility for each level of
        expected return, from the minimum variance portfolio up to the highest return the weight bounds allow. Every
        portfolio below the frontier takes more risk than needed for its return. It answers what the best attainable
        trade-off between risk and return is for a set of assets, and how far a given portfolio is from it.

        The formula for each portfolio on the efficient frontier minimizes the variance for a target return:

        - Portfolio Variance = w^T * Sigma * w
        - w^T * mu = Target Return
        - sum(i=1..N, w_i) = 1

        Where w are the weights of the N assets, $$Sigma$$ their covariance matrix and $$mu$$ their expected returns, both
        from the chosen estimators and annualized, and the Target Return runs in evenly spaced steps (20 by default) from
        the return of the minimum variance portfolio to the highest attainable one. Weight bounds, sector and country
        bounds, net and gross exposure and a maximum turnover from the current weights constrain every portfolio. The
        table shows each portfolio's expected return, volatility, Sharpe ratio and weights. Merton (1972) derives the
        unconstrained frontier in closed form; with bounds it is found numerically.

        An L2 regularization gamma moves every portfolio towards equal weights, while the volatility shown stays the
        square root of the variance above. The formula for the regularized objective is as follows:

        - Objective = w^T * (Sigma + gamma * I) * w

        Where I is the identity matrix. DeMiguel, Garlappi, Nogales and Uppal (2009) show that constraining the norm of
        the weights this way, a ridge penalty in the sense of Hoerl and Kennard (1970), improves the out-of-sample
        performance of optimized portfolios.

        Read the frontier from left to right: each step up in return costs more volatility than the one before, and the
        portfolio with the highest Sharpe ratio is the tangency portfolio, the one to combine with cash. A current
        portfolio that lies well below the frontier can reach the same return with less risk. The frontier is only as
        good as its inputs: Michaud (1989) calls mean-variance optimizers estimation-error maximizers, as they put the
        largest weights on the assets whose expected returns are most overestimated, so a frontier from historical means
        looks far better on paper than it turns out. Small changes in expected returns move the weights a lot, which
        shrinkage covariance estimators, expected return estimators, weight bounds and the L2 regularization dampen. The
        mean-risk weights, the Black-Litterman weights and the risk parity weights of the same module are alternatives
        that lean less on expected returns.

        For more information, see the following papers:

        - Markowitz, H. (1952). "Portfolio Selection." The Journal of Finance, 7(1), 77-91.
        - Merton, R.C. (1972). "An Analytic Derivation of the Efficient Portfolio Frontier." The Journal of Financial
          and Quantitative Analysis, 7(4), 1851-1872.
          https://doi.org/10.2307/2329621
        - Michaud, R.O. (1989). "The Markowitz Optimization Enigma: Is 'Optimized' Optimal?" Financial Analysts Journal,
          45(1), 31-42.
          https://doi.org/10.2469/faj.v45.n1.31
        - DeMiguel, V., Garlappi, L., Nogales, F. J. and Uppal, R. (2009). "A Generalized Approach to Portfolio
          Optimization: Improving Performance by Constraining Portfolio Norms." Management Science, 55(5), 798-812.
        - Hoerl, A. E. and Kennard, R. W. (1970). "Ridge Regression: Biased Estimation for Nonorthogonal Problems."
          Technometrics, 12(1), 55-67.

        Also known as: Markowitz frontier, mean-variance frontier, risk-return frontier.

        Referenced against:
        - PyPortfolioOpt, objective_functions.L2_reg: https://pyportfolioopt.readthedocs.io/en/latest/MeanVariance.html#pypfopt.objective_functions.L2_reg

        Args:
            points (int, optional): The number of portfolios on the frontier. Defaults to 20.
            period (str, optional): The frequency of the returns. Options are: "daily" (daily returns), "weekly"
                (weekly returns), "monthly" (monthly returns), "quarterly" (quarterly returns), "yearly" (yearly
                returns). Defaults to "daily".
            covariance (str, optional): The estimator of the covariance matrix. The shrinkage and denoised
                estimators stabilize the weights when there are many assets compared to the number of periods.
                Options are: "sample" (the sample covariance, ddof=1), "ledoit_wolf" (shrunk towards the scaled
                identity, Ledoit and Wolf, 2004), "ledoit_wolf_constant_correlation" (shrunk towards the average
                correlation, Ledoit and Wolf, 2004), "ledoit_wolf_single_factor" (shrunk towards the covariance that
                the benchmark as a single factor implies, Ledoit and Wolf, 2003), "oas" (Oracle Approximating
                Shrinkage, Chen et al., 2010), "shrunk" (a fixed 10% towards the scaled identity), "semicovariance"
                (the co-movement below a zero return, Estrada, 2008), "exponential" (exponentially weighted, recent
                periods weigh most, RiskMetrics), "denoised" (the eigenvalues of the correlation matrix that random
                returns could produce averaged, Laloux et al., 2000), "denoised_spectral" (those eigenvalues set to
                zero), "denoised_shrink" (the noise correlations shrunk towards their diagonal, López de Prado,
                2020), "gerber" (co-movements beyond half a standard deviation, Gerber et al., 2022), "factor" (the
                covariance of the Fama and French five factor model with OLS loadings, Fama and French, 1993),
                "minimum_covariance_determinant" (the reweighted covariance of the half of the periods with the
                smallest covariance determinant, robust to outliers, Rousseeuw and Van Driessen, 1999), "jlogo" (the
                sparse inverse covariance on the TMFG planar graph of the correlations, Barfuss et al., 2016),
                "geodesic" (10% towards the scaled identity along the geodesic of the positive definite matrices,
                Bhatia, 2007), "regime_adjusted_ew" (exponentially weighted with a half-life of 40 periods, rescaled
                by the recent realized against predicted risk, Paleologo, 2025), "nercome" (eigenvectors from one
                part of the periods and the variances along them from the other, averaged over random splits, Lam,
                2016), "ccc_garch" (the next-period covariance of GARCH(1, 1) volatilities with constant
                correlations, Bollerslev, 1990), "mm" (the robust MM-estimator, Maronna et al., 2019), "rocke"
                (Rocke's robust S-estimator, Maronna et al., 2019). Defaults to "sample".
            covariance_span (int, optional): The span in periods of the exponentially weighted covariance; the
                weight of a period halves after about span / 2.9 periods. Defaults to 180.
            expected_returns (str, optional): The estimator of the expected returns. Options are: "mean" (the
                historical average), "geometric" (the compounded average), "exponential" (the exponentially weighted
                average, recent periods weigh most), "exponential_geometric" (that average compounded over a year),
                "capm" (the returns the Capital Asset Pricing Model implies from each asset's beta to the benchmark,
                Sharpe, 1964), "bayes_stein" (the averages shrunk towards that of the minimum variance portfolio,
                Jorion, 1986), "james_stein" (the averages shrunk towards their grand mean, James and Stein, 1961),
                "bodnar_okhrin_parolya" (the averages and their grand mean combined with optimal weights, Bodnar,
                Okhrin and Parolya, 2019). Defaults to "mean".
            expected_returns_span (int, optional): The span in periods of the exponentially weighted expected
                returns. Defaults to 180.
            minimum_weight (float | dict[str, float], optional): The lowest weight of
                every asset, or per asset, e.g. {"AAPL": 0.05} (the others keep 0); a
                negative value allows short positions. Defaults to 0.
            maximum_weight (float | dict[str, float], optional): The highest weight of
                every asset, or per asset, e.g. {"AAPL": 0.3} (the others keep 1).
                Defaults to 1.
            sector_bounds (dict[str, tuple[float, float]] | None, optional): The minimum
                and maximum total weight per sector, e.g. {"Technology": (0, 0.4)}, with
                the sector of each asset from its company profile. Defaults to None.
            country_bounds (dict[str, tuple[float, float]] | None, optional): The minimum
                and maximum total weight per country, named in full or by its two-letter
                code, e.g. {"United States": (0, 0.6)}, with the country of each asset
                from its company profile. Defaults to None.
            net_exposure (float, optional): The sum of the weights: 1 for a fully invested
                portfolio, 0 for a market neutral one (which needs a negative
                minimum_weight). At 0 the portfolio with the lowest variance holds nothing,
                so the first portfolio of the frontier has all weights 0 and no Sharpe ratio
                (NaN). The rest, 1 minus the net exposure, earns the risk free rate
                (borrowed at it above one) in the Expected Return and Sharpe Ratio. Defaults
                to 1.
            gross_exposure (float | None, optional): The highest sum of the absolute
                weights, which limits the leverage of a long-short portfolio, e.g. 1.6 for
                a 130/30 portfolio. Defaults to None, no limit.
            current_weights (dict[str, float] | None, optional): The weights held now,
                e.g. {"AAPL": 0.5, "MSFT": 0.5} (an asset left out is not held), which
                the turnover is measured from; they add a Turnover column, |w_i - w0_i|
                per asset and its sum for the portfolio. Defaults to None, which uses
                the latest weights of the Portfolio the Toolkit came from when a maximum
                turnover or transaction cost needs them.
            maximum_turnover (float | None, optional): The highest turnover
                Σ |w_i - w0_i| from the current weights, e.g. 0.2 to trade at most 10%
                of the portfolio each way. Defaults to None, no limit.
            l2_regularization (float, optional): The weight γ of the L2 penalty γ w'w on
                the weights, in annualized variance units, which pulls the portfolio
                towards equal weights and spreads it over more assets, e.g. 0.05. It is
                PyPortfolioOpt's L2_reg gamma on an annualized covariance matrix; on a
                covariance matrix per period, that gamma is γ divided by the number of
                periods in a year. Defaults to 0, no penalty.
            include_benchmark (bool, optional): Whether to include the benchmark as an
                asset. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.
            look_through (bool, optional): Whether the sector and country bounds count
                a fund by what it holds, its sector or country weights as
                `get_look_through_exposure` shows them, instead of by its profile, which
                holds the sector of its manager and the country it is registered in. Passed
                by name. Defaults to False.

        Returns:
            pd.DataFrame: Per portfolio on the frontier (numbered from the lowest risk), its
            annualized Expected Return, Volatility and Sharpe Ratio and the weight per asset.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "JNJ", "XOM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.portfolio.get_efficient_frontier(points=5)
        ```

        Which returns:

        |   Portfolio |   Expected Return |   Volatility |   Sharpe Ratio |   AAPL |   MSFT |    JNJ |    XOM |
        |------------:|------------------:|-------------:|---------------:|-------:|-------:|-------:|-------:|
        |           1 |            0.1575 |       0.135  |         0.9166 | 0.0212 | 0.2166 | 0.5821 | 0.1801 |
        |           2 |            0.1909 |       0.1439 |         1.0917 | 0.0178 | 0.265  | 0.388  | 0.3292 |
        |           3 |            0.2243 |       0.1679 |         1.1349 | 0.0145 | 0.3133 | 0.194  | 0.4782 |
        |           4 |            0.2576 |       0.2016 |         1.111  | 0.0111 | 0.3616 | 0      | 0.6274 |
        |           5 |            0.291  |       0.2702 |         0.9522 | 0      | 0      | 0      | 1      |
        """
        _, expected, covariance_matrix, risk_free_rate = self._get_inputs(
            period,
            include_benchmark,
            covariance,
            covariance_span,
            expected_returns,
            expected_returns_span,
        )
        current = self._get_current_weights(
            current_weights,
            covariance_matrix.index.tolist(),
            maximum_turnover is not None,
        )
        frontier = optimization_model.get_efficient_frontier(
            expected,
            covariance_matrix,
            risk_free_rate,
            points,
            **self._get_constraints(
                covariance_matrix.index.tolist(),
                minimum_weight,
                maximum_weight,
                sector_bounds,
                country_bounds,
                look_through,
            ),
            net_exposure=net_exposure,
            gross_exposure=gross_exposure,
            current_weights=current,
            maximum_turnover=maximum_turnover,
            l2_regularization=l2_regularization,
        )
        return self._round(frontier, rounding)

    @handle_errors
    def get_risk_parity_weights(
        self,
        risk_budget: dict[str, float] | None = None,
        period: str = "daily",
        covariance: str = "sample",
        covariance_span: int = 180,
        minimum_weight: float | dict[str, float] = 0.0,
        maximum_weight: float | dict[str, float] = 1.0,
        sector_bounds: dict[str, tuple[float, float]] | None = None,
        country_bounds: dict[str, tuple[float, float]] | None = None,
        risk_measure: str = "volatility",
        alpha: float = 0.05,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
        *,
        look_through: bool = False,
    ) -> pd.DataFrame:
        """
        Calculate the risk parity weights: the portfolio in which every asset contributes the
        same share of the volatility, or the share set by a risk budget.

        Risk parity is the portfolio in which every asset contributes the same share of the risk, or the share set by
        a risk budget. Volatile assets get smaller weights, and correlated assets share their risk budget, so no
        single asset dominates the portfolio's risk. Risk parity needs no expected returns, which are the inputs
        mean-variance analysis is most sensitive to, and spreads the risk where an equally weighted portfolio spreads
        the capital (Maillard, Roncalli and Teïletche, 2010). The risk contribution of an asset is its weight times
        the derivative of the risk measure by that weight; for the measures here, which double when every weight
        doubles, the contributions add up to the risk of the portfolio, and risk parity sets each to its budget, an
        equal share by default. For a risk measure other than the volatility, the weights are those of the y that
        minimizes the measure subject to a logarithmic barrier on the budgets, scaled to sum to one (Roncalli, 2013),
        which makes the problem convex.

        The Volatility Risk Parity gives every asset the same share, or its budgeted share, of the volatility of the
        portfolio from the covariance estimate. It is the equal risk contribution portfolio of Maillard, Roncalli and
        Teiletche (2010), whose volatility lies between that of the minimum variance and that of the equally weighted
        portfolio.

        The formula for the Volatility Risk Parity sets the risk contribution $$RC_i$$ of every asset, with $$w_i$$ its
        weight, $$Sigma$$ the annualized covariance matrix and $$sigma_p$$ the volatility of the portfolio of the N
        assets, to its budget $$b_i$$ times $$sigma_p$$:

        - sigma_p = sqrt(sum(i=1..N, sum(j=1..N, w_i * w_j * Sigma_{i,j})))
        - RC_i = w_i * sum(j=1..N, Sigma_{i,j} * w_j) / sigma_p
        - RC_i = b_i * sigma_p

        Spinu (2013) showed that the weights follow from the y that minimizes a convex function F, scaled to sum to
        one:

        - F(y) = sum(i=1..N, sum(j=1..N, y_i * y_j * Sigma_{i,j})) / 2 - sum(i=1..N, b_i * ln(y_i))
        - w_i = y_i / sum(j=1..N, y_j)

        With equal correlations, the weights are proportional to the inverse volatilities; otherwise assets that
        correlate with the rest get less.

        The Mean Absolute Deviation Risk Parity gives every asset the same share, or its budgeted share, of the mean
        absolute deviation of the portfolio returns from their mean (Konno and Yamazaki, 1991).

        The formula for the Mean Absolute Deviation Risk Parity starts from the return $$X_t$$ of the portfolio in each of
        the T periods, with $$w_i$$ the weight and $$r_{i,t}$$ the return of asset i of the N assets, and $$mu_p$$ their
        average, and sets the risk contribution $$RC_i$$ of every asset, its weight times the derivative of MAD by that
        weight, to its budget $$b_i$$ times MAD:

        - X_t = sum(i=1..N, w_i * r_{i,t})
        - MAD = sum(t=1..T, abs(X_t - mu_p)) / T
        - RC_i = b_i * MAD

        Deviations count in proportion to their size, so the weights depend less on a few extreme periods than those
        of the Volatility Risk Parity.

        The Semideviation Risk Parity gives every asset the same share, or its budgeted share, of the downside
        deviation of the portfolio below a return of zero (Sortino and Price, 1994), so only the periods in which the
        portfolio loses count.

        The formula for the Semideviation Risk Parity starts from the return $$X_t$$ of the portfolio in each of the T
        periods, with $$w_i$$ the weight and $$r_{i,t}$$ the return of asset i of the N assets, and sets the risk
        contribution $$RC_i$$ of every asset, its weight times the derivative of SD by that weight, to its budget $$b_i$$
        times SD:

        - X_t = sum(i=1..N, w_i * r_{i,t})
        - SD = sqrt(sum(t=1..T, min(X_t, 0)^2) / T)
        - RC_i = b_i * SD

        Assets that lose when the portfolio loses get smaller weights, while upside swings do not count against an
        asset.

        The Lower Partial Moment Risk Parity gives every asset the same share, or its budgeted share, of the first
        lower partial moment of the portfolio below a return of zero, its average shortfall (Bawa, 1975).

        The formula for the Lower Partial Moment Risk Parity starts from the return $$X_t$$ of the portfolio in each of
        the T periods, with $$w_i$$ the weight and $$r_{i,t}$$ the return of asset i of the N assets, and sets the risk
        contribution $$RC_i$$ of every asset, its weight times the derivative of LPM by that weight, to its budget $$b_i$$
        times LPM:

        - X_t = sum(i=1..N, w_i * r_{i,t})
        - LPM = sum(t=1..T, max(-X_t, 0)) / T
        - RC_i = b_i * LPM

        Shortfalls count in proportion to their size, so deep losses weigh less than in the Semideviation Risk Parity.

        The Gini Mean Difference Risk Parity gives every asset the same share, or its budgeted share, of the Gini mean
        difference of the portfolio, the average absolute difference between its returns in two periods (Yitzhaki,
        1982).

        The formula for the Gini Mean Difference Risk Parity starts from the return $$X_t$$ of the portfolio in each of
        the T periods, with $$w_i$$ the weight and $$r_{i,t}$$ the return of asset i of the N assets, and sets the risk
        contribution $$RC_i$$ of every asset, its weight times the derivative of GMD by that weight, to its budget $$b_i$$
        times GMD:

        - X_t = sum(i=1..N, w_i * r_{i,t})
        - GMD = sum(s=1..T, sum(t=1..T, abs(X_s - X_t))) / (T * (T - 1))
        - RC_i = b_i * GMD

        It spreads the dispersion of the returns like the Volatility Risk Parity, with absolute rather than squared
        differences.

        The Tail Gini Risk Parity gives every asset the same share, or its budgeted share, of the Tail Gini of the
        portfolio, a loss measure of the worst $$alpha$$ share of the returns that also counts how far the losses within
        that tail spread out (Furman, Wang and Zitikis, 2017; Cajas, 2021).

        The formula for the Tail Gini Risk Parity starts from the Conditional Value at Risk $$CVaR(alpha_j)$$ of the
        portfolio returns $$X_t$$, the sum of the weights $$w_i$$ times the returns $$r_{i,t}$$ of the N assets, at
        $$m = 100$$ tail probabilities $$alpha_1$$ to $$alpha_m = alpha$$ spaced evenly from 0.0001, weighed with the
        coefficients $$c_j$$, the middle one for every j from 2 to $$m - 1$$, and sets the risk contribution $$RC_i$$ of
        every asset, its weight times the
        derivative of TG by that weight, to its budget $$b_i$$ times TG:

        - X_t = sum(i=1..N, w_i * r_{i,t})
        - TG = sum(j=1..m, c_j * CVaR(alpha_j))
        - c_1 = alpha_2 * alpha_1 / alpha^2
        - c_j = (alpha_{j+1} - alpha_{j-1}) * alpha_j / alpha^2
        - c_m = (alpha_m - alpha_{m-1}) / alpha
        - RC_i = b_i * TG

        The assets behind the very worst periods of the portfolio get the smallest weights.

        The Conditional Value at Risk Range Parity gives every asset the same share, or its budgeted share, of the
        Conditional Value at Risk of the losses plus that of the gains of the portfolio, the width of both tails of
        its returns (Cajas, 2021).

        The formula for the Conditional Value at Risk Range Parity starts from the return $$X_t$$ of the portfolio in each
        of the T periods, with $$w_i$$ the weight and $$r_{i,t}$$ the return of asset i of the N assets, and the tail
        probabilities $$p_t$$ of the lowest returns and $$q_t$$ of the highest: $$1 / (alpha * T)$$ for each of the
        $$floor(alpha * T)$$ returns furthest in the tail, what is left of a total of 1 for the next one and zero for the
        others, with $$alpha$$ the tail probability. It sets the risk contribution $$RC_i$$ of every asset, its weight
        times the derivative of the range by that weight, to its budget $$b_i$$ times the range:

        - X_t = sum(i=1..N, w_i * r_{i,t})
        - CVaR Range = sum(t=1..T, q_t * X_t) - sum(t=1..T, p_t * X_t)
        - RC_i = b_i * CVaR Range

        Extreme gains count against an asset as much as extreme losses.

        The Tail Gini Range Risk Parity gives every asset the same share, or its budgeted share, of the Tail Gini of
        the losses plus that of the gains of the portfolio, the width of both tails with the most extreme returns
        weighing most (Cajas, 2021).

        The formula for the Tail Gini Range Risk Parity starts from the portfolio returns $$X_t$$, the sum of the weights
        $$w_i$$ times the returns $$r_{i,t}$$ of the N assets, and the Conditional Value at Risk of the returns and of the
        returns with the sign turned at $$m = 100$$ tail probabilities $$alpha_1$$ to $$alpha_m = alpha$$ spaced evenly
        from 0.0001, weighed with the coefficients $$c_j$$, the middle one for every j from 2 to $$m - 1$$, and sets the
        risk contribution
        $$RC_i$$ of every asset, its weight times the derivative of the range by that weight, to its budget $$b_i$$ times
        the range:

        - X_t = sum(i=1..N, w_i * r_{i,t})
        - TG Range = sum(j=1..m, c_j * (CVaR(X, alpha_j) + CVaR(-X, alpha_j)))
        - c_1 = alpha_2 * alpha_1 / alpha^2
        - c_j = (alpha_{j+1} - alpha_{j-1}) * alpha_j / alpha^2
        - c_m = (alpha_m - alpha_{m-1}) / alpha
        - RC_i = b_i * TG Range

        Like the Conditional Value at Risk Range Parity it counts both tails, with the most extreme returns weighing
        more.

        The Ulcer Index Risk Parity gives every asset the same share, or its budgeted share, of the Ulcer Index of the
        portfolio, the root mean square of the drawdowns of its uncompounded cumulative return (Martin and McCann,
        1989).

        The formula for the Ulcer Index Risk Parity starts from the uncompounded cumulative return $$Y_t$$ of the
        portfolio, with $$w_i$$ the weight and $$r_{i,s}$$ the return of asset i of the N assets in period s, and its
        drawdowns $$D_t$$ below the running peak $$P_t$$, the highest Y up to t and at least zero, and sets the risk
        contribution $$RC_i$$ of every asset, its weight times the derivative of UI by that weight, to its budget $$b_i$$
        times UI:

        - Y_t = sum(s=1..t, sum(i=1..N, w_i * r_{i,s}))
        - D_t = P_t - Y_t
        - UI = sqrt(sum(t=1..T, D_t^2) / T)
        - RC_i = b_i * UI

        The assets that keep the portfolio under water longest get the smallest weights.

        The Conditional Value at Risk Parity gives every asset the same share, or its budgeted share, of the expected
        shortfall of the portfolio, the average loss in its worst $$alpha$$ share of the periods (Rockafellar and Uryasev,
        2000).

        The formula for the Conditional Value at Risk Parity starts from the return $$X_t$$ of the portfolio in each of
        the T periods, with $$w_i$$ the weight and $$r_{i,t}$$ the return of asset i of the N assets, and the tail
        probabilities $$p_t$$: $$1 / (alpha * T)$$ for each of the $$floor(alpha * T)$$ lowest returns, what is left of a
        total of 1 for the next one and zero for the others, with $$alpha$$ the tail probability. It sets the risk
        contribution $$RC_i$$ of every asset, its weight times its average loss in the tail periods, to its budget $$b_i$$
        times the CVaR:

        - X_t = sum(i=1..N, w_i * r_{i,t})
        - CVaR = -sum(t=1..T, p_t * X_t)
        - RC_i = -w_i * sum(t=1..T, p_t * r_{i,t})
        - RC_i = b_i * CVaR

        Assets that fall together with the rest in the worst periods get smaller weights than the Volatility Risk
        Parity gives them; the tail rests on few periods, so the weights move more from one sample to the next.

        The Conditional Drawdown at Risk Parity gives every asset the same share, or its budgeted share, of the
        average of the deepest $$alpha$$ share of the drawdowns of the uncompounded cumulative return of the portfolio
        (Chekhlov, Uryasev and Zabarankin, 2005).

        The formula for the Conditional Drawdown at Risk Parity starts from the uncompounded cumulative return $$Y_t$$ of
        the portfolio, with $$w_i$$ the weight and $$r_{i,s}$$ the return of asset i of the N assets in period s, its
        drawdowns $$D_t$$ below the running peak $$P_t$$, the highest Y up to t and at least zero, and the tail
        probabilities $$p_t$$: $$1 / (alpha * T)$$ for each of the $$floor(alpha * T)$$ deepest drawdowns, what is left of
        a total of 1 for the next one and zero for the others, with $$alpha$$ the tail probability. It sets the risk
        contribution $$RC_i$$ of every asset, its weight times the derivative of CDaR by that weight, to its budget
        $$b_i$$ times CDaR:

        - Y_t = sum(s=1..t, sum(i=1..N, w_i * r_{i,s}))
        - D_t = P_t - Y_t
        - CDaR = sum(t=1..T, p_t * D_t)
        - RC_i = b_i * CDaR

        The assets that drove the deepest falls of the portfolio get the smallest weights; the deepest drawdowns often
        belong to one episode, so the weights rest on few independent observations.

        For more information, see the following papers:

        - Volatility Risk Parity: Maillard, S., Roncalli, T. and Teïletche, J. (2010). "The Properties of Equally
          Weighted Risk Contribution Portfolios." The Journal of Portfolio Management, 36(4), 60-70.
        - Volatility Risk Parity: Spinu, F. (2013). "An Algorithm for Computing Risk Parity Weights." SSRN Working
          Paper.
        - Volatility Risk Parity: Richard, J.-C. and Roncalli, T. (2019). "Constrained Risk Budgeting Portfolios:
          Theory, Algorithms, Applications & Puzzles." arXiv:1902.05710.
        - Mean Absolute Deviation Risk Parity, Semideviation Risk Parity, Lower Partial Moment Risk Parity, Gini Mean
          Difference Risk Parity, Tail Gini Risk Parity, Conditional Value at Risk Range Parity, Tail Gini Range Risk
          Parity, Ulcer Index Risk Parity, Conditional Value at Risk Parity, Conditional Drawdown at Risk Parity:
          Roncalli, T. (2013). "Introduction to Risk Parity and Budgeting." Chapman & Hall/CRC, Boca Raton.
        - Mean Absolute Deviation Risk Parity: Konno, H. and Yamazaki, H. (1991). "Mean-Absolute Deviation Portfolio
          Optimization Model and Its Applications to Tokyo Stock Market." Management Science, 37(5), 519-531.
        - Semideviation Risk Parity: Sortino, F. A. and Price, L. N. (1994). "Performance Measurement in a Downside
          Risk Framework." The Journal of Investing, 3(3), 59-64.
        - Lower Partial Moment Risk Parity: Bawa, V. S. (1975). "Optimal Rules for Ordering Uncertain Prospects."
          Journal of Financial Economics, 2(1), 95-121.
        - Gini Mean Difference Risk Parity: Yitzhaki, S. (1982). "Stochastic Dominance, Mean Variance, and Gini's Mean
          Difference." The American Economic Review, 72(1), 178-185.
        - Tail Gini Risk Parity: Furman, E., Wang, R. and Zitikis, R. (2017). "Gini-Type Measures of Risk and
          Variability: Gini Shortfall, Capital Allocations, and Heavy-Tailed Risks." Journal of Banking & Finance, 83,
          70-84.
        - Tail Gini Risk Parity, Conditional Value at Risk Range Parity, Tail Gini Range Risk Parity: Cajas, D.
          (2021). "OWA Portfolio Optimization: A Disciplined Convex Programming Framework." SSRN Working Paper
          3988927.
        - Ulcer Index Risk Parity: Martin, P. G. and McCann, B. B. (1989). "The Investor's Guide to Fidelity Funds."
          John Wiley & Sons, New York.
        - Conditional Value at Risk Parity: Rockafellar, R. T. and Uryasev, S. (2000). "Optimization of Conditional
          Value-at-Risk." Journal of Risk, 2(3), 21-41.
        - Conditional Drawdown at Risk Parity: Chekhlov, A., Uryasev, S. and Zabarankin, M. (2005). "Drawdown Measure
          in Portfolio Optimization." International Journal of Theoretical and Applied Finance, 8(1), 13-58.
        - Mean Absolute Deviation Risk Parity, Lower Partial Moment Risk Parity, Gini Mean Difference Risk Parity,
          Tail Gini Risk Parity, Conditional Value at Risk Range Parity, Tail Gini Range Risk Parity, Conditional
          Value at Risk Parity, Conditional Drawdown at Risk Parity: Kelley, J. E. (1960). "The Cutting-Plane Method
          for Solving Convex Programs." Journal of the Society for Industrial and Applied Mathematics, 8(4), 703-712.

        Also known as:
        - Volatility Risk Parity: equal risk contribution, ERC, risk budgeting, risk parity
        - Mean Absolute Deviation Risk Parity: MAD risk parity, MAD risk budgeting
        - Semideviation Risk Parity: downside risk parity, semideviation risk budgeting
        - Lower Partial Moment Risk Parity: LPM risk parity
        - Gini Mean Difference Risk Parity: GMD risk parity
        - Tail Gini Risk Parity: Tail Gini risk budgeting
        - Conditional Value at Risk Range Parity: CVaR range risk parity
        - Tail Gini Range Risk Parity: Tail Gini range risk budgeting
        - Ulcer Index Risk Parity: drawdown risk parity
        - Conditional Value at Risk Parity: CVaR risk parity, expected shortfall risk parity, CVaR risk budgeting
        - Conditional Drawdown at Risk Parity: CDaR risk parity, drawdown risk budgeting

        Referenced against:
        - skfolio, RiskBudgeting (Volatility Risk Parity): https://skfolio.org/generated/skfolio.optimization.RiskBudgeting.html
        - skfolio, RiskBudgeting (other risk measures): https://skfolio.org/generated/skfolio.optimization.RiskBudgeting.html
        - Riskfolio-Lib, Portfolio.rp_optimization (other risk measures): https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/portfolio.html#Portfolio.Portfolio.rp_optimization

        Args:
            risk_budget (dict[str, float] | None, optional): The share of the risk per
                asset, e.g. {"AAPL": 0.4, "MSFT": 0.2, ...}, positive for every asset;
                it is scaled to sum to one. A budget that names an asset outside the
                portfolio or leaves an asset out raises a ValueError that lists them.
                Defaults to None, an equal share for every asset.
            period (str, optional): The frequency of the returns. Options are: "daily" (daily returns), "weekly"
                (weekly returns), "monthly" (monthly returns), "quarterly" (quarterly returns), "yearly" (yearly
                returns). Defaults to "daily".
            covariance (str, optional): The estimator of the covariance matrix. The shrinkage and denoised
                estimators stabilize the weights when there are many assets compared to the number of periods.
                Options are: "sample" (the sample covariance, ddof=1), "ledoit_wolf" (shrunk towards the scaled
                identity, Ledoit and Wolf, 2004), "ledoit_wolf_constant_correlation" (shrunk towards the average
                correlation, Ledoit and Wolf, 2004), "ledoit_wolf_single_factor" (shrunk towards the covariance that
                the benchmark as a single factor implies, Ledoit and Wolf, 2003), "oas" (Oracle Approximating
                Shrinkage, Chen et al., 2010), "shrunk" (a fixed 10% towards the scaled identity), "semicovariance"
                (the co-movement below a zero return, Estrada, 2008), "exponential" (exponentially weighted, recent
                periods weigh most, RiskMetrics), "denoised" (the eigenvalues of the correlation matrix that random
                returns could produce averaged, Laloux et al., 2000), "denoised_spectral" (those eigenvalues set to
                zero), "denoised_shrink" (the noise correlations shrunk towards their diagonal, López de Prado,
                2020), "gerber" (co-movements beyond half a standard deviation, Gerber et al., 2022), "factor" (the
                covariance of the Fama and French five factor model with OLS loadings, Fama and French, 1993),
                "minimum_covariance_determinant" (the reweighted covariance of the half of the periods with the
                smallest covariance determinant, robust to outliers, Rousseeuw and Van Driessen, 1999), "jlogo" (the
                sparse inverse covariance on the TMFG planar graph of the correlations, Barfuss et al., 2016),
                "geodesic" (10% towards the scaled identity along the geodesic of the positive definite matrices,
                Bhatia, 2007), "regime_adjusted_ew" (exponentially weighted with a half-life of 40 periods, rescaled
                by the recent realized against predicted risk, Paleologo, 2025), "nercome" (eigenvectors from one
                part of the periods and the variances along them from the other, averaged over random splits, Lam,
                2016), "ccc_garch" (the next-period covariance of GARCH(1, 1) volatilities with constant
                correlations, Bollerslev, 1990), "mm" (the robust MM-estimator, Maronna et al., 2019), "rocke"
                (Rocke's robust S-estimator, Maronna et al., 2019). Defaults to "sample".
            covariance_span (int, optional): The span in periods of the exponentially weighted covariance; the
                weight of a period halves after about span / 2.9 periods. Defaults to 180.
            minimum_weight (float | dict[str, float], optional): The lowest weight of
                every asset, or per asset, e.g. {"AAPL": 0.05} (the others keep 0); it
                cannot be negative. Defaults to 0.
            maximum_weight (float | dict[str, float], optional): The highest weight of
                every asset, or per asset, e.g. {"AAPL": 0.3} (the others keep 1).
                Defaults to 1.
            sector_bounds (dict[str, tuple[float, float]] | None, optional): The minimum
                and maximum total weight per sector, e.g. {"Technology": (0, 0.4)}, with
                the sector of each asset from its company profile. Defaults to None.
            country_bounds (dict[str, tuple[float, float]] | None, optional): The minimum
                and maximum total weight per country, named in full or by its two-letter
                code, e.g. {"United States": (0, 0.6)}, with the country of each asset
                from its company profile. Defaults to None.
            risk_measure (str, optional): The risk the assets share. Options are: "volatility" (Volatility Risk
                Parity, of the covariance estimator), "mad" (Mean Absolute Deviation Risk Parity, Konno and Yamazaki,
                1991), "semideviation" (Semideviation Risk Parity, below a zero return), "lower_partial_moment" (Lower
                Partial Moment Risk Parity, below a zero return), "gini_mean_difference" (Gini Mean Difference Risk
                Parity, Yitzhaki, 1982), "tail_gini" (Tail Gini Risk Parity, Furman et al., 2017), "cvar_range"
                (Conditional Value at Risk Range Parity, of the losses and of the gains), "tail_gini_range" (Tail
                Gini Range Risk Parity, of the losses and of the gains), "ulcer_index" (Ulcer Index Risk Parity, of
                the uncompounded cumulative return), "cvar" (Conditional Value at Risk Parity, Rockafellar and
                Uryasev, 2002), "cdar" (Conditional Drawdown at Risk Parity, Chekhlov et al., 2005). Defaults to
                "volatility".
            alpha (float, optional): The tail probability of the CVaR, CDaR, CVaR
                range and Tail Gini measures, e.g. 0.05 for the worst 5% of periods.
                Defaults to 0.05.
            include_benchmark (bool, optional): Whether to include the benchmark as an
                asset. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.
            look_through (bool, optional): Whether the sector and country bounds count
                a fund by what it holds, its sector or country weights as
                `get_look_through_exposure` shows them, instead of by its profile, which
                holds the sector of its manager and the country it is registered in. Passed
                by name. Defaults to False.

        Returns:
            pd.DataFrame: Per asset and for the portfolio, the Weight, Expected Return,
            Volatility, Sharpe Ratio and Risk Contribution (of the volatility). With
            another risk measure, also that measure (per period, positive for a loss,
            named after it, e.g. "CVaR") of every asset on its own and of the portfolio,
            and each asset's share of the portfolio's measure, e.g. "CVaR Contribution"
            (w_i ∂ρ/∂w_i / ρ(w) with central finite differences).

        Notes:
        - The volatility weights minimize $$w' * Sigma * w / 2 - sum(i=1..N, b_i * ln(w_i))$$ and are scaled to sum to
          one (Spinu, 2013). With another risk measure $$rho$$, the weights minimize $$rho(y)$$ subject to
          $$sum(i=1..N, b_i * ln(y_i)) >= 0$$ and $$y >= 0$$, scaled to $$w = y / sum(i=1..N, y_i)$$ (Roncalli, 2013):
          the measures that are linear programmes, and the Gini mean difference and Tail Gini measures, exactly with
          cutting planes (Kelley, 1960), as the concave $$sum(i=1..N, b_i * ln(y_i))$$ lies below each of its tangents,
          which are added as linear constraints where the linear programme's solution needs them; the semideviation
          and the Ulcer Index with SLSQP as $$rho(y) - sum(i=1..N, b_i * ln(y_i))$$.
        - The worst realization and the range are not risk parity measures, as their contributions come from a
          single period.
        - Weight, sector and country bounds turn it into constrained risk budgeting
          (Richard and Roncalli, 2019): the bounds are linear constraints on w = y / Σy,
          so the problem stays convex. Where a bound
          binds, the risk contributions can no longer all match the budget.
        - Risk parity holds long positions only and is fully invested, so it takes no
          negative minimum weight and no net or gross exposure.
        - The other risk measures are per period of the chosen frequency and taken of the
          historical returns, not of the covariance estimator. The CVaR, the CDaR, the
          Ulcer Index and the Tail Gini measures follow a few periods and have kinks: at
          the optimum the budget holds for one of the slopes on either side of a kink,
          while the central finite differences of the contribution column average them,
          so that column can differ from the budget by a few percent.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "JNJ", "XOM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.portfolio.get_risk_parity_weights(sector_bounds={"Healthcare": (0, 0.3)})
        ```

        Which returns:

        |           |   Weight |   Expected Return |   Volatility |   Sharpe Ratio |   Risk Contribution |
        |:----------|---------:|------------------:|-------------:|---------------:|--------------------:|
        | AAPL      |   0.1991 |            0.1932 |       0.2786 |         0.5725 |              0.2763 |
        | MSFT      |   0.2388 |            0.2017 |       0.2571 |         0.6534 |              0.2816 |
        | JNJ       |   0.3    |            0.0987 |       0.1673 |         0.3884 |              0.1575 |
        | XOM       |   0.2621 |            0.2911 |       0.2702 |         0.9524 |              0.2846 |
        | Portfolio |   1      |            0.1925 |       0.1523 |         1.0429 |              1      |
        """
        validate_alpha(alpha)
        returns, expected_returns, covariance_matrix, risk_free_rate = self._get_inputs(
            period, include_benchmark, covariance, covariance_span
        )
        budget = (
            pd.Series(risk_budget, dtype=float) if risk_budget is not None else None
        )
        constraints = self._get_constraints(
            covariance_matrix.index.tolist(),
            minimum_weight,
            maximum_weight,
            sector_bounds,
            country_bounds,
            look_through,
        )
        if risk_measure == "volatility":
            weights = optimization_model.get_risk_parity_weights(
                covariance_matrix, budget, **constraints
            )
            return self._weights_table(
                weights, expected_returns, covariance_matrix, risk_free_rate, rounding
            )

        weights = optimization_model.get_risk_budgeting_weights(
            returns, risk_measure, budget, alpha, **constraints
        )
        table = self._weights_table(
            weights, expected_returns, covariance_matrix, risk_free_rate, rounding
        )
        name = optimization_model.RISK_BUDGETING_MEASURES[risk_measure]
        table[name] = optimization_model.get_mean_risk_measure(
            returns.assign(**{PORTFOLIO_TICKER: returns @ weights}),
            risk_measure,
            alpha,
        )
        contributions = optimization_model.get_mean_risk_contributions(
            weights, returns, risk_measure, alpha
        )
        contributions[PORTFOLIO_TICKER] = contributions.sum()
        table[f"{name} Contribution"] = contributions
        return self._round(table, rounding)

    @handle_errors
    def get_hierarchical_risk_parity_weights(
        self,
        linkage_method: str = "single",
        codependence: str = "pearson",
        period: str = "daily",
        covariance: str = "sample",
        covariance_span: int = 180,
        minimum_weight: float | dict[str, float] = 0.0,
        maximum_weight: float | dict[str, float] = 1.0,
        risk_measure: str = "variance",
        alpha: float = 0.05,
        minimum_acceptable_return: float | str = 0.0,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the Hierarchical Risk Parity (HRP) weights, which split the risk over clusters
        of similar assets without inverting the covariance matrix.

        Hierarchical Risk Parity (López de Prado, 2016) splits the risk over clusters of similar assets. The assets
        are clustered by their correlations, ordered so that similar assets sit next to each other, and the weight is
        split top-down between the two halves of every cluster in inverse proportion to their variance. It never
        inverts the covariance matrix, so it stays stable with many or highly correlated assets, where mean-variance
        weights become erratic.

        The risk of each half is that of its inverse risk portfolio, every asset weighted by
        the inverse of its own risk: the variance by default, as in the paper, or another
        risk measure of the historical returns, such as the CVaR, which splits by the
        losses in the worst periods, or the CDaR, which splits by the drawdowns. Raffinot (2017,
        2018) allocates across hierarchical clusters with such measures.

        The weight of an asset depends on where its cluster sits in the tree and not on its return: the method uses the
        covariance matrix and the cluster order, and the returns only when a risk measure other than variance is chosen,
        so two assets with the same variance can get different weights when they sit in different branches. Read a
        weight as a branch's share of the whole budget and compare branches rather than single assets, since changing
        the linkage method changes the tree and so the weights.

        For more information, see the following papers:

        - López de Prado, M. (2016). "Building Diversified Portfolios that Outperform Out of
          Sample." The Journal of Portfolio Management, 42(4), 59-69.
        - Raffinot, T. (2017). "Hierarchical Clustering-Based Asset Allocation." The
          Journal of Portfolio Management, 44(2), 89-99.
        - Raffinot, T. (2018). "The Hierarchical Equal Risk Contribution Portfolio."
          SSRN 3237540.

        Also known as: HRP, hierarchical clustering portfolio.

        Referenced against:
        - Riskfolio-Lib, HCPortfolio (HRP): https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/hcportfolio.html#HCPortfolio.HCPortfolio
        - skfolio, HierarchicalRiskParity: https://skfolio.org/generated/skfolio.optimization.HierarchicalRiskParity.html

        Shares similar logic:
        - PyPortfolioOpt, HRPOpt: https://pyportfolioopt.readthedocs.io/en/latest/OtherOptimizers.html#pypfopt.hierarchical_portfolio.HRPOpt
        - RiskLabAI, hrp: https://github.com/RiskLabAI/RiskLabAI.py/blob/v3.2.0/src/RiskLabAI/optimization/hrp.py#L169

        Args:
            linkage_method (str, optional): The linkage of the hierarchical clustering. Options are: "single"
                (single linkage), "complete" (complete linkage), "average" (average linkage), "ward" (Ward's
                method), "dbht" (the Directed Bubble Hierarchical Tree of Song, Di Matteo and Aste, 2012, on the
                TMFG planar graph of the codependence, ordered by the distance itself). Defaults to "single".
            codependence (str, optional): The codependence the assets are clustered on. The rank correlations depend
                only on the order of the returns, so a few extreme returns weigh less; the
                distance correlation and mutual information also capture non-linear co-movement.
                Options are: "pearson" (the linear correlation of the covariance matrix),
                "spearman" (the rank correlation of the returns, Spearman, 1904), "kendall" (the
                rank correlation τ_b of the returns, Kendall, 1938), "gerber" (co-movements
                beyond half a standard deviation, Gerber et al., 2022), "detoned" (the
                correlation without the market component, López de Prado, 2020), "distance" (the
                distance correlation, Székely et al., 2007, through √(1 - dCor)),
                "mutual_information" (through the variation of information, Meilă, 2007),
                "lower_tail" (how often two assets fall into their lowest 5% of returns
                together, through -ln λ), "absolute_angular" (|ρ| through √(1 - |ρ|), López de
                Prado, 2020), "squared_angular" (ρ² through √(1 - ρ²), López de Prado, 2020),
                "gnpr" (the rank co-movement and the difference between the return
                distributions, θ = 0.5, Marti et al., 2016). Defaults to "pearson".
            period (str, optional): The frequency of the returns. Options are: "daily" (daily returns), "weekly"
                (weekly returns), "monthly" (monthly returns), "quarterly" (quarterly returns), "yearly" (yearly
                returns). Defaults to "daily".
            covariance (str, optional): The estimator of the covariance matrix. The shrinkage and denoised
                estimators stabilize the weights when there are many assets compared to the number of periods.
                Options are: "sample" (the sample covariance, ddof=1), "ledoit_wolf" (shrunk towards the scaled
                identity, Ledoit and Wolf, 2004), "ledoit_wolf_constant_correlation" (shrunk towards the average
                correlation, Ledoit and Wolf, 2004), "ledoit_wolf_single_factor" (shrunk towards the covariance that
                the benchmark as a single factor implies, Ledoit and Wolf, 2003), "oas" (Oracle Approximating
                Shrinkage, Chen et al., 2010), "shrunk" (a fixed 10% towards the scaled identity), "semicovariance"
                (the co-movement below a zero return, Estrada, 2008), "exponential" (exponentially weighted, recent
                periods weigh most, RiskMetrics), "denoised" (the eigenvalues of the correlation matrix that random
                returns could produce averaged, Laloux et al., 2000), "denoised_spectral" (those eigenvalues set to
                zero), "denoised_shrink" (the noise correlations shrunk towards their diagonal, López de Prado,
                2020), "gerber" (co-movements beyond half a standard deviation, Gerber et al., 2022), "factor" (the
                covariance of the Fama and French five factor model with OLS loadings, Fama and French, 1993),
                "minimum_covariance_determinant" (the reweighted covariance of the half of the periods with the
                smallest covariance determinant, robust to outliers, Rousseeuw and Van Driessen, 1999), "jlogo" (the
                sparse inverse covariance on the TMFG planar graph of the correlations, Barfuss et al., 2016),
                "geodesic" (10% towards the scaled identity along the geodesic of the positive definite matrices,
                Bhatia, 2007), "regime_adjusted_ew" (exponentially weighted with a half-life of 40 periods, rescaled
                by the recent realized against predicted risk, Paleologo, 2025), "nercome" (eigenvectors from one
                part of the periods and the variances along them from the other, averaged over random splits, Lam,
                2016), "ccc_garch" (the next-period covariance of GARCH(1, 1) volatilities with constant
                correlations, Bollerslev, 1990), "mm" (the robust MM-estimator, Maronna et al., 2019), "rocke"
                (Rocke's robust S-estimator, Maronna et al., 2019). Defaults to "sample".
            covariance_span (int, optional): The span in periods of the exponentially weighted covariance; the
                weight of a period halves after about span / 2.9 periods. Defaults to 180.
            minimum_weight (float | dict[str, float], optional): The lowest weight of
                every asset, or per asset, e.g. {"AAPL": 0.05} (the others keep 0); it
                cannot be negative. Defaults to 0.
            maximum_weight (float | dict[str, float], optional): The highest weight of
                every asset, or per asset, e.g. {"AAPL": 0.3} (the others keep 1).
                Defaults to 1.
            risk_measure (str, optional): The risk measure of the splits. Options are: "variance" (of the covariance
                matrix), "volatility" (of the covariance matrix), "mad" (mean absolute deviation, Konno and
                Yamazaki, 1991), "semideviation" (below the minimum acceptable return), "lower_partial_moment"
                (first order), "worst_realization" (the worst return), "gini_mean_difference" (Yitzhaki, 1982),
                "tail_gini" (Furman et al., 2017), "range" (the best minus the worst return), "cvar_range" (the CVaR
                of the losses and of the gains), "tail_gini_range" (the Tail Gini of the losses and of the gains),
                "ulcer_index" (of the uncompounded cumulative return), "cvar" (Rockafellar and Uryasev, 2002),
                "cdar" (Chekhlov et al., 2005). Defaults to "variance".
            alpha (float, optional): The tail probability of the CVaR, CDaR, CVaR
                range and Tail Gini measures, e.g. 0.05 for the worst 5% of periods.
                Defaults to 0.05.
            minimum_acceptable_return (float | str, optional): The threshold of the semideviation and the lower
                partial moment, as a return per period of the chosen frequency, or "mean" for each asset's average
                return. Defaults to 0.
            include_benchmark (bool, optional): Whether to include the benchmark as an
                asset. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per asset and for the portfolio, the Weight, Expected Return,
            Volatility, Sharpe Ratio and Risk Contribution, and with a risk measure of the
            returns, that measure per period (e.g. "CVaR").

        Notes:
        - Weight bounds move each split just enough to keep both halves within the sum of
          their assets' bounds.
        - The risk measures of the returns are per period of the chosen frequency and not
          annualized, and only their ratios between the halves matter. They equal the weights of
          Riskfolio-Lib's HCPortfolio and skfolio's HierarchicalRiskParity with the same risk
          measure on the same asset order; those cluster on the correlation distance itself
          rather than the distance between its columns, which can order the assets differently.
        - A split only moves weight between the two halves of a cluster, so sector and
          country bounds, which cut across the clusters, do not apply; neither do short
          positions or a net or gross exposure, as HRP is long only and fully invested.
        - As in the paper, the clustering uses the Euclidean distance between the columns of the correlation distance
          matrix √((1 - ρ) / 2): two assets are close when they relate to all the other assets in the same way. Some
          libraries cluster on the correlation distance itself, which can order the assets differently.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "JNJ", "XOM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.portfolio.get_hierarchical_risk_parity_weights(maximum_weight={"JNJ": 0.3})
        ```

        Which returns:

        |           |   Weight |   Expected Return |   Volatility |   Sharpe Ratio |   Risk Contribution |
        |:----------|---------:|------------------:|-------------:|---------------:|--------------------:|
        | AAPL      |   0.1287 |            0.1932 |       0.2786 |         0.5725 |              0.1307 |
        | MSFT      |   0.1511 |            0.2017 |       0.2571 |         0.6534 |              0.1184 |
        | JNJ       |   0.3    |            0.0987 |       0.1673 |         0.3884 |              0.1503 |
        | XOM       |   0.4201 |            0.2911 |       0.2702 |         0.9524 |              0.6006 |
        | Portfolio |   1      |            0.2073 |       0.1569 |         1.1059 |              1      |
        """
        check_option(
            "codependence", codependence, optimization_model.CODEPENDENCE_METHODS
        )
        validate_alpha(alpha)
        returns, expected_returns, covariance_matrix, risk_free_rate = self._get_inputs(
            period, include_benchmark, covariance, covariance_span
        )
        weights = optimization_model.get_hierarchical_risk_parity_weights(
            covariance_matrix,
            linkage_method,
            minimum_weight,
            maximum_weight,
            distance=optimization_model.get_codependence_distance(
                returns, covariance_matrix, codependence
            ),
            returns=returns,
            risk_measure=risk_measure,
            alpha=alpha,
            minimum_acceptable_return=minimum_acceptable_return,
            similarity=(
                optimization_model.get_codependence_similarity(
                    returns, covariance_matrix, codependence
                )
                if linkage_method == "dbht"
                else None
            ),
        )
        table = self._weights_table(
            weights, expected_returns, covariance_matrix, risk_free_rate, rounding
        )
        return self._add_hierarchical_risk(
            table,
            weights,
            returns,
            risk_measure,
            alpha,
            minimum_acceptable_return,
            rounding,
        )

    @handle_errors
    def get_schur_complementary_weights(
        self,
        gamma: float = 0.5,
        linkage_method: str = "single",
        codependence: str = "pearson",
        period: str = "daily",
        covariance: str = "sample",
        covariance_span: int = 180,
        minimum_weight: float | dict[str, float] = 0.0,
        maximum_weight: float | dict[str, float] = 1.0,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the Schur Complementary Allocation weights, which run from Hierarchical Risk
        Parity (γ = 0) towards the minimum variance portfolio (γ near 1).

        Schur Complementary Allocation (Cotton, 2024) unifies Hierarchical Risk Parity and the minimum variance
        portfolio. Hierarchical Risk Parity splits every cluster between its two halves by their own variances and
        ignores how the two halves move together; the minimum variance portfolio uses exactly that, through the Schur
        complements of the inverse covariance matrix, but becomes unstable when the covariance matrix is noisy. Schur
        Complementary Allocation augments the covariance block of each half with a share γ of what the other half
        tells about it, and then splits as Hierarchical Risk Parity does on the augmented blocks.

        The formula for the Schur Complementary Allocation of a cluster is as follows:

        - A_c = A - gamma * B * D^(-1) * B'
        - tilde(A) = (I - gamma * B * D^(-1) * M')^(-1) * A_c
        - tilde(A)^(-1) * 1 = A_c^(-1) * (1 - gamma * B * D^(-1) * M' * 1)
        - alpha = 1 - Var_IV(tilde(A)) / (Var_IV(tilde(A)) + Var_IV(tilde(D)))

        Where A and D are the covariance blocks of the two halves of a cluster and B the block between them, M the step-up
        matrix that spreads the assets of the other half over those of this one (the identity for halves of equal size), 1
        a vector of ones and $$Var_IV$$ the variance of the inverse variance portfolio of a block. $$tilde(A)$$ is made
        symmetric, and its inverse times a vector of ones gives the minimum variance weights of the half up to a scale.
        $$tilde(D)$$ is the same for the other half and $$alpha$$ is the share of the first half.

        The halves are then split further on Ã and D̃. The assets are clustered and
        ordered as in Hierarchical Risk Parity, so γ = 0 gives its weights.

        Set against the Hierarchical Risk Parity weights, which the method reduces to at zero, the difference is what
        the cross-half covariance adds to each split; set against the minimum variance weights, which it moves towards
        as the share rises, it shows how far the split stays from the full information. A large swing between two runs
        with different shares means the cross-half block carries much of the result, so check that the result is not
        driven by a small, noisy block.

        For more information, see the following papers:

        - Cotton, P. (2024). "Schur Complementary Allocation: A Unification of
          Hierarchical Risk Parity and Minimum Variance Portfolios." arXiv 2411.05807.
        - López de Prado, M. (2016). "Building Diversified Portfolios that Outperform Out of
          Sample." The Journal of Portfolio Management, 42(4), 59-69.

        Also known as: Schur complementary portfolio, Schur allocation.

        Referenced against:
        - skfolio, SchurComplementary: https://skfolio.org/generated/skfolio.optimization.SchurComplementary.html

        Args:
            gamma (float, optional): How much of the covariance between the halves of a
                cluster the splits use, between 0 (Hierarchical Risk Parity) and 1.
                Defaults to 0.5.
            linkage_method (str, optional): The linkage of the hierarchical clustering, as in Hierarchical Risk
                Parity. Options are: "single" (single linkage), "complete" (complete linkage), "average" (average
                linkage), "ward" (Ward's method), "dbht" (the Directed Bubble Hierarchical Tree of Song, Di Matteo
                and Aste, 2012). Defaults to "single".
            codependence (str, optional): The codependence the assets are clustered on (see
                get_hierarchical_risk_parity_weights). Defaults to. Options are: "pearson" (the
                linear correlation of the covariance matrix), "spearman" (the rank correlation
                of the returns, Spearman, 1904), "kendall" (the rank correlation τ_b of the
                returns, Kendall, 1938), "gerber" (co-movements beyond half a standard
                deviation, Gerber et al., 2022), "detoned" (the correlation without the market
                component, López de Prado, 2020), "distance" (the distance correlation, Székely
                et al., 2007, through √(1 - dCor)), "mutual_information" (through the variation
                of information, Meilă, 2007), "lower_tail" (how often two assets fall into their
                lowest 5% of returns together, through -ln λ), "absolute_angular" (|ρ| through
                √(1 - |ρ|), López de Prado, 2020), "squared_angular" (ρ² through √(1 - ρ²),
                López de Prado, 2020), "gnpr" (the rank co-movement and the difference between
                the return distributions, θ = 0.5, Marti et al., 2016). Defaults to "pearson".
            period (str, optional): The frequency of the returns. Options are: "daily" (daily returns), "weekly"
                (weekly returns), "monthly" (monthly returns), "quarterly" (quarterly returns), "yearly" (yearly
                returns). Defaults to "daily".
            covariance (str, optional): The estimator of the covariance matrix (see
                get_hierarchical_risk_parity_weights). A shrinkage estimator such as "ledoit_wolf" keeps the
                augmented blocks positive definite at a higher gamma. Defaults to. Options are: "sample" (the sample
                covariance, ddof=1), "ledoit_wolf" (shrunk towards the scaled identity, Ledoit and Wolf, 2004),
                "ledoit_wolf_constant_correlation" (shrunk towards the average correlation, Ledoit and Wolf, 2004),
                "ledoit_wolf_single_factor" (shrunk towards the covariance that the benchmark as a single factor
                implies, Ledoit and Wolf, 2003), "oas" (Oracle Approximating Shrinkage, Chen et al., 2010), "shrunk"
                (a fixed 10% towards the scaled identity), "semicovariance" (the co-movement below a zero return,
                Estrada, 2008), "exponential" (exponentially weighted, recent periods weigh most, RiskMetrics),
                "denoised" (the eigenvalues of the correlation matrix that random returns could produce averaged,
                Laloux et al., 2000), "denoised_spectral" (those eigenvalues set to zero), "denoised_shrink" (the
                noise correlations shrunk towards their diagonal, López de Prado, 2020), "gerber" (co-movements
                beyond half a standard deviation, Gerber et al., 2022), "factor" (the covariance of the Fama and
                French five factor model with OLS loadings, Fama and French, 1993), "minimum_covariance_determinant"
                (the reweighted covariance of the half of the periods with the smallest covariance determinant,
                robust to outliers, Rousseeuw and Van Driessen, 1999), "jlogo" (the sparse inverse covariance on the
                TMFG planar graph of the correlations, Barfuss et al., 2016), "geodesic" (10% towards the scaled
                identity along the geodesic of the positive definite matrices, Bhatia, 2007), "regime_adjusted_ew"
                (exponentially weighted with a half-life of 40 periods, rescaled by the recent realized against
                predicted risk, Paleologo, 2025), "nercome" (eigenvectors from one part of the periods and the
                variances along them from the other, averaged over random splits, Lam, 2016), "ccc_garch" (the
                next-period covariance of GARCH(1, 1) volatilities with constant correlations, Bollerslev, 1990),
                "mm" (the robust MM-estimator, Maronna et al., 2019), "rocke" (Rocke's robust S-estimator, Maronna
                et al., 2019). Defaults to "sample".
            covariance_span (int, optional): The span in periods of the exponentially weighted covariance; the
                weight of a period halves after about span / 2.9 periods. Defaults to 180.
            minimum_weight (float | dict[str, float], optional): The lowest weight of
                every asset, or per asset, e.g. {"AAPL": 0.05} (the others keep 0); it
                cannot be negative. Defaults to 0.
            maximum_weight (float | dict[str, float], optional): The highest weight of
                every asset, or per asset, e.g. {"AAPL": 0.3} (the others keep 1).
                Defaults to 1.
            include_benchmark (bool, optional): Whether to include the benchmark as an
                asset. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per asset and for the portfolio, the Weight, Expected Return,
            Volatility, Sharpe Ratio and Risk Contribution. Returns and volatilities are
            annualized.

        Notes:
        - Weight bounds move each split just enough to keep both halves within the sum of
          their assets' bounds, as in Hierarchical Risk Parity; the method is long only
          and fully invested.
        - The portfolio's variance need not fall as gamma rises: the augmented blocks can
          make a split worse when the covariance matrix is poorly conditioned. skfolio
          by default caps gamma where the variance stops falling;
          here gamma is used as given, so compare the Volatility with that of a lower
          gamma. When an augmented block is not positive definite, the method returns an
          error that asks for a lower gamma or a shrinkage covariance estimator.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "JNJ", "XOM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.portfolio.get_schur_complementary_weights(gamma=0.5)
        ```

        Which returns:

        |           |   Weight |   Expected Return |   Volatility |   Sharpe Ratio |   Risk Contribution |
        |:----------|---------:|------------------:|-------------:|---------------:|--------------------:|
        | AAPL      |   0.1146 |            0.1932 |       0.2786 |         0.5725 |              0.136  |
        | MSFT      |   0.1448 |            0.2017 |       0.2571 |         0.6534 |              0.1365 |
        | JNJ       |   0.5231 |            0.0987 |       0.1673 |         0.3884 |              0.479  |
        | XOM       |   0.2175 |            0.2911 |       0.2702 |         0.9526 |              0.2485 |
        | Portfolio |   1      |            0.1663 |       0.1372 |         0.9663 |              1      |
        """
        check_option(
            "codependence", codependence, optimization_model.CODEPENDENCE_METHODS
        )
        returns, expected_returns, covariance_matrix, risk_free_rate = self._get_inputs(
            period, include_benchmark, covariance, covariance_span
        )
        weights = optimization_model.get_schur_complementary_weights(
            covariance_matrix,
            gamma,
            linkage_method,
            minimum_weight,
            maximum_weight,
            distance=optimization_model.get_codependence_distance(
                returns, covariance_matrix, codependence
            ),
            similarity=(
                optimization_model.get_codependence_similarity(
                    returns, covariance_matrix, codependence
                )
                if linkage_method == "dbht"
                else None
            ),
        )
        return self._weights_table(
            weights, expected_returns, covariance_matrix, risk_free_rate, rounding
        )

    @handle_errors
    def get_stacking_weights(
        self,
        methods: str | list[str] | None = None,
        final_method: str = "minimum_variance",
        folds: int | None = 5,
        period: str = "daily",
        covariance: str = "sample",
        covariance_span: int = 180,
        expected_returns: str = "mean",
        expected_returns_span: int = 180,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the weights of a stacked portfolio.

        Stacking (Wolpert, 1992) combines several portfolio optimizers instead of choosing one. Each optimizer gives
        its portfolio, and a final optimizer divides the weight over those portfolios as if they were assets, judged
        by the returns each earns out of sample. Each optimizer has its own strengths (inverse volatility is robust,
        maximum diversification spreads the risk, Hierarchical Risk Parity avoids inverting the covariance matrix,
        minimum CVaR guards the tail); stacking combines them by how they hold up.

        The formula for the stacked portfolio is as follows:

        - w = W * v

        Where W is the N by K matrix whose column k holds the weights of method k optimized on all periods, and v the
        weights the final method gives the K portfolios, optimized on the returns of the K portfolios. With folds, the
        periods are cut into that many consecutive blocks; for each block the methods are optimized on the other
        periods and their portfolios earn the block's returns, so every return the final method sees is out of sample
        (a K-fold cross-validation without shuffling). Without folds it uses the in-sample returns R W, which favours
        the methods that fit the past best.

        Read the weights of the final method as each portfolio's share of the blend, and the stacked weights as the
        blend itself: a method with a near-zero share adds little that the others do not already give. With folds the
        shares reflect out-of-sample performance, and without them they reflect in-sample fit, so a method that fits the
        past best gets the largest share in the second case, which is the case to distrust.

        For more information, see the following sources:

        - Wolpert, D. H. (1992). "Stacked Generalization." Neural Networks, 5(2),
          241-259.

        Also known as: stacking, stacked generalization, ensemble optimization.

        Referenced against:
        - skfolio, StackingOptimization: https://skfolio.org/generated/skfolio.optimization.StackingOptimization.html

        Args:
            methods (str | list[str] | None, optional): The optimizers to combine, a list or a comma-separated
                string, each with its default settings. Options are: "minimum_variance" (Minimum Variance),
                "maximum_sharpe" (Maximum Sharpe), "risk_parity" (Risk Parity), "inverse_volatility" (Inverse
                Volatility), "maximum_diversification" (Maximum Diversification), "hierarchical_risk_parity"
                (Hierarchical Risk Parity), "hierarchical_equal_risk_contribution" (Hierarchical Equal Risk
                Contribution), "nested_clustered_optimization" (Nested Clustered Optimization),
                "schur_complementary" (Schur Complementary), "minimum_cvar" (Minimum CVaR), "minimum_drawdown"
                (Minimum Drawdown), "minimum_mad" (Minimum MAD), "minimum_semideviation" (Minimum Semideviation),
                "equal_weight" (Equal Weight). Defaults to None, which uses "inverse_volatility",
                "maximum_diversification", "hierarchical_risk_parity" and "minimum_cvar".
            final_method (str, optional): The optimizer that weights the methods' portfolios. Options are:
                "minimum_variance" (Minimum Variance), "maximum_sharpe" (Maximum Sharpe), "risk_parity" (Risk
                Parity), "inverse_volatility" (Inverse Volatility), "maximum_diversification" (Maximum
                Diversification), "hierarchical_risk_parity" (Hierarchical Risk Parity),
                "hierarchical_equal_risk_contribution" (Hierarchical Equal Risk Contribution),
                "nested_clustered_optimization" (Nested Clustered Optimization), "schur_complementary" (Schur
                Complementary), "minimum_cvar" (Minimum CVaR), "minimum_drawdown" (Minimum Drawdown), "minimum_mad"
                (Minimum MAD), "minimum_semideviation" (Minimum Semideviation), "equal_weight" (Equal Weight).
                Defaults to "minimum_variance".
            folds (int | None, optional): The number of consecutive blocks of the
                cross-validation, at least 2, or None to use the in-sample returns.
                Defaults to 5.
            period (str, optional): The frequency of the returns. Options are: "daily" (daily returns), "weekly"
                (weekly returns), "monthly" (monthly returns), "quarterly" (quarterly returns), "yearly" (yearly
                returns). Defaults to "daily".
            covariance (str, optional): The estimator of the covariance matrix of the methods that use one (see
                get_minimum_variance_weights). Defaults to. Options are: "sample" (the sample covariance, ddof=1),
                "ledoit_wolf" (shrunk towards the scaled identity, Ledoit and Wolf, 2004),
                "ledoit_wolf_constant_correlation" (shrunk towards the average correlation, Ledoit and Wolf, 2004),
                "ledoit_wolf_single_factor" (shrunk towards the covariance that the benchmark as a single factor
                implies, Ledoit and Wolf, 2003), "oas" (Oracle Approximating Shrinkage, Chen et al., 2010), "shrunk"
                (a fixed 10% towards the scaled identity), "semicovariance" (the co-movement below a zero return,
                Estrada, 2008), "exponential" (exponentially weighted, recent periods weigh most, RiskMetrics),
                "denoised" (the eigenvalues of the correlation matrix that random returns could produce averaged,
                Laloux et al., 2000), "denoised_spectral" (those eigenvalues set to zero), "denoised_shrink" (the
                noise correlations shrunk towards their diagonal, López de Prado, 2020), "gerber" (co-movements
                beyond half a standard deviation, Gerber et al., 2022), "factor" (the covariance of the Fama and
                French five factor model with OLS loadings, Fama and French, 1993), "minimum_covariance_determinant"
                (the reweighted covariance of the half of the periods with the smallest covariance determinant,
                robust to outliers, Rousseeuw and Van Driessen, 1999), "jlogo" (the sparse inverse covariance on the
                TMFG planar graph of the correlations, Barfuss et al., 2016), "geodesic" (10% towards the scaled
                identity along the geodesic of the positive definite matrices, Bhatia, 2007), "regime_adjusted_ew"
                (exponentially weighted with a half-life of 40 periods, rescaled by the recent realized against
                predicted risk, Paleologo, 2025), "nercome" (eigenvectors from one part of the periods and the
                variances along them from the other, averaged over random splits, Lam, 2016), "ccc_garch" (the
                next-period covariance of GARCH(1, 1) volatilities with constant correlations, Bollerslev, 1990),
                "mm" (the robust MM-estimator, Maronna et al., 2019), "rocke" (Rocke's robust S-estimator, Maronna
                et al., 2019). Defaults to "sample".
            covariance_span (int, optional): The span in periods of the exponentially weighted covariance; the
                weight of a period halves after about span / 2.9 periods. Defaults to 180.
            expected_returns (str, optional): The estimator of the expected returns of "maximum_sharpe" (see
                get_maximum_sharpe_weights). Defaults to. Options are: "mean" (the historical average), "geometric"
                (the compounded average), "exponential" (the exponentially weighted average, recent periods weigh
                most), "exponential_geometric" (that average compounded over a year), "capm" (the returns the
                Capital Asset Pricing Model implies from each asset's beta to the benchmark, Sharpe, 1964),
                "bayes_stein" (the averages shrunk towards that of the minimum variance portfolio, Jorion, 1986),
                "james_stein" (the averages shrunk towards their grand mean, James and Stein, 1961),
                "bodnar_okhrin_parolya" (the averages and their grand mean combined with optimal weights, Bodnar,
                Okhrin and Parolya, 2019). Defaults to "mean".
            expected_returns_span (int, optional): The span in periods of the exponentially weighted expected
                returns. Defaults to 180.
            include_benchmark (bool, optional): Whether to include the benchmark as an
                asset. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per asset and for the portfolio, the Weight, Expected Return,
            Volatility, Sharpe Ratio and Risk Contribution of the stacked portfolio, and a
            column per method with its weights, whose Portfolio row is the method's weight
            in the stacked portfolio. Returns and volatilities are annualized.

        Notes:
        - Every method and the final method are long only and fully invested and use their
          default settings; the risk free rate of the maximum Sharpe ratio is the Toolkit's
          average over the periods it is optimized on.
        - skfolio's StackingOptimization uses 5-fold cross-validation by default as well;
          its blocks follow scikit-learn's KFold, the same consecutive blocks with the
          first ones one period longer when the periods do not divide evenly.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "JNJ", "XOM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.portfolio.get_stacking_weights()[
            [
                "Weight",
                "Maximum Diversification",
                "Hierarchical Risk Parity",
                "Minimum CVaR",
            ]
        ]
        ```

        Which returns:

        |           |   Weight |   Maximum Diversification |   Hierarchical Risk Parity |   Minimum CVaR |
        |:----------|---------:|--------------------------:|---------------------------:|---------------:|
        | AAPL      |   0.1287 |                    0.0922 |                     0.1287 |         0      |
        | MSFT      |   0.1511 |                    0.2349 |                     0.1511 |         0.1823 |
        | JNJ       |   0.5207 |                    0.4195 |                     0.5207 |         0.5968 |
        | XOM       |   0.1995 |                    0.2534 |                     0.1995 |         0.2209 |
        | Portfolio |   1      |                    0      |                     1      |         0      |
        """
        if isinstance(methods, str):
            methods = [
                method.strip() for method in methods.split(",") if method.strip()
            ]
        methods = list(methods or DEFAULT_STACKING_METHODS)
        for method in methods:
            check_option("methods", method, STACKING_METHODS)
        check_option("final_method", final_method, STACKING_METHODS)
        returns, expected, covariance_matrix, risk_free_rate = self._get_inputs(
            period,
            include_benchmark,
            covariance,
            covariance_span,
            expected_returns,
            expected_returns_span,
        )
        benchmark = (
            self._get_benchmark_returns(period, returns.index)
            if expected_returns == "capm" or covariance == "ledoit_wolf_single_factor"
            else None
        )
        factors = self._get_factor_returns(period) if covariance == "factor" else None

        optimizer = functools.partial(
            optimization_model.get_stacking_method_weights,
            risk_free_rate=functools.partial(self._get_risk_free_rate, period),
            periods_per_year=self._get_periods_per_year(period, returns.index),
            covariance=covariance,
            covariance_span=covariance_span,
            expected_returns=expected_returns,
            expected_returns_span=expected_returns_span,
            benchmark=benchmark,
            factors=factors,
        )
        weights, method_weights, final_weights = (
            optimization_model.get_stacking_weights(
                returns,
                {
                    STACKING_METHODS[method]: functools.partial(
                        optimizer, method=method
                    )
                    for method in methods
                },
                functools.partial(optimizer, method=final_method),
                folds,
            )
        )
        table = self._weights_table(
            weights, expected, covariance_matrix, risk_free_rate, rounding
        )
        for name in method_weights.columns:
            table[name] = method_weights[name]
            table.loc[PORTFOLIO_TICKER, name] = final_weights[name]
        return self._round(table, rounding)

    @handle_errors
    def get_hierarchical_equal_risk_contribution_weights(
        self,
        linkage_method: str = "ward",
        clusters: int | None = None,
        cluster_criterion: str = "two_difference_gap",
        codependence: str = "pearson",
        period: str = "daily",
        covariance: str = "sample",
        covariance_span: int = 180,
        minimum_weight: float | dict[str, float] = 0.0,
        maximum_weight: float | dict[str, float] = 1.0,
        sector_bounds: dict[str, tuple[float, float]] | None = None,
        country_bounds: dict[str, tuple[float, float]] | None = None,
        risk_measure: str = "variance",
        alpha: float = 0.05,
        minimum_acceptable_return: float | str = 0.0,
        within_clusters: str = "inverse_risk",
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
        *,
        look_through: bool = False,
    ) -> pd.DataFrame:
        """
        Calculate the Hierarchical Equal Risk Contribution (HERC) weights, which split the
        weight top-down over clusters of similar assets by their risk.

        Hierarchical Equal Risk Contribution (Raffinot, 2018) splits the weight top-down over clusters of similar
        assets by their risk. The assets are clustered by their correlations and the dendrogram is cut into clusters.
        Within a cluster every asset gets a weight in inverse proportion to its variance; between clusters the weight
        is split top-down along the dendrogram, each branch getting a weight in inverse proportion to its risk, the
        sum of the variances of its clusters. Unlike Hierarchical Risk Parity, which halves the ordered list of
        assets, the splits follow the tree, so assets that belong together are never split up, and the weight is
        allocated over the clusters rather than over the assets: riskier clusters get less.

        The clustering uses the correlation distance √((1 - ρ) / 2) with Ward linkage, as in the paper. Without a given
        number of clusters, the number of clusters is the one at the sharpest bend of the pooled within-cluster
        dispersion, the two-order difference of the gap statistic (Yue, Wang and Wei, 2008; Tibshirani, Walther and
        Hastie, 2001), or with the standardized silhouette the number whose clusters have the highest mean over standard
        deviation of the silhouette coefficients (López de Prado, 2020; Rousseeuw, 1987).

        The risk of a cluster is that of its inverse risk portfolio: the variance by default,
        or, as in the paper, another risk measure of the historical returns, such as the CVaR or
        the CDaR. With equal weights within the clusters, the assets of a cluster share its
        weight equally while the clusters are still split by the risk of their inverse risk
        portfolios, the HERC2 variant of Riskfolio-Lib.

        Read a HERC weight as the asset's share of its cluster times the cluster's share of the whole, so a small weight
        can come from a cluster with many assets rather than from the asset itself. The number of clusters decides how
        the weight splits between the groups, so two runs should be compared only when they use the same number of
        clusters, whether it is given or chosen by one of the criteria above.

        For more information, see the following papers:

        - Raffinot, T. (2018). "The Hierarchical Equal Risk Contribution Portfolio."
          SSRN 3237540.
        - Raffinot, T. (2017). "Hierarchical Clustering-Based Asset Allocation." The
          Journal of Portfolio Management, 44(2), 89-99.
        - López de Prado, M. (2020). "Machine Learning for Asset Managers." Cambridge
          University Press.
        - Rousseeuw, P. J. (1987). "Silhouettes: A Graphical Aid to the Interpretation and
          Validation of Cluster Analysis." Journal of Computational and Applied
          Mathematics, 20, 53-65.

        Also known as: HERC, hierarchical clustering-based risk parity.

        Referenced against:
        - skfolio, HierarchicalEqualRiskContribution: https://skfolio.org/generated/skfolio.optimization.HierarchicalEqualRiskContribution.html
        - Riskfolio-Lib, HCPortfolio (HERC and HERC2): https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/hcportfolio.html#HCPortfolio.HCPortfolio

        Args:
            linkage_method (str, optional): The linkage of the hierarchical clustering; Ward's method is the
                paper's. Options are: "single" (single linkage), "complete" (complete linkage), "average" (average
                linkage), "ward" (Ward's method), "dbht" (the Directed Bubble Hierarchical Tree of Song, Di Matteo
                and Aste, 2012, whose own clusters are used without a number of clusters). Defaults to "ward".
            clusters (int | None, optional): The number of clusters. Defaults to None,
                chosen by the two-order difference of the gap statistic.
            cluster_criterion (str, optional): How the number of clusters is chosen when it is not given. Options
                are: "two_difference_gap" (the sharpest bend of the within-cluster dispersion, Yue, Wang and Wei,
                2008), "standardized_silhouette" (the highest mean over standard deviation of the silhouette
                coefficients, López de Prado, 2020). Defaults to "two_difference_gap".
            codependence (str, optional): The codependence the assets are clustered on. The rank correlations depend
                only on the order of the returns, so a few extreme returns weigh less; the
                distance correlation and mutual information also capture non-linear co-movement.
                Options are: "pearson" (the linear correlation of the covariance matrix),
                "spearman" (the rank correlation of the returns, Spearman, 1904), "kendall" (the
                rank correlation τ_b of the returns, Kendall, 1938), "gerber" (co-movements
                beyond half a standard deviation, Gerber et al., 2022), "detoned" (the
                correlation without the market component, López de Prado, 2020), "distance" (the
                distance correlation, Székely et al., 2007, through √(1 - dCor)),
                "mutual_information" (through the variation of information, Meilă, 2007),
                "lower_tail" (how often two assets fall into their lowest 5% of returns
                together, through -ln λ), "absolute_angular" (|ρ| through √(1 - |ρ|), López de
                Prado, 2020), "squared_angular" (ρ² through √(1 - ρ²), López de Prado, 2020),
                "gnpr" (the rank co-movement and the difference between the return
                distributions, θ = 0.5, Marti et al., 2016). Defaults to "pearson".
            period (str, optional): The frequency of the returns. Options are: "daily" (daily returns), "weekly"
                (weekly returns), "monthly" (monthly returns), "quarterly" (quarterly returns), "yearly" (yearly
                returns). Defaults to "daily".
            covariance (str, optional): The estimator of the covariance matrix, which also gives the correlations
                that are clustered. The shrinkage and denoised estimators stabilize the weights when there are many
                assets compared to the number of periods. Options are: "sample" (the sample covariance, ddof=1),
                "ledoit_wolf" (shrunk towards the scaled identity, Ledoit and Wolf, 2004),
                "ledoit_wolf_constant_correlation" (shrunk towards the average correlation, Ledoit and Wolf, 2004),
                "ledoit_wolf_single_factor" (shrunk towards the covariance that the benchmark as a single factor
                implies, Ledoit and Wolf, 2003), "oas" (Oracle Approximating Shrinkage, Chen et al., 2010), "shrunk"
                (a fixed 10% towards the scaled identity), "semicovariance" (the co-movement below a zero return,
                Estrada, 2008), "exponential" (exponentially weighted, recent periods weigh most, RiskMetrics),
                "denoised" (the eigenvalues of the correlation matrix that random returns could produce averaged,
                Laloux et al., 2000), "denoised_spectral" (those eigenvalues set to zero), "denoised_shrink" (the
                noise correlations shrunk towards their diagonal, López de Prado, 2020), "gerber" (co-movements
                beyond half a standard deviation, Gerber et al., 2022), "factor" (the covariance of the Fama and
                French five factor model with OLS loadings, Fama and French, 1993), "minimum_covariance_determinant"
                (the reweighted covariance of the half of the periods with the smallest covariance determinant,
                robust to outliers, Rousseeuw and Van Driessen, 1999), "jlogo" (the sparse inverse covariance on the
                TMFG planar graph of the correlations, Barfuss et al., 2016), "geodesic" (10% towards the scaled
                identity along the geodesic of the positive definite matrices, Bhatia, 2007), "regime_adjusted_ew"
                (exponentially weighted with a half-life of 40 periods, rescaled by the recent realized against
                predicted risk, Paleologo, 2025), "nercome" (eigenvectors from one part of the periods and the
                variances along them from the other, averaged over random splits, Lam, 2016), "ccc_garch" (the
                next-period covariance of GARCH(1, 1) volatilities with constant correlations, Bollerslev, 1990),
                "mm" (the robust MM-estimator, Maronna et al., 2019), "rocke" (Rocke's robust S-estimator, Maronna
                et al., 2019). Defaults to "sample".
            covariance_span (int, optional): The span in periods of the exponentially weighted covariance; the
                weight of a period halves after about span / 2.9 periods. Defaults to 180.
            minimum_weight (float | dict[str, float], optional): The lowest weight of
                every asset, or per asset, e.g. {"AAPL": 0.05} (the others keep 0); it
                cannot be negative. Defaults to 0.
            maximum_weight (float | dict[str, float], optional): The highest weight of
                every asset, or per asset, e.g. {"AAPL": 0.3} (the others keep 1).
                Defaults to 1.
            sector_bounds (dict[str, tuple[float, float]] | None, optional): The minimum
                and maximum total weight per sector, e.g. {"Technology": (0, 0.4)}, with
                the sector of each asset from its company profile. Defaults to None.
            country_bounds (dict[str, tuple[float, float]] | None, optional): The minimum
                and maximum total weight per country, named in full or by its two-letter
                code, e.g. {"United States": (0, 0.6)}, with the country of each asset
                from its company profile. Defaults to None.
            risk_measure (str, optional): The risk measure of the clusters. Options are: "variance" (of the
                covariance matrix), "volatility" (of the covariance matrix), "mad" (mean absolute deviation, Konno
                and Yamazaki, 1991), "semideviation" (below the minimum acceptable return), "lower_partial_moment"
                (first order), "worst_realization" (the worst return), "gini_mean_difference" (Yitzhaki, 1982),
                "tail_gini" (Furman et al., 2017), "range" (the best minus the worst return), "cvar_range" (the CVaR
                of the losses and of the gains), "tail_gini_range" (the Tail Gini of the losses and of the gains),
                "ulcer_index" (of the uncompounded cumulative return), "cvar" (Rockafellar and Uryasev, 2002),
                "cdar" (Chekhlov et al., 2005). Defaults to "variance".
            alpha (float, optional): The tail probability of the CVaR, CDaR, CVaR
                range and Tail Gini measures, e.g. 0.05 for the worst 5% of periods.
                Defaults to 0.05.
            minimum_acceptable_return (float | str, optional): The threshold of the semideviation and the lower
                partial moment, as a return per period of the chosen frequency, or "mean" for each asset's average
                return. Defaults to 0.
            within_clusters (str, optional): The weights within a cluster. Options are: "inverse_risk" (inverse to
                each asset's risk), "equal" (equal weights, HERC2). Defaults to "inverse_risk".
            include_benchmark (bool, optional): Whether to include the benchmark as an
                asset. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.
            look_through (bool, optional): Whether the sector and country bounds count
                a fund by what it holds, its sector or country weights as
                `get_look_through_exposure` shows them, instead of by its profile, which
                holds the sector of its manager and the country it is registered in. Passed
                by name. Defaults to False.

        Returns:
            pd.DataFrame: Per asset and for the portfolio, the Weight, Expected Return,
            Volatility, Sharpe Ratio and Risk Contribution, with a risk measure of the
            returns that measure per period (e.g. "CDaR"), and the Cluster of every asset
            (numbered from 1). Returns and volatilities are annualized.

        Notes:
        - Weight, sector and country bounds are applied after the allocation: when the
          weights fall outside them, they move to the weights within the bounds with the
          smallest relative change, $$sum(i=1..N, (w_i / w_{HERC,i} - 1)^2)$$.
        - The risk measures of the returns are per period of the chosen frequency and not
          annualized. With the same clusters, the weights equal those of Riskfolio-Lib's
          HCPortfolio and skfolio's HierarchicalEqualRiskContribution with the same risk
          measure. Riskfolio-Lib's own
          two-order difference sums the standard deviation of the distances within each
          cluster, which can pick another number of clusters, and skfolio's
          HierarchicalClustering picks it from the sum of the average distances within the
          clusters, so its default cut and weights can differ (on 10 assets up to 0.285 in
          a weight, and no difference with the same 6 clusters).
        - HERC is long only and fully invested, so short positions and a net or gross
          exposure do not apply.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "JNJ", "XOM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.portfolio.get_hierarchical_equal_risk_contribution_weights()[
            ["Weight", "Volatility", "Sharpe Ratio", "Risk Contribution", "Cluster"]
        ]
        ```

        Which returns:

        |           |   Weight |   Volatility |   Sharpe Ratio |   Risk Contribution |   Cluster |
        |:----------|---------:|-------------:|---------------:|--------------------:|----------:|
        | AAPL      |   0.2917 |       0.2786 |         0.5725 |              0.412  |         1 |
        | MSFT      |   0.3425 |       0.2571 |         0.6534 |              0.4348 |         1 |
        | JNJ       |   0.2645 |       0.1673 |         0.3884 |              0.1009 |         2 |
        | XOM       |   0.1014 |       0.2702 |         0.9524 |              0.0523 |         3 |
        | Portfolio |   1      |       0.1715 |         0.8592 |              1      |           |
        """
        check_option(
            "codependence", codependence, optimization_model.CODEPENDENCE_METHODS
        )
        validate_alpha(alpha)
        returns, expected_returns, covariance_matrix, risk_free_rate = self._get_inputs(
            period, include_benchmark, covariance, covariance_span
        )
        distance = optimization_model.get_codependence_distance(
            returns, covariance_matrix, codependence
        )
        similarity = (
            optimization_model.get_codependence_similarity(
                returns, covariance_matrix, codependence
            )
            if linkage_method == "dbht"
            else None
        )
        weights = optimization_model.get_hierarchical_equal_risk_contribution_weights(
            covariance_matrix,
            linkage_method,
            clusters,
            **self._get_constraints(
                covariance_matrix.index.tolist(),
                minimum_weight,
                maximum_weight,
                sector_bounds,
                country_bounds,
                look_through,
            ),
            distance=distance,
            returns=returns,
            risk_measure=risk_measure,
            alpha=alpha,
            minimum_acceptable_return=minimum_acceptable_return,
            within_clusters=within_clusters,
            cluster_criterion=cluster_criterion,
            similarity=similarity,
        )
        table = self._add_hierarchical_risk(
            self._weights_table(
                weights, expected_returns, covariance_matrix, risk_free_rate, rounding
            ),
            weights,
            returns,
            risk_measure,
            alpha,
            minimum_acceptable_return,
            rounding,
        )
        _, labels = optimization_model.get_hierarchical_clusters(
            covariance_matrix,
            linkage_method,
            clusters,
            distance=distance,
            cluster_criterion=cluster_criterion,
            similarity=similarity,
        )
        table["Cluster"] = pd.Series(labels + 1, index=covariance_matrix.index)
        return table

    @handle_errors
    def get_nested_clustered_optimization_weights(
        self,
        objective: str = "minimum_variance",
        linkage_method: str = "ward",
        clusters: int | None = None,
        cluster_criterion: str = "two_difference_gap",
        codependence: str = "pearson",
        period: str = "daily",
        covariance: str = "denoised",
        covariance_span: int = 180,
        expected_returns: str = "mean",
        expected_returns_span: int = 180,
        risk_measure: str = "variance",
        alpha: float = 0.05,
        minimum_acceptable_return: float | str = 0.0,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the Nested Clustered Optimization (NCO) weights, optimized within clusters of
        similar assets and then across the clusters.

        Nested Clustered Optimization (López de Prado, 2019) optimizes the weights within clusters of similar assets
        and then across the clusters. The assets are clustered by their correlations, the objective is optimized
        within every cluster, and then once more across the clusters, each cluster acting as one asset that holds its
        own optimal portfolio. Estimation noise in the covariance matrix mostly sits among correlated assets, which is
        what makes mean-variance weights unstable; by optimizing within and across clusters separately, the noise
        stays contained and the weights steadier out of sample.

        With W the matrix whose column k holds the optimal weights within cluster k, the clusters have the expected
        returns W'μ and the covariance matrix W'ΣW; the weights across the clusters v are optimal for those, and the
        weight of every asset is w = W v. With another risk measure than the variance, the minimum variance objective
        minimizes that measure of the historical returns and the risk parity objective equalizes its risk
        contributions, within the clusters and across them on the returns of the clusters' portfolios.

        Each asset's weight is its share of its cluster's portfolio times the share the cluster gets across clusters, so
        an asset with a low weight may simply belong to a cluster the optimizer gave little, and the cluster composition
        is the first thing to check. The within-cluster weights depend on the objective chosen for them, so the same
        assets can get different weights under another objective, and the expected returns enter only through that
        objective.

        For more information, see the following papers:

        - López de Prado, M. (2019). "A Robust Estimator of the Efficient Frontier." SSRN
          3469961.
        - López de Prado, M. (2020). "Machine Learning for Asset Managers." Cambridge
          University Press, chapter 7.

        Also known as: NCO, nested clustered optimisation.

        Referenced against:
        - Riskfolio-Lib, HCPortfolio (NCO): https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/hcportfolio.html#HCPortfolio.HCPortfolio

        Shares similar logic:
        - skfolio, NestedClustersOptimization: https://skfolio.org/generated/skfolio.optimization.NestedClustersOptimization.html
        - RiskLabAI, get_optimal_portfolio_weights_nco: https://github.com/RiskLabAI/RiskLabAI.py/blob/v3.2.0/src/RiskLabAI/optimization/nco.py#L49

        Args:
            objective (str, optional): The objective at both levels. Options are: "minimum_variance" (the lowest
                risk), "maximum_sharpe" (the highest Sharpe ratio), "risk_parity" (equal risk contribution).
                Defaults to "minimum_variance".
            linkage_method (str, optional): The linkage of the hierarchical clustering. Options are: "single"
                (single linkage), "complete" (complete linkage), "average" (average linkage), "ward" (Ward's
                method), "dbht" (the Directed Bubble Hierarchical Tree of Song, Di Matteo and Aste, 2012, whose own
                clusters are used without a number of clusters). Defaults to "ward".
            clusters (int | None, optional): The number of clusters. Defaults to None,
                chosen by the two-order difference of the gap statistic.
            cluster_criterion (str, optional): How the number of clusters is chosen when it is not given. Options
                are: "two_difference_gap" (the sharpest bend of the within-cluster dispersion, Yue, Wang and Wei,
                2008), "standardized_silhouette" (the highest mean over standard deviation of the silhouette
                coefficients, López de Prado, 2020), "onc" (the Optimal Number of Clusters algorithm of López de
                Prado and Lewis, 2019). Defaults to "two_difference_gap".
            codependence (str, optional): The codependence the assets are clustered on. The rank correlations depend
                only on the order of the returns, so a few extreme returns weigh less; the
                distance correlation and mutual information also capture non-linear co-movement.
                Options are: "pearson" (the linear correlation of the covariance matrix),
                "spearman" (the rank correlation of the returns, Spearman, 1904), "kendall" (the
                rank correlation τ_b of the returns, Kendall, 1938), "gerber" (co-movements
                beyond half a standard deviation, Gerber et al., 2022), "detoned" (the
                correlation without the market component, López de Prado, 2020), "distance" (the
                distance correlation, Székely et al., 2007, through √(1 - dCor)),
                "mutual_information" (through the variation of information, Meilă, 2007),
                "lower_tail" (how often two assets fall into their lowest 5% of returns
                together, through -ln λ), "absolute_angular" (|ρ| through √(1 - |ρ|), López de
                Prado, 2020), "squared_angular" (ρ² through √(1 - ρ²), López de Prado, 2020),
                "gnpr" (the rank co-movement and the difference between the return
                distributions, θ = 0.5, Marti et al., 2016). Defaults to "pearson".
            period (str, optional): The frequency of the returns. Options are: "daily" (daily returns), "weekly"
                (weekly returns), "monthly" (monthly returns), "quarterly" (quarterly returns), "yearly" (yearly
                returns). Defaults to "daily".
            covariance (str, optional): The estimator of the covariance matrix, which also gives the correlations
                that are clustered: "denoised" (the eigenvalues of the correlation matrix that random returns could
                produce averaged, Laloux et al., 2000). Options are: "sample" (the sample covariance, ddof=1),
                "ledoit_wolf" (shrunk towards the scaled identity, Ledoit and Wolf, 2004),
                "ledoit_wolf_constant_correlation" (shrunk towards the average correlation, Ledoit and Wolf, 2004),
                "ledoit_wolf_single_factor" (shrunk towards the covariance that the benchmark as a single factor
                implies, Ledoit and Wolf, 2003), "oas" (Oracle Approximating Shrinkage, Chen et al., 2010), "shrunk"
                (a fixed 10% towards the scaled identity), "semicovariance" (the co-movement below a zero return,
                Estrada, 2008), "exponential" (exponentially weighted, recent periods weigh most, RiskMetrics),
                "denoised" (the eigenvalues of the correlation matrix that random returns could produce averaged,
                Laloux et al., 2000), "denoised_spectral" (those eigenvalues set to zero), "denoised_shrink" (the
                noise correlations shrunk towards their diagonal, López de Prado, 2020), "gerber" (co-movements
                beyond half a standard deviation, Gerber et al., 2022), "factor" (the covariance of the Fama and
                French five factor model with OLS loadings, Fama and French, 1993), "minimum_covariance_determinant"
                (the reweighted covariance of the half of the periods with the smallest covariance determinant,
                robust to outliers, Rousseeuw and Van Driessen, 1999), "jlogo" (the sparse inverse covariance on the
                TMFG planar graph of the correlations, Barfuss et al., 2016), "geodesic" (10% towards the scaled
                identity along the geodesic of the positive definite matrices, Bhatia, 2007), "regime_adjusted_ew"
                (exponentially weighted with a half-life of 40 periods, rescaled by the recent realized against
                predicted risk, Paleologo, 2025), "nercome" (eigenvectors from one part of the periods and the
                variances along them from the other, averaged over random splits, Lam, 2016), "ccc_garch" (the
                next-period covariance of GARCH(1, 1) volatilities with constant correlations, Bollerslev, 1990),
                "mm" (the robust MM-estimator, Maronna et al., 2019), "rocke" (Rocke's robust S-estimator, Maronna
                et al., 2019). Defaults to "denoised".
            covariance_span (int, optional): The span in periods of the exponentially weighted covariance; the
                weight of a period halves after about span / 2.9 periods. Defaults to 180.
            expected_returns (str, optional): The estimator of the expected returns of the "maximum_sharpe"
                objective. Options are: "mean" (the historical average), "geometric" (the compounded average),
                "exponential" (the exponentially weighted average, recent periods weigh most),
                "exponential_geometric" (that average compounded over a year), "capm" (the returns the Capital Asset
                Pricing Model implies from each asset's beta to the benchmark, Sharpe, 1964), "bayes_stein" (the
                averages shrunk towards that of the minimum variance portfolio, Jorion, 1986), "james_stein" (the
                averages shrunk towards their grand mean, James and Stein, 1961), "bodnar_okhrin_parolya" (the
                averages and their grand mean combined with optimal weights, Bodnar, Okhrin and Parolya, 2019).
                Defaults to "mean".
            expected_returns_span (int, optional): The span in periods of the exponentially weighted expected
                returns. Defaults to 180.
            risk_measure (str, optional): The risk measure of the minimum variance and risk parity objectives (see
                get_mean_risk_weights); the volatility gives the weights of the variance, and the maximum Sharpe
                ratio takes the variance only. Options are: "variance" (of the covariance matrix), "volatility" (of
                the covariance matrix), "mad" (mean absolute deviation, Konno and Yamazaki, 1991), "semideviation"
                (below the minimum acceptable return), "lower_partial_moment" (first order), "worst_realization"
                (the worst return), "gini_mean_difference" (Yitzhaki, 1982), "tail_gini" (Furman et al., 2017),
                "range" (the best minus the worst return), "cvar_range" (the CVaR of the losses and of the gains),
                "tail_gini_range" (the Tail Gini of the losses and of the gains), "ulcer_index" (of the uncompounded
                cumulative return), "cvar" (Rockafellar and Uryasev, 2002), "cdar" (Chekhlov et al., 2005). Defaults
                to "variance".
            alpha (float, optional): The tail probability of the CVaR, CDaR, CVaR
                range and Tail Gini measures, e.g. 0.05 for the worst 5% of periods.
                Defaults to 0.05.
            minimum_acceptable_return (float | str, optional): The threshold of the semideviation and the lower
                partial moment, as a return per period of the chosen frequency, or "mean" for each asset's average
                return. Defaults to 0.
            include_benchmark (bool, optional): Whether to include the benchmark as an
                asset. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per asset and for the portfolio, the Weight, Expected Return,
            Volatility, Sharpe Ratio and Risk Contribution, with a risk measure of the
            returns that measure per period (e.g. "MAD"), and the Cluster of every asset
            (numbered from 1). Returns and volatilities are annualized.

        Notes:
        - Both levels are long only and fully invested. Weight, sector and country
          bounds and a net or gross exposure do not apply: the weight of an asset is the
          product of its weight within its cluster and the cluster's weight, from two
          separate problems, so a bound on it is not a constraint either problem can
          hold.
        - With the maximum Sharpe ratio objective, a cluster without an asset whose expected
          return exceeds the risk free rate holds its minimum variance portfolio. Across the
          clusters, at least one cluster needs an expected return above it.
        - The paper clusters with k-means and solves both levels without bounds,
          allowing short positions. Here the clustering is hierarchical, as in HERC.
        - The clusters are found as in `get_hierarchical_equal_risk_contribution_weights` (correlation distance, Ward
          linkage, the number of clusters from the two-order difference of the gap statistic) and the covariance
          matrix is denoised by default, as in the paper.
        - With another risk measure than the variance, the objectives follow Riskfolio-Lib's HCPortfolio.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "JNJ", "XOM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.portfolio.get_nested_clustered_optimization_weights()[
            ["Weight", "Volatility", "Sharpe Ratio", "Risk Contribution", "Cluster"]
        ]
        ```

        Which returns:

        |           |   Weight |   Volatility |   Sharpe Ratio |   Risk Contribution |   Cluster |
        |:----------|---------:|-------------:|---------------:|--------------------:|----------:|
        | AAPL      |   0.1081 |       0.2786 |         0.5725 |              0.1106 |         1 |
        | MSFT      |   0.1388 |       0.2571 |         0.6534 |              0.1362 |         1 |
        | JNJ       |   0.575  |       0.1673 |         0.3884 |              0.575  |         3 |
        | XOM       |   0.1782 |       0.2702 |         0.9524 |              0.1782 |         2 |
        | Portfolio |   1      |       0.1366 |         0.9061 |              1      |           |
        """
        check_option(
            "codependence", codependence, optimization_model.CODEPENDENCE_METHODS
        )
        validate_alpha(alpha)
        returns, expected, covariance_matrix, risk_free_rate = self._get_inputs(
            period,
            include_benchmark,
            covariance,
            covariance_span,
            expected_returns,
            expected_returns_span,
        )
        distance = optimization_model.get_codependence_distance(
            returns, covariance_matrix, codependence
        )
        similarity = (
            optimization_model.get_codependence_similarity(
                returns, covariance_matrix, codependence
            )
            if linkage_method == "dbht"
            else None
        )
        weights = optimization_model.get_nested_clustered_optimization_weights(
            expected,
            covariance_matrix,
            objective,
            risk_free_rate,
            linkage_method,
            clusters,
            distance=distance,
            returns=returns,
            risk_measure=risk_measure,
            alpha=alpha,
            minimum_acceptable_return=minimum_acceptable_return,
            cluster_criterion=cluster_criterion,
            similarity=similarity,
        )
        table = self._add_hierarchical_risk(
            self._weights_table(
                weights, expected, covariance_matrix, risk_free_rate, rounding
            ),
            weights,
            returns,
            risk_measure,
            alpha,
            minimum_acceptable_return,
            rounding,
        )
        _, labels = optimization_model.get_hierarchical_clusters(
            covariance_matrix,
            linkage_method,
            clusters,
            distance=distance,
            cluster_criterion=cluster_criterion,
            similarity=similarity,
        )
        table["Cluster"] = pd.Series(labels + 1, index=covariance_matrix.index)
        return table

    @handle_errors
    def get_inverse_volatility_weights(
        self,
        period: str = "daily",
        covariance: str = "sample",
        covariance_span: int = 180,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate inverse volatility weights: each asset's weight is proportional to one over
        its volatility, $$w_i = (1 / sigma_i) / sum(j=1..N, 1 / sigma_j)$$.

        Inverse volatility weighting gives every asset a weight proportional to one over its volatility, so the calmer
        assets get more weight and the volatile ones less. It answers how to spread a portfolio so that no single
        volatile asset dominates its risk, without estimating expected returns or correlations, the inputs that make
        mean-variance optimization unstable.

        The formula for the inverse volatility weights is as follows:

        - w_i = (1 / sigma_i) / sum(j=1..N, 1 / sigma_j)

        Where $$sigma_i$$ is the volatility of asset i, the square root of the diagonal of the covariance matrix from the
        chosen estimator and frequency, and N the number of assets, so the weights are positive and sum to one. Next to
        each weight the table shows the asset's expected return, volatility, Sharpe ratio and its share of the
        portfolio's risk, and a Portfolio row with the same for the whole portfolio.

        Maillard, Roncalli and Teïletche (2010) show that the portfolio in which every asset contributes the same to the
        risk, the risk parity (equal risk contribution) portfolio, equals the inverse volatility portfolio when all
        correlations between the assets are the same, which is why it is also called naive risk parity. A portfolio of a
        bond fund with a volatility of 0.05 and a stock fund with 0.20 puts 80% in the bond fund, so each holds a
        similar share of the risk only as long as the two are about as correlated with each other as the pair would be
        with any third asset.

        The method ignores the correlations: two highly correlated assets each get their full weight, so together they
        carry more of the risk than their weights suggest, and an asset that diversifies the others gets no credit for
        it. The risk contribution column shows how far the actual risk shares are from equal, and the risk parity
        weights correct for it with the full covariance matrix. Volatility is estimated from the past, so an asset that
        was calm before a shock gets a large weight just before it turns volatile; a shrinkage or exponentially weighted
        covariance estimator reacts differently. The minimum variance weights and the mean-risk weights of the same
        module are optimized alternatives.

        For more information, see the following paper:

        - Maillard, S., Roncalli, T. and Teïletche, J. (2010). "The Properties of Equally Weighted Risk Contribution
          Portfolios." The Journal of Portfolio Management, 36(4), 60-70.
          https://doi.org/10.3905/jpm.2010.36.4.060

        Also known as: naive risk parity, volatility weighting.

        Shares similar logic:
        - skfolio, InverseVolatility: https://skfolio.org/generated/skfolio.optimization.InverseVolatility.html

        Args:
            period (str, optional): The frequency of the returns. Options are: "daily" (daily returns), "weekly"
                (weekly returns), "monthly" (monthly returns), "quarterly" (quarterly returns), "yearly" (yearly
                returns). Defaults to "daily".
            covariance (str, optional): The estimator of the covariance matrix. The shrinkage and denoised
                estimators stabilize the weights when there are many assets compared to the number of periods.
                Options are: "sample" (the sample covariance, ddof=1), "ledoit_wolf" (shrunk towards the scaled
                identity, Ledoit and Wolf, 2004), "ledoit_wolf_constant_correlation" (shrunk towards the average
                correlation, Ledoit and Wolf, 2004), "ledoit_wolf_single_factor" (shrunk towards the covariance that
                the benchmark as a single factor implies, Ledoit and Wolf, 2003), "oas" (Oracle Approximating
                Shrinkage, Chen et al., 2010), "shrunk" (a fixed 10% towards the scaled identity), "semicovariance"
                (the co-movement below a zero return, Estrada, 2008), "exponential" (exponentially weighted, recent
                periods weigh most, RiskMetrics), "denoised" (the eigenvalues of the correlation matrix that random
                returns could produce averaged, Laloux et al., 2000), "denoised_spectral" (those eigenvalues set to
                zero), "denoised_shrink" (the noise correlations shrunk towards their diagonal, López de Prado,
                2020), "gerber" (co-movements beyond half a standard deviation, Gerber et al., 2022), "factor" (the
                covariance of the Fama and French five factor model with OLS loadings, Fama and French, 1993),
                "minimum_covariance_determinant" (the reweighted covariance of the half of the periods with the
                smallest covariance determinant, robust to outliers, Rousseeuw and Van Driessen, 1999), "jlogo" (the
                sparse inverse covariance on the TMFG planar graph of the correlations, Barfuss et al., 2016),
                "geodesic" (10% towards the scaled identity along the geodesic of the positive definite matrices,
                Bhatia, 2007), "regime_adjusted_ew" (exponentially weighted with a half-life of 40 periods, rescaled
                by the recent realized against predicted risk, Paleologo, 2025), "nercome" (eigenvectors from one
                part of the periods and the variances along them from the other, averaged over random splits, Lam,
                2016), "ccc_garch" (the next-period covariance of GARCH(1, 1) volatilities with constant
                correlations, Bollerslev, 1990), "mm" (the robust MM-estimator, Maronna et al., 2019), "rocke"
                (Rocke's robust S-estimator, Maronna et al., 2019). Defaults to "sample".
            covariance_span (int, optional): The span in periods of the exponentially weighted covariance; the
                weight of a period halves after about span / 2.9 periods. Defaults to 180.
            include_benchmark (bool, optional): Whether to include the benchmark as an
                asset. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per asset and for the portfolio, the Weight, Expected Return,
            Volatility, Sharpe Ratio and Risk Contribution.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "JNJ", "XOM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.portfolio.get_inverse_volatility_weights()
        ```

        Which returns:

        |           |   Weight |   Expected Return |   Volatility |   Sharpe Ratio |   Risk Contribution |
        |:----------|---------:|------------------:|-------------:|---------------:|--------------------:|
        | AAPL      |   0.2092 |            0.1933 |       0.2786 |         0.5727 |              0.3023 |
        | MSFT      |   0.2267 |            0.2017 |       0.2572 |         0.6532 |              0.2743 |
        | JNJ       |   0.3484 |            0.0984 |       0.1673 |         0.3867 |              0.2083 |
        | XOM       |   0.2157 |            0.291  |       0.2702 |         0.9522 |              0.2152 |
        | Portfolio |   1      |            0.1832 |       0.1491 |         1.0028 |              1      |
        """
        _, expected_returns, covariance_matrix, risk_free_rate = self._get_inputs(
            period, include_benchmark, covariance, covariance_span
        )
        weights = optimization_model.get_inverse_volatility_weights(covariance_matrix)
        return self._weights_table(
            weights, expected_returns, covariance_matrix, risk_free_rate, rounding
        )

    @handle_errors
    def get_maximum_omega_weights(
        self,
        minimum_acceptable_return: float = 0.0,
        period: str = "daily",
        expected_returns: str = "mean",
        expected_returns_span: int = 180,
        minimum_weight: float | dict[str, float] = 0.0,
        maximum_weight: float | dict[str, float] = 1.0,
        sector_bounds: dict[str, tuple[float, float]] | None = None,
        country_bounds: dict[str, tuple[float, float]] | None = None,
        net_exposure: float = 1.0,
        gross_exposure: float | None = None,
        current_weights: dict[str, float] | None = None,
        maximum_turnover: float | None = None,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
        *,
        look_through: bool = False,
    ) -> pd.DataFrame:
        """
        Calculate the weights of the portfolio with the highest Omega ratio over the historical
        returns: the gains above a minimum acceptable return divided by the losses below it.

        The maximum Omega portfolio is the mix of assets whose returns above a minimum acceptable return, zero by
        default, most outweigh its shortfalls below it. It maximizes the Omega ratio of Keating and Shadwick (2002), the
        gains above that return divided by the losses below it, which uses the whole return distribution instead of its
        mean and variance, so it rewards positive skew and penalizes fat left tails that a Sharpe ratio overlooks.

        With $$tau$$ the minimum acceptable return, $$Omega(w) = 1 + (bar(r)' * w - tau) / E(max(0, tau - r_t' * w))$$.
        This ratio is maximized exactly as a linear programme with the Charnes-Cooper
        transformation: with $$y = kappa * w$$ and $$kappa > 0$$, maximize $$bar(r)' * y - tau * kappa$$ subject to
        $$sum(t=1..T, max(0, tau * kappa - r_t' * y)) / T = 1$$ and the weight constraints, then $$w = y / kappa$$.

        An Omega ratio of one means the average return equals the minimum acceptable return, and a ratio above one means
        the average return is above it, the more so the more the returns above that level outweigh the shortfalls below
        it. The weights are the mix with the highest ratio over the historical returns, so a high ratio can rest on a
        few large gains above the minimum acceptable return, and the downside the portfolio leaves should be checked
        separately.

        For more information, see the following papers:

        - Keating, C. and Shadwick, W. F. (2002). "A Universal Performance Measure."
          Journal of Performance Measurement, 6(3), 59-84.
        - Kapsos, M., Christofides, N. and Rustem, B. (2014). "Worst-Case Robust Omega
          Ratio." European Journal of Operational Research, 234(2), 499-507.

        Also known as: Omega optimization, maximum gain-loss ratio.

        Referenced against:
        - Riskfolio-Lib, Portfolio.optimization (first lower partial moment): https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/portfolio.html#Portfolio.Portfolio.optimization

        Args:
            minimum_acceptable_return (float, optional): The threshold between gains and
                losses, as a return per period of the chosen frequency (e.g. 0.0002 a day).
                Defaults to 0.
            period (str, optional): The frequency of the returns. Options are: "daily" (daily returns), "weekly"
                (weekly returns), "monthly" (monthly returns), "quarterly" (quarterly returns), "yearly" (yearly
                returns). Defaults to "daily".
            expected_returns (str, optional): The estimator of the expected returns. Options are: "mean" (the
                historical average), "geometric" (the compounded average), "exponential" (the exponentially weighted
                average, recent periods weigh most), "exponential_geometric" (that average compounded over a year),
                "capm" (the returns the Capital Asset Pricing Model implies from each asset's beta to the benchmark,
                Sharpe, 1964), "bayes_stein" (the averages shrunk towards that of the minimum variance portfolio,
                Jorion, 1986), "james_stein" (the averages shrunk towards their grand mean, James and Stein, 1961),
                "bodnar_okhrin_parolya" (the averages and their grand mean combined with optimal weights, Bodnar,
                Okhrin and Parolya, 2019). Defaults to "mean".
            expected_returns_span (int, optional): The span in periods of the exponentially weighted expected
                returns. Defaults to 180.
            minimum_weight (float | dict[str, float], optional): The lowest weight of
                every asset, or per asset, e.g. {"AAPL": 0.05} (the others keep 0); a
                negative value allows short positions. Defaults to 0.
            maximum_weight (float | dict[str, float], optional): The highest weight of
                every asset, or per asset, e.g. {"AAPL": 0.3} (the others keep 1).
                Defaults to 1.
            sector_bounds (dict[str, tuple[float, float]] | None, optional): The minimum
                and maximum total weight per sector, e.g. {"Technology": (0, 0.4)}, with
                the sector of each asset from its company profile. Defaults to None.
            country_bounds (dict[str, tuple[float, float]] | None, optional): The minimum
                and maximum total weight per country, named in full or by its two-letter
                code, e.g. {"United States": (0, 0.6)}, with the country of each asset
                from its company profile. Defaults to None.
            net_exposure (float, optional): The sum of the weights: 1 for a fully invested
                portfolio, 0 for a market neutral one. The rest, 1 minus the net exposure,
                is a Cash row at the risk free rate (negative when borrowed above one),
                which the Portfolio's Expected Return and Sharpe Ratio include. Defaults to
                1.
            gross_exposure (float | None, optional): The highest sum of the absolute
                weights, which limits the leverage of a long-short portfolio, e.g. 1.6 for
                a 130/30 portfolio. Defaults to None, no limit.
            current_weights (dict[str, float] | None, optional): The weights held now,
                e.g. {"AAPL": 0.5, "MSFT": 0.5} (an asset left out is not held), which
                the turnover is measured from; they add a Turnover column, |w_i - w0_i|
                per asset and its sum for the portfolio. Defaults to None, which uses
                the latest weights of the Portfolio the Toolkit came from when a maximum
                turnover needs them.
            maximum_turnover (float | None, optional): The highest turnover
                Σ |w_i - w0_i| from the current weights, e.g. 0.2 to trade at most 10%
                of the portfolio each way. Defaults to None, no limit.
            include_benchmark (bool, optional): Whether to include the benchmark as an
                asset. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.
            look_through (bool, optional): Whether the sector and country bounds count
                a fund by what it holds, its sector or country weights as
                `get_look_through_exposure` shows them, instead of by its profile, which
                holds the sector of its manager and the country it is registered in. Passed
                by name. Defaults to False.

        Returns:
            pd.DataFrame: Per asset and for the portfolio, the Weight, Expected Return,
            Volatility, Sharpe Ratio and Risk Contribution, with the Omega Ratio of every
            asset on its own and of the portfolio.

        Notes:
        - Some portfolio within the constraints needs an average return above the minimum
          acceptable return; otherwise no Omega ratio is above one and the method returns
          an error that says so.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "JNJ", "XOM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.portfolio.get_maximum_omega_weights()[
            ["Weight", "Expected Return", "Volatility", "Risk Contribution", "Omega Ratio"]
        ]
        ```

        Which returns:

        |           |   Weight |   Expected Return |   Volatility |   Risk Contribution |   Omega Ratio |
        |:----------|---------:|------------------:|-------------:|--------------------:|--------------:|
        | AAPL      |   0.0594 |            0.1932 |       0.2786 |              0.0615 |        1.1306 |
        | MSFT      |   0.2822 |            0.2017 |       0.2571 |              0.2875 |        1.1459 |
        | JNJ       |   0.2697 |            0.0987 |       0.1673 |              0.1258 |        1.1083 |
        | XOM       |   0.3887 |            0.2911 |       0.2702 |              0.5251 |        1.1954 |
        | Portfolio |   1      |            0.2082 |       0.1551 |              1      |        1.2567 |
        """
        returns, expected, covariance, risk_free_rate = self._get_inputs(
            period,
            include_benchmark,
            expected_returns=expected_returns,
            expected_returns_span=expected_returns_span,
        )
        # The numerator of the ratio takes the expected returns per period; the losses
        # in its denominator are those of the historical returns.
        expected_per_period = expected / self._get_periods_per_year(
            period, returns.index
        )
        current = self._get_current_weights(
            current_weights, returns.columns.tolist(), maximum_turnover is not None
        )
        weights = optimization_model.get_maximum_omega_weights(
            returns,
            minimum_acceptable_return,
            **self._get_constraints(
                returns.columns.tolist(),
                minimum_weight,
                maximum_weight,
                sector_bounds,
                country_bounds,
                look_through,
            ),
            net_exposure=net_exposure,
            gross_exposure=gross_exposure,
            current_weights=current,
            maximum_turnover=maximum_turnover,
            expected_returns=expected_per_period,
        )
        table = self._weights_table(
            weights, expected, covariance, risk_free_rate, rounding
        )
        # Ω = 1 + (μ - τ) / E[max(0, τ - r)], the ratio the optimizer maximizes, which
        # without losses below τ is undefined (NaN).
        with_portfolio = returns.assign(**{PORTFOLIO_TICKER: returns @ weights})
        shortfall = (minimum_acceptable_return - with_portfolio).clip(lower=0).mean()
        mean = expected_per_period.copy()
        mean[PORTFOLIO_TICKER] = expected_per_period @ weights
        table["Omega Ratio"] = 1 + (mean - minimum_acceptable_return) / shortfall.where(
            shortfall > 0
        )
        return self._round(self._add_turnover(table, weights, current), rounding)

    @handle_errors
    def get_mean_risk_weights(
        self,
        risk_measure: Literal[
            "mad",
            "semideviation",
            "lower_partial_moment",
            "worst_realization",
            "gini_mean_difference",
            "tail_gini",
            "range",
            "cvar_range",
            "tail_gini_range",
            "ulcer_index",
            "cvar",
            "cdar",
            "maximum_drawdown",
            "average_drawdown",
        ] = "mad",
        objective: str = "minimum_risk",
        target_return: float | None = None,
        alpha: float = 0.05,
        minimum_acceptable_return: float | str = 0.0,
        period: str = "daily",
        expected_returns: str = "mean",
        expected_returns_span: int = 180,
        minimum_weight: float | dict[str, float] = 0.0,
        maximum_weight: float | dict[str, float] = 1.0,
        sector_bounds: dict[str, tuple[float, float]] | None = None,
        country_bounds: dict[str, tuple[float, float]] | None = None,
        net_exposure: float = 1.0,
        gross_exposure: float | None = None,
        current_weights: dict[str, float] | None = None,
        maximum_turnover: float | None = None,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
        *,
        look_through: bool = False,
    ) -> pd.DataFrame:
        """
        Calculate the weights of a mean-risk portfolio with a risk measure other than the
        volatility.

        A mean-risk portfolio is the portfolio with the lowest risk, the lowest risk at a target return or above, or the
        highest ratio of the average excess return to the risk. Mean-variance analysis measures risk by the variance;
        the mean-risk portfolios keep its trade-off between expected return and risk and measure the risk of the
        historical portfolio returns in another way. Measures that only count losses leave upside swings unpenalized,
        the dispersion measures count deviations in proportion to their size rather than their square, and the
        drawdown measures penalize deep and long falls.

        There are two objectives. The minimum risk portfolio minimizes the risk measure, with at least a target
        expected return when one is given. The maximum ratio portfolio maximizes the expected excess return over the risk measure,
        with the transformation of Charnes and Cooper (1962) that turns the ratio into a problem of the same kind as
        the minimum risk one; with the volatility as the measure, it would be the maximum Sharpe ratio portfolio.

        The Mean-MAD Optimization weighs the expected return of a portfolio against its Mean Absolute Deviation, the
        average absolute deviation of the portfolio returns from their mean. Konno and Yamazaki (1991) proposed this
        measure as the risk of a portfolio model that a linear programme solves, so that large portfolios can be optimized
        as linear programmes, and showed that it gives the mean-variance portfolios when returns are normally distributed.

        The formula for the Mean Absolute Deviation starts from the return $$X_t$$ of the portfolio in each of the T
        periods, with $$w_i$$ the weight and $$r_{i,t}$$ the return of asset i of the N assets, and $$mu_p$$ their
        average:

        - X_t = sum(i=1..N, w_i * r_{i,t})
        - MAD = sum(t=1..T, abs(X_t - mu_p)) / T

        Each deviation counts in proportion to its size, so single extreme periods weigh less than in the variance,
        and gains count as much as losses.

        The Mean-Semideviation Optimization weighs the expected return of a portfolio against its Semideviation, the
        deviation of the portfolio returns below a minimum acceptable return: the downside risk that Markowitz (1959)
        proposed as the semivariance and that Estrada (2008) made practical for portfolio optimization. Returns above the
        threshold do not count, so the portfolio is not penalized for its upside.

        The formula for the Semideviation starts from the return $$X_t$$ of the portfolio in each of the T periods, with
        $$w_i$$ the weight and $$r_{i,t}$$ the return of asset i of the N assets, and the minimum acceptable return
        $$tau$$:

        - X_t = sum(i=1..N, w_i * r_{i,t})
        - SD = sqrt(sum(t=1..T, min(X_t - tau, 0)^2) / T)

        With the average return $$mu_p$$ of the portfolio as the threshold rather than a fixed $$tau$$, the Semideviation
        divides by $$T - 1$$:

        - SD = sqrt(sum(t=1..T, min(X_t - mu_p, 0)^2) / (T - 1))

        The squares make deep losses weigh most. A threshold of zero penalizes losses only, and the mean as the
        threshold penalizes every period below average, whose square is about half the variance for symmetric returns.

        The Mean-LPM Optimization weighs the expected return of a portfolio against its Lower Partial Moment, the first
        lower partial moment of the portfolio returns: the average shortfall below a minimum acceptable return (Bawa,
        1975). It counts how much the portfolio falls short of the threshold on average, and nothing for the periods above
        it.

        The formula for the Lower Partial Moment starts from the return $$X_t$$ of the portfolio in each of the T periods,
        with $$w_i$$ the weight and $$r_{i,t}$$ the return of asset i of the N assets, and the minimum acceptable return
        $$tau$$:

        - X_t = sum(i=1..N, w_i * r_{i,t})
        - LPM = sum(t=1..T, max(tau - X_t, 0)) / T

        A shortfall counts in proportion to its size rather than its square, so the portfolio that minimizes it accepts an
        occasional deep loss in exchange for fewer small ones.

        The Mean-Worst Realization Optimization weighs the expected return of a portfolio against its Worst Realization,
        the largest loss of the portfolio over the sample: the minimax rule of Young (1998), which judges the portfolio by
        its single worst period.

        The formula for the Worst Realization starts from the return $$X_t$$ of the portfolio in each of the periods, with
        $$w_i$$ the weight and $$r_{i,t}$$ the return of asset i of the N assets, and takes the lowest of them with the
        sign turned:

        - X_t = sum(i=1..N, w_i * r_{i,t})
        - WR = -min(X_t)

        It is the most conservative of the mean-risk measures and rests on a single period, so the weights can change
        completely when another period becomes the worst; it suits an investor who must survive the worst case seen.

        The Mean-Gini Optimization weighs the expected return of a portfolio against its Gini Mean Difference, the average
        absolute difference between the portfolio returns of two periods (Yitzhaki, 1982). Shalit and Yitzhaki (1984)
        built a mean-Gini portfolio theory on it, which ranks portfolios consistently with expected utility for a wider
        set of return distributions than the variance does.

        The formula for the Gini Mean Difference starts from the return $$X_t$$ of the portfolio in each of the T periods,
        with $$w_i$$ the weight and $$r_{i,t}$$ the return of asset i of the N assets:

        - X_t = sum(i=1..N, w_i * r_{i,t})
        - GMD = sum(s=1..T, sum(t=1..T, abs(X_s - X_t))) / (T * (T - 1))

        It measures dispersion like the volatility, but with absolute rather than squared differences, so it is less
        sensitive to a few extreme periods; gains and losses count alike.

        The Mean-Tail Gini Optimization weighs the expected return of a portfolio against its Tail Gini, a loss measure of
        the worst $$alpha$$ share of the portfolio returns that, unlike the Conditional Value at Risk, also counts how far
        the losses within that tail spread out (Furman, Wang and Zitikis, 2017). The Tail Gini is a weighted sum of the
        Conditional Value at Risk at tail probabilities up to alpha, an ordered weighted average of the sorted returns
        (Cajas, 2021).

        The formula for the Tail Gini starts from the Conditional Value at Risk $$CVaR(alpha_j)$$ of the portfolio
        returns $$X_t$$, the sum of the weights $$w_i$$ times the returns $$r_{i,t}$$ of the N assets, at $$m = 100$$
        tail probabilities $$alpha_1$$ to $$alpha_m = alpha$$ spaced evenly from 0.0001, weighed with the coefficients
        $$c_j$$, the middle one for every j from 2 to $$m - 1$$:

        - X_t = sum(i=1..N, w_i * r_{i,t})
        - TG = sum(j=1..m, c_j * CVaR(alpha_j))
        - c_1 = alpha_2 * alpha_1 / alpha^2
        - c_j = (alpha_{j+1} - alpha_{j-1}) * alpha_j / alpha^2
        - c_m = (alpha_m - alpha_{m-1}) / alpha

        The worst returns within the tail weigh more than in the Conditional Value at Risk, so the portfolio that
        minimizes it avoids the assets behind the very worst periods.

        The Mean-Range Optimization weighs the expected return of a portfolio against its Range, the difference between
        the best and the worst return of the portfolio over the sample, the width of its returns (Cajas, 2021).

        The formula for the Range starts from the return $$X_t$$ of the portfolio in each of the periods, with $$w_i$$ the
        weight and $$r_{i,t}$$ the return of asset i of the N assets:

        - X_t = sum(i=1..N, w_i * r_{i,t})
        - Range = max(X_t) - min(X_t)

        It rests on two periods only and penalizes the best period as much as the worst, so it suits a search for
        steady returns rather than a protection against losses.

        The Mean-CVaR Range Optimization weighs the expected return of a portfolio against its Conditional Value at Risk
        Range, the Conditional Value at Risk of the losses plus that of the gains: the average of the worst $$alpha$$
        share of the returns subtracted from the average of the best $$alpha$$ share, a measure of the width of both tails
        (Cajas, 2021).

        The formula for the Conditional Value at Risk Range starts from the return $$X_t$$ of the portfolio in each of the
        T periods, with $$w_i$$ the weight and $$r_{i,t}$$ the return of asset i of the N assets, and the tail
        probabilities $$p_t$$ of the lowest returns and $$q_t$$ of the highest: $$1 / (alpha * T)$$ for each of the
        $$floor(alpha * T)$$ returns furthest in the tail, what is left of a total of 1 for the next one and zero for the
        others, with $$alpha$$ the tail probability:

        - X_t = sum(i=1..N, w_i * r_{i,t})
        - CVaR Range = sum(t=1..T, q_t * X_t) - sum(t=1..T, p_t * X_t)

        It sits between the Range, which takes a single period in each tail, and a dispersion measure of all periods;
        a narrow range means neither tail stretches far.

        The Mean-Tail Gini Range Optimization weighs the expected return of a portfolio against its Tail Gini Range, the
        Tail Gini of the losses plus that of the gains, the width of both tails of the portfolio returns with the most
        extreme returns in each weighing most (Cajas, 2021).

        The formula for the Tail Gini Range starts from the Tail Gini of the portfolio returns $$X_t$$, the sum of the
        weights $$w_i$$ times the returns $$r_{i,t}$$ of the N assets, and the Tail Gini of the returns with the sign
        turned, each a weighted sum of the Conditional Value at Risk at $$m = 100$$ tail probabilities $$alpha_1$$ to
        $$alpha_m = alpha$$ spaced evenly from 0.0001, with the coefficients $$c_j$$, the middle one for every j from 2
        to $$m - 1$$:

        - X_t = sum(i=1..N, w_i * r_{i,t})
        - TG Range = sum(j=1..m, c_j * (CVaR(X, alpha_j) + CVaR(-X, alpha_j)))
        - c_1 = alpha_2 * alpha_1 / alpha^2
        - c_j = (alpha_{j+1} - alpha_{j-1}) * alpha_j / alpha^2
        - c_m = (alpha_m - alpha_{m-1}) / alpha

        It penalizes extreme gains as much as extreme losses, with the most extreme returns weighing more.

        The Mean-Ulcer Optimization weighs the expected return of a portfolio against its Ulcer Index, the root mean
        square of the drawdowns of the uncompounded cumulative return of the portfolio (Martin and McCann, 1989). Squaring
        the drawdowns penalizes deep and long drawdowns most.

        The formula for the Ulcer Index starts from the uncompounded cumulative return $$Y_t$$ of the portfolio, with
        $$w_i$$ the weight and $$r_{i,s}$$ the return of asset i of the N assets in period s, and its drawdowns $$D_t$$
        below the running peak $$P_t$$, the highest Y up to t and at least zero:

        - Y_t = sum(s=1..t, sum(i=1..N, w_i * r_{i,s}))
        - D_t = P_t - Y_t
        - UI = sqrt(sum(t=1..T, D_t^2) / T)

        A portfolio that recovers quickly from its falls has a low Ulcer Index even with a volatile return.

        The Mean-CVaR Optimization weighs the expected return of a portfolio against its Conditional Value at Risk (CVaR),
        the average loss in the worst $$alpha$$ share of the periods, also called the expected shortfall. Rockafellar and
        Uryasev (2000) showed that minimizing the CVaR over the weights is a linear programme over the historical returns,
        which accounts for skewed and fat-tailed returns without a model of their distribution. The maximum ratio
        portfolio of the Mean-CVaR Optimization is the maximum STARR (stable tail adjusted return ratio) portfolio of
        Martin, Rachev and Siboulet (2003), the maximum Sharpe ratio portfolio with the tail loss in place of the
        volatility.

        The formula for the Conditional Value at Risk starts from the return $$X_t$$ of the portfolio in each of the T
        periods, with $$w_i$$ the weight and $$r_{i,t}$$ the return of asset i of the N assets, and takes, with $$alpha$$
        the tail probability, the value of the expression below at the $$zeta_0$$ that minimizes it, which is the Value at
        Risk:

        - X_t = sum(i=1..N, w_i * r_{i,t})
        - CVaR = zeta_0 + sum(t=1..T, max(0, -X_t - zeta_0)) / (alpha * T)

        The Conditional Value at Risk is a coherent measure of risk (Acerbi and Tasche, 2002): unlike the Value at Risk,
        the risk of a combination of portfolios is never more than the sum of their risks, so diversification is never
        penalized. It only looks at the losses in the tail, so with $$alpha = 0.05$$ it rests on one period in twenty and
        the weights move more from one sample to the next than those of the minimum variance portfolio.

        The Mean-CDaR Optimization weighs the expected return of a portfolio against its Conditional Drawdown at Risk
        (CDaR), the average of the worst $$alpha$$ share of the drawdowns of the uncompounded cumulative return of the
        portfolio (Chekhlov, Uryasev and Zabarankin, 2005): the Conditional Value at Risk applied to the drawdowns rather
        than to the returns. With alpha close to 0 the CDaR approaches the maximum drawdown, with $$alpha = 1$$ the
        average drawdown.

        The formula for the Conditional Drawdown at Risk starts from the uncompounded cumulative return $$Y_t$$ of the
        portfolio, with $$w_i$$ the weight and $$r_{i,s}$$ the return of asset i of the N assets in period s, and its
        drawdowns $$D_t$$ below the running peak $$P_t$$, the highest Y up to t and at least zero:

        - Y_t = sum(s=1..t, sum(i=1..N, w_i * r_{i,s}))
        - D_t = P_t - Y_t

        It takes, with $$alpha$$ the tail probability, the value of the expression below at the $$zeta_0$$ that minimizes
        it, which is the Drawdown at Risk:

        - CDaR = zeta_0 + sum(t=1..T, max(0, D_t - zeta_0)) / (alpha * T)

        It suits an investor or manager who is judged on drawdowns; consecutive drawdown periods belong to the same
        episode, so the tail rests on few independent falls.

        The Mean-Maximum Drawdown Optimization weighs the expected return of a portfolio against its Maximum Drawdown, the
        largest fall of the uncompounded cumulative return of the portfolio from a peak over the sample.

        The formula for the Maximum Drawdown starts from the uncompounded cumulative return $$Y_t$$ of the portfolio, with
        $$w_i$$ the weight and $$r_{i,s}$$ the return of asset i of the N assets in period s, and its drawdowns $$D_t$$
        below the running peak $$P_t$$, the highest Y up to t and at least zero:

        - Y_t = sum(s=1..t, sum(i=1..N, w_i * r_{i,s}))
        - D_t = P_t - Y_t
        - MDD = max(D_t)

        It describes a single episode, so the weights fit the worst fall of the sample and can change completely with
        another sample.

        The Mean-Average Drawdown Optimization weighs the expected return of a portfolio against its Average Drawdown, the
        average drawdown of the uncompounded cumulative return of the portfolio over all periods (Chekhlov, Uryasev and
        Zabarankin, 2005).

        The formula for the Average Drawdown starts from the uncompounded cumulative return $$Y_t$$ of the portfolio, with
        $$w_i$$ the weight and $$r_{i,s}$$ the return of asset i of the N assets in period s, and its drawdowns $$D_t$$
        below the running peak $$P_t$$, the highest Y up to t and at least zero, averaged over the T periods:

        - Y_t = sum(s=1..t, sum(i=1..N, w_i * r_{i,s}))
        - D_t = P_t - Y_t
        - ADD = sum(t=1..T, D_t) / T

        Every period under water counts, so it penalizes long drawdowns as much as deep ones and rests on more of the
        sample than the Maximum Drawdown.

        For more information, see the following papers:

        - Charnes, A. and Cooper, W. W. (1962). "Programming with Linear Fractional Functionals." Naval Research
          Logistics Quarterly, 9(3-4), 181-186.
        - Mean Absolute Deviation: Konno, H. and Yamazaki, H. (1991). "Mean-Absolute Deviation Portfolio Optimization
          Model and Its Applications to Tokyo Stock Market." Management Science, 37(5), 519-531.
        - Semideviation: Markowitz, H. (1959). "Portfolio Selection: Efficient Diversification of Investments." John
          Wiley & Sons, New York.
        - Semideviation: Estrada, J. (2008). "Mean-Semivariance Optimization: A Heuristic Approach." Journal of
          Applied Finance, 18(1), 57-72.
        - Lower Partial Moment: Bawa, V. S. (1975). "Optimal Rules for Ordering Uncertain Prospects." Journal of
          Financial Economics, 2(1), 95-121.
        - Worst Realization: Young, M. R. (1998). "A Minimax Portfolio Selection Rule with Linear Programming
          Solution." Management Science, 44(5), 673-683.
        - Gini Mean Difference: Yitzhaki, S. (1982). "Stochastic Dominance, Mean Variance, and Gini's Mean
          Difference." The American Economic Review, 72(1), 178-185.
        - Gini Mean Difference: Shalit, H. and Yitzhaki, S. (1984). "Mean-Gini, Portfolio Theory, and the Pricing of
          Risky Assets." The Journal of Finance, 39(5), 1449-1468.
        - Tail Gini: Furman, E., Wang, R. and Zitikis, R. (2017). "Gini-Type Measures of Risk and Variability: Gini
          Shortfall, Capital Allocations, and Heavy-Tailed Risks." Journal of Banking & Finance, 83, 70-84.
        - Tail Gini, Range, Conditional Value at Risk Range, Tail Gini Range: Cajas, D. (2021). "OWA Portfolio
          Optimization: A Disciplined Convex Programming Framework." SSRN Working Paper 3988927.
        - Ulcer Index: Martin, P. G. and McCann, B. B. (1989). "The Investor's Guide to Fidelity Funds." John Wiley &
          Sons, New York.
        - Conditional Value at Risk: Rockafellar, R. T. and Uryasev, S. (2000). "Optimization of Conditional
          Value-at-Risk." Journal of Risk, 2(3), 21-41.
        - Conditional Value at Risk, Conditional Drawdown at Risk: Rockafellar, R. T. and Uryasev, S. (2002).
          "Conditional Value-at-Risk for General Loss Distributions." Journal of Banking & Finance, 26(7), 1443-1471.
        - Conditional Value at Risk: Acerbi, C. and Tasche, D. (2002). "On the Coherence of Expected Shortfall."
          Journal of Banking & Finance, 26(7), 1487-1503.
        - Conditional Value at Risk: Martin, R. D., Rachev, S. T. and Siboulet, F. (2003). "Phi-Alpha Optimal
          Portfolios and Extreme Risk Management." Wilmott Magazine, November, 70-83.
        - Conditional Drawdown at Risk, Maximum Drawdown, Average Drawdown: Chekhlov, A., Uryasev, S. and Zabarankin,
          M. (2005). "Drawdown Measure in Portfolio Optimization." International Journal of Theoretical and Applied
          Finance, 8(1), 13-58.
        - Gini Mean Difference, Tail Gini, Tail Gini Range: Kelley, J. E. (1960). "The Cutting-Plane Method for
          Solving Convex Programs." Journal of the Society for Industrial and Applied Mathematics, 8(4), 703-712.
        - Gini Mean Difference, Tail Gini, Tail Gini Range: Ben-Ameur, W. and Neto, J. (2007). "Acceleration of
          Cutting-Plane and Column Generation Algorithms: Applications to Network Design." Networks, 49(1), 3-17.

        Also known as:
        - Mean Absolute Deviation: mean-MAD portfolio, Konno-Yamazaki model
        - Semideviation: mean-semideviation portfolio, mean-semivariance portfolio
        - Lower Partial Moment: mean-LPM portfolio
        - Worst Realization: minimax portfolio
        - Gini Mean Difference: mean-Gini portfolio
        - Ulcer Index: mean-Ulcer portfolio
        - Conditional Value at Risk: mean-CVaR portfolio, mean-expected shortfall portfolio, minimum CVaR portfolio,
          maximum STARR portfolio
        - Conditional Drawdown at Risk: mean-CDaR portfolio, minimum CDaR portfolio
        - Maximum Drawdown: minimum maximum drawdown portfolio
        - Average Drawdown: minimum average drawdown portfolio

        Referenced against:
        - skfolio, MeanRisk: https://skfolio.org/generated/skfolio.optimization.MeanRisk.html
        - Riskfolio-Lib, Portfolio.optimization: https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/portfolio.html#Portfolio.Portfolio.optimization
        - Riskfolio-Lib, Portfolio.owa_optimization (Tail Gini): https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/portfolio.html#Portfolio.Portfolio.owa_optimization

        Args:
            risk_measure (str, optional): The risk measure. Options are: "mad" (Mean Absolute Deviation, Konno and
                Yamazaki, 1991), "semideviation" (Semideviation, below the minimum acceptable return),
                "lower_partial_moment" (Lower Partial Moment, first order), "worst_realization" (Worst Realization,
                the worst return), "gini_mean_difference" (Gini Mean Difference, Yitzhaki, 1982), "tail_gini" (Tail
                Gini, Furman et al., 2017), "range" (Range, the best minus the worst return), "cvar_range"
                (Conditional Value at Risk Range, of the losses and of the gains), "tail_gini_range" (Tail Gini
                Range, of the losses and of the gains), "ulcer_index" (Ulcer Index, of the uncompounded cumulative
                return), "cvar" (Conditional Value at Risk, Rockafellar and Uryasev, 2002), "cdar" (Conditional
                Drawdown at Risk, Chekhlov et al., 2005), "maximum_drawdown" (Maximum Drawdown, of the uncompounded
                cumulative return), "average_drawdown" (Average Drawdown, of the uncompounded cumulative return).
                Defaults to "mad".
            objective (str, optional): Options are: "minimum_risk" (the lowest risk), "maximum_ratio" (the highest
                average excess return per unit of risk). Defaults to "minimum_risk".
            target_return (float | None, optional): The annualized expected return the
                minimum risk portfolio must at least have, e.g. 0.12 for 12%, with the cash of a
                net exposure other than one at the risk free rate. Defaults to None,
                no target.
            alpha (float, optional): The tail probability of the CVaR, the CVaR
                range, the CDaR and the Tail Gini measures, e.g. 0.05 for the worst 5% of
                periods (or drawdowns). Defaults to 0.05.
            minimum_acceptable_return (float | str, optional): The threshold of the semideviation and the lower
                partial moment, as a return per period of the chosen frequency (e.g. 0.0002 a day), or "mean" for
                each asset's average return. Defaults to 0.
            period (str, optional): The frequency of the returns. Options are: "daily" (daily returns), "weekly"
                (weekly returns), "monthly" (monthly returns), "quarterly" (quarterly returns), "yearly" (yearly
                returns). Defaults to "daily".
            expected_returns (str, optional): The estimator of the expected returns of the ratio and the target
                return. Options are: "mean" (the historical average), "geometric" (the compounded average),
                "exponential" (the exponentially weighted average, recent periods weigh most),
                "exponential_geometric" (that average compounded over a year), "capm" (the returns the Capital Asset
                Pricing Model implies from each asset's beta to the benchmark, Sharpe, 1964), "bayes_stein" (the
                averages shrunk towards that of the minimum variance portfolio, Jorion, 1986), "james_stein" (the
                averages shrunk towards their grand mean, James and Stein, 1961), "bodnar_okhrin_parolya" (the
                averages and their grand mean combined with optimal weights, Bodnar, Okhrin and Parolya, 2019).
                Defaults to "mean".
            expected_returns_span (int, optional): The span in periods of the exponentially weighted expected
                returns. Defaults to 180.
            minimum_weight (float | dict[str, float], optional): The lowest weight of
                every asset, or per asset, e.g. {"AAPL": 0.05} (the others keep 0); a
                negative value allows short positions. Defaults to 0.
            maximum_weight (float | dict[str, float], optional): The highest weight of
                every asset, or per asset, e.g. {"AAPL": 0.3} (the others keep 1).
                Defaults to 1.
            sector_bounds (dict[str, tuple[float, float]] | None, optional): The minimum
                and maximum total weight per sector, e.g. {"Technology": (0, 0.4)}, with
                the sector of each asset from its company profile. Defaults to None.
            country_bounds (dict[str, tuple[float, float]] | None, optional): The minimum
                and maximum total weight per country, named in full or by its two-letter
                code, e.g. {"United States": (0, 0.6)}, with the country of each asset
                from its company profile. Defaults to None.
            net_exposure (float, optional): The sum of the weights: 1 for a fully invested
                portfolio, 0 for a market neutral one (which needs a negative
                minimum_weight). At 0 the portfolio with the lowest CVaR holds nothing, so
                all weights are 0, and for the drawdown measures a net exposure of 0 is
                refused, as holding nothing has no drawdown. The rest, 1 minus the net
                exposure, is a Cash row at the risk free rate (negative when borrowed above
                one), which the Portfolio's Expected Return and Sharpe Ratio include.
                Defaults to 1.
            gross_exposure (float | None, optional): The highest sum of the absolute
                weights, which limits the leverage of a long-short portfolio, e.g. 1.6 for
                a 130/30 portfolio. Defaults to None, no limit.
            current_weights (dict[str, float] | None, optional): The weights held now,
                e.g. {"AAPL": 0.5, "MSFT": 0.5} (an asset left out is not held), which
                the turnover is measured from; they add a Turnover column, |w_i - w0_i|
                per asset and its sum for the portfolio. Defaults to None, which uses
                the latest weights of the Portfolio the Toolkit came from when a maximum
                turnover needs them.
            maximum_turnover (float | None, optional): The highest turnover
                Σ |w_i - w0_i| from the current weights, e.g. 0.2 to trade at most 10%
                of the portfolio each way. Defaults to None, no limit.
            include_benchmark (bool, optional): Whether to include the benchmark as an
                asset. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.
            look_through (bool, optional): Whether the sector and country bounds count
                a fund by what it holds, its sector or country weights as
                `get_look_through_exposure` shows them, instead of by its profile, which
                holds the sector of its manager and the country it is registered in. Passed
                by name. Defaults to False.

        Returns:
            pd.DataFrame: Per asset and for the portfolio, the Weight, Expected Return,
            Volatility, Sharpe Ratio and Risk Contribution (of the volatility), with the
            risk measure (per period, positive for a loss, named after it, e.g. "MAD")
            and its ratio (the average excess return per period over the measure, e.g.
            "MAD Ratio") of every asset on its own and of the portfolio.

        Notes:
        - The mean absolute deviation, the lower partial moment, the worst realization, the ranges, the CVaR range,
          the CVaR and the drawdown measures are solved exactly as linear programmes with HiGHS. The Gini mean
          difference and the Tail Gini measures are ordered weighted averages of the sorted returns, convex because
          their weights rise with the rank (Cajas, 2021), and are solved exactly with cutting planes (Kelley, 1960)
          stabilized as in Ben-Ameur and Neto (2007): every sorted order of the returns gives a linear lower bound of
          the measure, which is added where the linear programme's solution needs it. The semideviation and the
          Ulcer Index have continuous gradients and are minimized with SLSQP.
        - The maximum ratio maximizes $$mu' * y - r_f * sum(y)$$ subject to $$rho(y) <= 1$$ and the weight constraints,
          with $$y = kappa * w$$ and $$kappa > 0$$, then takes $$w = y / kappa$$ (Charnes and Cooper, 1962).
        - The risk measures are per period of the chosen frequency and not annualized;
          the drawdowns of the Ulcer Index, the CDaR and the maximum and average drawdown
          are those of the uncompounded cumulative return (the sum of the returns, as in
          Chekhlov, Uryasev and Zabarankin), which scales with the weights and keeps the
          problem linear, as in Riskfolio-Lib and skfolio: they are absolute drawdowns of
          a portfolio that keeps its invested amount constant. The compounded drawdowns
          of the risk module, relative to the peak value, are close for small drawdowns
          and smaller for large ones.
        - The CVaR and the CDaR are the values the linear programmes minimize: the average
          of the worst α share of the periods (or drawdowns), with a fraction of the
          boundary period when αT is not a whole number (Rockafellar and Uryasev,
          2002), as in the expected shortfall contributions.
        - Riskfolio-Lib's MAD is half of the mean absolute deviation and its lower partial
          moments divide by $$T - 1$$, and skfolio's lower partial moment is below the mean;
          those scale the measure but leave the weights the same. The Gini mean
          difference here is that of the Risk module, $$sum(i=1..T, sum(j=1..T, abs(X_i - X_j))) / (T * (T - 1))$$.
        - The target return is a lower bound on the expected return, as in skfolio's
          MeanRisk and Riskfolio-Lib: a target below the return of the minimum risk
          portfolio within the constraints gives that portfolio, and a target above the
          highest return the constraints allow raises an error that states that return.
        - The risk free rate is the Toolkit's, averaged over the returns and converted to
          a rate per period. For the maximum ratio, some portfolio within the constraints
          needs an average return above it; otherwise the method returns an error that
          says so.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "JNJ", "XOM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.portfolio.get_mean_risk_weights(objective="maximum_ratio")[["Weight", "Expected Return", "MAD", "MAD Ratio"]]
        ```

        Which returns:

        |           |   Weight |   Expected Return |    MAD |   MAD Ratio |
        |:----------|---------:|------------------:|-------:|------------:|
        | AAPL      |   0.0292 |            0.1932 | 0.0125 |      0.0507 |
        | MSFT      |   0.3378 |            0.2017 | 0.0118 |      0.0567 |
        | JNJ       |   0.1751 |            0.0987 | 0.0076 |      0.0338 |
        | XOM       |   0.4578 |            0.2911 | 0.0129 |      0.079  |
        | Portfolio |   1      |            0.2244 | 0.0078 |      0.0967 |
        """
        validate_alpha(alpha)
        check_option(
            "risk_measure", risk_measure, optimization_model.MEAN_RISK_MEASURES
        )
        returns, expected, covariance, risk_free_rate = self._get_inputs(
            period,
            include_benchmark,
            expected_returns=expected_returns,
            expected_returns_span=expected_returns_span,
        )
        # The ratio and the target return take the expected returns per period; the
        # risk measures are those of the historical returns.
        periods_per_year = self._get_periods_per_year(period, returns.index)
        expected_per_period = expected / periods_per_year
        risk_free_per_period = risk_free_rate / periods_per_year
        current = self._get_current_weights(
            current_weights, returns.columns.tolist(), maximum_turnover is not None
        )
        weights = optimization_model.get_mean_risk_weights(
            returns,
            risk_measure,
            objective,
            (
                target_return / periods_per_year
                - (1 - net_exposure) * risk_free_per_period
                if target_return is not None
                else None
            ),
            risk_free_per_period,
            alpha,
            minimum_acceptable_return,
            **self._get_constraints(
                returns.columns.tolist(),
                minimum_weight,
                maximum_weight,
                sector_bounds,
                country_bounds,
                look_through,
            ),
            net_exposure=net_exposure,
            gross_exposure=gross_exposure,
            current_weights=current,
            maximum_turnover=maximum_turnover,
            expected_returns=expected_per_period,
        )
        table = self._weights_table(
            weights, expected, covariance, risk_free_rate, rounding
        )

        name = optimization_model.MEAN_RISK_MEASURES[risk_measure]
        measure = optimization_model.get_mean_risk_measure(
            returns.assign(**{PORTFOLIO_TICKER: returns @ weights}),
            risk_measure,
            alpha,
            minimum_acceptable_return,
        )
        excess = expected_per_period - risk_free_per_period
        excess[PORTFOLIO_TICKER] = excess @ weights
        table[name] = measure
        # A risk measure of zero (or a gain as the measure) gives no ratio, not ±inf.
        table[f"{name} Ratio"] = excess / measure.where(measure > 0)
        return self._round(self._add_turnover(table, weights, current), rounding)

    @handle_errors
    def get_critical_line_weights(
        self,
        period: str = "daily",
        covariance: str = "sample",
        covariance_span: int = 180,
        expected_returns: str = "mean",
        expected_returns_span: int = 180,
        minimum_weight: float | dict[str, float] = 0.0,
        maximum_weight: float | dict[str, float] = 1.0,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the corner portfolios of the efficient frontier with the critical line
        algorithm of Markowitz (1956).

        The critical line algorithm of Markowitz (1956) finds the corner portfolios of the efficient frontier, the
        exact points where an asset enters or leaves the portfolio. Between two neighbouring corners the efficient
        weights move along a straight line, so the corners describe the whole long-only (or bounded) frontier without
        a grid of target returns. The minimum variance portfolio (the last corner) and the maximum Sharpe ratio
        portfolio follow from them exactly.

        Every efficient portfolio minimizes ½ w'Σw - λ μ'w subject to the weights summing to one and lying between
        their bounds, for some λ ≥ 0, the risk tolerance (the inverse of the risk aversion). The algorithm starts at
        the portfolio with the highest expected return (λ = ∞) and lowers λ. For the assets strictly between their
        bounds (the free assets F, the others B are at a bound) the first-order conditions are a linear system.

        The formula for the first-order conditions of the free assets is as follows:

        - Sigma_FF * w_F + gamma * e = lambda * mu_F - Sigma_FB * w_B
        - e' * w_F = 1 - e' * w_B

        Where e is a vector of ones and $$gamma$$ the multiplier of the budget constraint. The weights are therefore
        affine in λ until a free asset reaches a bound or the gradient (Σw)_j - λ μ_j + γ of a bound asset changes
        sign, which frees it. That λ is a corner. On the line between two corners the Sharpe ratio has a single
        stationary point, which gives the maximum Sharpe ratio portfolio in closed form.

        A corner is where an asset reaches a bound or leaves one, so the set of assets at their bounds changes only at
        corners. An asset that stays at a bound across many corners is held there by the constraints rather than by the
        estimates, and the frontier is read from the highest return corner down to the minimum variance corner.

        For more information, see the following papers:

        - Markowitz, H. (1956). "The Optimization of a Quadratic Function Subject to Linear
          Constraints." Naval Research Logistics Quarterly, 3(1-2), 111-133.
        - Bailey, D. H. and López de Prado, M. (2013). "An Open-Source Implementation of the
          Critical-Line Algorithm for Portfolio Optimization." Algorithms, 6(1), 169-196.

        Also known as: CLA, corner portfolios, turning points of the efficient frontier.

        Referenced against:
        - PyPortfolioOpt, CLA: https://pyportfolioopt.readthedocs.io/en/latest/OtherOptimizers.html#pypfopt.cla.CLA

        Args:
            period (str, optional): The frequency of the returns. Options are: "daily" (daily returns), "weekly"
                (weekly returns), "monthly" (monthly returns), "quarterly" (quarterly returns), "yearly" (yearly
                returns). Defaults to "daily".
            covariance (str, optional): The estimator of the covariance matrix. Options are: "sample" (the sample
                covariance, ddof=1), "ledoit_wolf" (shrunk towards the scaled identity, Ledoit and Wolf, 2004),
                "ledoit_wolf_constant_correlation" (shrunk towards the average correlation, Ledoit and Wolf, 2004),
                "ledoit_wolf_single_factor" (shrunk towards the covariance that the benchmark as a single factor
                implies, Ledoit and Wolf, 2003), "oas" (Oracle Approximating Shrinkage, Chen et al., 2010), "shrunk"
                (a fixed 10% towards the scaled identity), "semicovariance" (the co-movement below a zero return,
                Estrada, 2008), "exponential" (exponentially weighted, recent periods weigh most, RiskMetrics),
                "denoised" (the eigenvalues of the correlation matrix that random returns could produce averaged,
                Laloux et al., 2000), "denoised_spectral" (those eigenvalues set to zero), "denoised_shrink" (the
                noise correlations shrunk towards their diagonal, López de Prado, 2020), "gerber" (co-movements
                beyond half a standard deviation, Gerber et al., 2022), "factor" (the covariance of the Fama and
                French five factor model with OLS loadings, Fama and French, 1993), "minimum_covariance_determinant"
                (the reweighted covariance of the half of the periods with the smallest covariance determinant,
                robust to outliers, Rousseeuw and Van Driessen, 1999), "jlogo" (the sparse inverse covariance on the
                TMFG planar graph of the correlations, Barfuss et al., 2016), "geodesic" (10% towards the scaled
                identity along the geodesic of the positive definite matrices, Bhatia, 2007), "regime_adjusted_ew"
                (exponentially weighted with a half-life of 40 periods, rescaled by the recent realized against
                predicted risk, Paleologo, 2025), "nercome" (eigenvectors from one part of the periods and the
                variances along them from the other, averaged over random splits, Lam, 2016), "ccc_garch" (the
                next-period covariance of GARCH(1, 1) volatilities with constant correlations, Bollerslev, 1990),
                "mm" (the robust MM-estimator, Maronna et al., 2019), "rocke" (Rocke's robust S-estimator, Maronna
                et al., 2019). Defaults to "sample".
            covariance_span (int, optional): The span in periods of the exponentially weighted covariance; the
                weight of a period halves after about span / 2.9 periods. Defaults to 180.
            expected_returns (str, optional): The estimator of the expected returns. Options are: "mean" (the
                historical average), "geometric" (the compounded average), "exponential" (the exponentially weighted
                average, recent periods weigh most), "exponential_geometric" (that average compounded over a year),
                "capm" (the returns the Capital Asset Pricing Model implies from each asset's beta to the benchmark,
                Sharpe, 1964), "bayes_stein" (the averages shrunk towards that of the minimum variance portfolio,
                Jorion, 1986), "james_stein" (the averages shrunk towards their grand mean, James and Stein, 1961),
                "bodnar_okhrin_parolya" (the averages and their grand mean combined with optimal weights, Bodnar,
                Okhrin and Parolya, 2019). Defaults to "mean".
            expected_returns_span (int, optional): The span in periods of the exponentially weighted expected
                returns. Defaults to 180.
            minimum_weight (float | dict[str, float], optional): The lowest weight of
                every asset, or per asset, e.g. {"AAPL": 0.05} (the others keep 0); a
                negative value allows short positions. Defaults to 0.
            maximum_weight (float | dict[str, float], optional): The highest weight of
                every asset, or per asset, e.g. {"AAPL": 0.3} (the others keep 1).
                Defaults to 1.
            include_benchmark (bool, optional): Whether to include the benchmark as an
                asset. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: One row per corner portfolio, from "Corner 1" (the highest
            expected return) to the minimum variance portfolio, followed by the "Minimum
            Variance" and "Maximum Sharpe" portfolios, each with its Lambda (the risk
            tolerance λ at which it is optimal), the annualized Expected Return,
            Volatility and Sharpe Ratio and the weight per asset.

        Notes:
        - The critical line algorithm takes the weight bounds and the budget only; for
          sector, country, gross exposure or turnover constraints use
          `get_efficient_frontier`, which solves each target return numerically.
        - λ is in the units of the annualized expected returns and covariance. The first
          corner is optimal for every λ at or above its own, and the last one, at λ = 0,
          is the minimum variance portfolio, so it is listed twice.
        - PyPortfolioOpt's CLA lists the first portfolio twice (at λ = ∞ and at the first
          corner); here it appears once.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "JNJ", "XOM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.portfolio.get_critical_line_weights().drop(columns="Sharpe Ratio")
        ```

        Which returns:

        | Portfolio        |   Lambda |   Expected Return |   Volatility |   AAPL |   MSFT |    JNJ |    XOM |
        |:-----------------|---------:|------------------:|-------------:|-------:|-------:|-------:|-------:|
        | Corner 1         |   0.7508 |            0.2911 |       0.2702 | 0      | 0      | 0      | 1      |
        | Corner 2         |   0.2405 |            0.2591 |       0.2031 | 0      | 0.3583 | 0      | 0.6417 |
        | Corner 3         |   0.224  |            0.2578 |       0.2016 | 0.0103 | 0.3619 | 0      | 0.6278 |
        | Corner 4         |   0      |            0.1577 |       0.135  | 0.0211 | 0.2167 | 0.5821 | 0.1801 |
        | Minimum Variance |   0      |            0.1577 |       0.135  | 0.0211 | 0.2167 | 0.5821 | 0.1801 |
        | Maximum Sharpe   |   0.147  |            0.2234 |       0.167  | 0.014  | 0.312  | 0.2    | 0.474  |
        """
        _, expected, covariance_matrix, risk_free_rate = self._get_inputs(
            period,
            include_benchmark,
            covariance,
            covariance_span,
            expected_returns,
            expected_returns_span,
        )
        corners = optimization_model.get_critical_line_weights(
            expected,
            covariance_matrix,
            risk_free_rate,
            minimum_weight,
            maximum_weight,
        )
        return self._round(corners, rounding)

    @handle_errors
    def get_worst_case_mean_variance_weights(
        self,
        uncertainty: str = "box",
        confidence_level: float = 0.95,
        objective: str = "maximum_sharpe",
        risk_aversion: float = 2.5,
        target_return: float | None = None,
        period: str = "daily",
        covariance: str = "sample",
        covariance_span: int = 180,
        expected_returns: str = "mean",
        expected_returns_span: int = 180,
        minimum_weight: float | dict[str, float] = 0.0,
        maximum_weight: float | dict[str, float] = 1.0,
        sector_bounds: dict[str, tuple[float, float]] | None = None,
        country_bounds: dict[str, tuple[float, float]] | None = None,
        net_exposure: float = 1.0,
        gross_exposure: float | None = None,
        current_weights: dict[str, float] | None = None,
        maximum_turnover: float | None = None,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
        *,
        look_through: bool = False,
    ) -> pd.DataFrame:
        """
        Calculate the weights of a worst-case (robust) mean-variance portfolio.

        A worst-case (robust) mean-variance portfolio is optimal for the least favourable expected returns within a
        confidence region around the estimates, instead of for the estimates themselves. The expected returns are the
        noisiest input of a mean-variance optimization, and the worst case penalizes the portfolios whose return rests
        most on them.

        The formula for the worst-case return $$R(w)$$ is as follows:

        - Ellipsoid Return = mu' * w - kappa * sqrt(w' * Sigma_mu * w)
        - Box Return = mu' * w - sum(i=1..n, delta_i * abs(w_i))
        - Sigma_mu = Sigma * P / T
        - kappa = sqrt(Chi Sq Inv(alpha, n))
        - delta_i = Phi_inv((1 + alpha) / 2) * sqrt(Sigma_{mu,ii})

        Where $$mu$$ is the annualized expected returns, $$Sigma$$ the annualized covariance matrix, P the periods per
        year, $$Sigma_mu$$ the covariance of the annualized average over T periods, $$alpha$$ the confidence level and n
        the number of assets. $$Chi Sq Inv(alpha, n)$$ is the $$alpha$$ quantile of the chi-squared distribution with n
        degrees of freedom and $$Phi_inv$$ the
        inverse of the standard normal distribution function. The ellipsoid gives the lowest return over the joint
        confidence ellipsoid of the n expected returns (Goldfarb and Iyengar, 2003), the box the lowest return when
        each expected return can lie anywhere in its own confidence interval (Tütüncü and Koenig, 2004).

        The objectives replace the expected return $$mu' * w$$ by $$R(w)$$:

        - The maximum Sharpe ratio: maximize $$(R(w) - r_f) / sqrt(w' * Sigma * w)$$, solved with the
          Charnes-Cooper transformation (Charnes and Cooper, 1962).
        - The utility: maximize $$R(w) - (lambda / 2) * w' * Sigma * w$$ with $$lambda$$ the risk aversion.
        - The minimum variance: minimize $$w' * Sigma * w$$ subject to $$R(w)$$ being at least the target return.

        Compare the robust return of the weights with the plain expected return of the same weights: the gap is what the
        protection costs in expected return, and the portfolio with the smallest gap is not necessarily the one with the
        best expected return. Raising the confidence level widens the region, so the gap grows with it, and the result
        describes the least favourable case within the region rather than the most likely one.

        For more information, see the following papers:

        - Goldfarb, D. and Iyengar, G. (2003). "Robust Portfolio Selection Problems."
          Mathematics of Operations Research, 28(1), 1-38.
        - Tütüncü, R. H. and Koenig, M. (2004). "Robust Asset Allocation." Annals of
          Operations Research, 132, 157-187.
        - Charnes, A. and Cooper, W. W. (1962). "Programming with Linear Fractional
          Functionals." Naval Research Logistics Quarterly, 9(3-4), 181-186.

        Also known as: robust mean-variance, robust Markowitz.

        Referenced against:
        - Riskfolio-Lib, Portfolio.wc_optimization (box): https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/portfolio.html#Portfolio.Portfolio.wc_optimization
        - skfolio, MeanRisk (with an EmpiricalMuUncertaintySet): https://skfolio.org/generated/skfolio.optimization.MeanRisk.html

        Args:
            uncertainty (str, optional): The uncertainty set of the expected returns. Options are: "box" (a
                confidence interval per estimate), "ellipsoid" (the joint confidence region). Defaults to "box".
            confidence_level (float, optional): The confidence level of the uncertainty
                set, e.g. 0.95. A higher level widens the set and gives more cautious
                weights. Defaults to 0.95.
            objective (str, optional): Options are: "maximum_sharpe" (the highest worst-case Sharpe ratio),
                "utility" (the highest worst-case utility), "minimum_variance" (the lowest variance, which needs a
                target return). Defaults to "maximum_sharpe".
            risk_aversion (float, optional): The risk aversion λ of the utility; higher
                values give less risky portfolios. Defaults to 2.5.
            target_return (float | None, optional): The lowest annualized worst-case
                return of the minimum variance objective, e.g. 0.1 for 10%, with the cash
                of a net exposure other than one at the risk free rate. Defaults to
                None.
            period (str, optional): The frequency of the returns. Options are: "daily" (daily returns), "weekly"
                (weekly returns), "monthly" (monthly returns), "quarterly" (quarterly returns), "yearly" (yearly
                returns). Defaults to "daily".
            covariance (str, optional): The estimator of the covariance matrix, as in get_maximum_sharpe_weights.
                Options are: "sample" (the sample covariance, ddof=1), "ledoit_wolf" (shrunk towards the scaled
                identity, Ledoit and Wolf, 2004), "ledoit_wolf_constant_correlation" (shrunk towards the average
                correlation, Ledoit and Wolf, 2004), "ledoit_wolf_single_factor" (shrunk towards the covariance that
                the benchmark as a single factor implies, Ledoit and Wolf, 2003), "oas" (Oracle Approximating
                Shrinkage, Chen et al., 2010), "shrunk" (a fixed 10% towards the scaled identity), "semicovariance"
                (the co-movement below a zero return, Estrada, 2008), "exponential" (exponentially weighted, recent
                periods weigh most, RiskMetrics), "denoised" (the eigenvalues of the correlation matrix that random
                returns could produce averaged, Laloux et al., 2000), "denoised_spectral" (those eigenvalues set to
                zero), "denoised_shrink" (the noise correlations shrunk towards their diagonal, López de Prado,
                2020), "gerber" (co-movements beyond half a standard deviation, Gerber et al., 2022), "factor" (the
                covariance of the Fama and French five factor model with OLS loadings, Fama and French, 1993),
                "minimum_covariance_determinant" (the reweighted covariance of the half of the periods with the
                smallest covariance determinant, robust to outliers, Rousseeuw and Van Driessen, 1999), "jlogo" (the
                sparse inverse covariance on the TMFG planar graph of the correlations, Barfuss et al., 2016),
                "geodesic" (10% towards the scaled identity along the geodesic of the positive definite matrices,
                Bhatia, 2007), "regime_adjusted_ew" (exponentially weighted with a half-life of 40 periods, rescaled
                by the recent realized against predicted risk, Paleologo, 2025), "nercome" (eigenvectors from one
                part of the periods and the variances along them from the other, averaged over random splits, Lam,
                2016), "ccc_garch" (the next-period covariance of GARCH(1, 1) volatilities with constant
                correlations, Bollerslev, 1990), "mm" (the robust MM-estimator, Maronna et al., 2019), "rocke"
                (Rocke's robust S-estimator, Maronna et al., 2019). Defaults to "sample".
            covariance_span (int, optional): The span in periods of the exponentially weighted covariance; the
                weight of a period halves after about span / 2.9 periods. Defaults to 180.
            expected_returns (str, optional): The estimator of the expected returns, as in
                get_maximum_sharpe_weights. Options are: "mean" (the historical average), "geometric" (the
                compounded average), "exponential" (the exponentially weighted average, recent periods weigh most),
                "exponential_geometric" (that average compounded over a year), "capm" (the returns the Capital Asset
                Pricing Model implies from each asset's beta to the benchmark, Sharpe, 1964), "bayes_stein" (the
                averages shrunk towards that of the minimum variance portfolio, Jorion, 1986), "james_stein" (the
                averages shrunk towards their grand mean, James and Stein, 1961), "bodnar_okhrin_parolya" (the
                averages and their grand mean combined with optimal weights, Bodnar, Okhrin and Parolya, 2019).
                Defaults to "mean".
            expected_returns_span (int, optional): The span in periods of the exponentially weighted expected
                returns. Defaults to 180.
            minimum_weight (float | dict[str, float], optional): The lowest weight of
                every asset, or per asset, e.g. {"AAPL": 0.05} (the others keep 0); a
                negative value allows short positions. Defaults to 0.
            maximum_weight (float | dict[str, float], optional): The highest weight of
                every asset, or per asset, e.g. {"AAPL": 0.3} (the others keep 1).
                Defaults to 1.
            sector_bounds (dict[str, tuple[float, float]] | None, optional): The minimum
                and maximum total weight per sector, e.g. {"Technology": (0, 0.4)}, with
                the sector of each asset from its company profile. Defaults to None.
            country_bounds (dict[str, tuple[float, float]] | None, optional): The minimum
                and maximum total weight per country, named in full or by its two-letter
                code, e.g. {"United States": (0, 0.6)}, with the country of each asset
                from its company profile. Defaults to None.
            net_exposure (float, optional): The sum of the weights: 1 for a fully invested
                portfolio. The rest, 1 minus the net exposure, is a Cash row at the risk
                free rate (negative when borrowed above one), which the Portfolio's Expected
                Return and Sharpe Ratio include. Defaults to 1.
            gross_exposure (float | None, optional): The highest sum of the absolute
                weights, which limits the leverage of a long-short portfolio, e.g. 1.6 for
                a 130/30 portfolio. Defaults to None, no limit.
            current_weights (dict[str, float] | None, optional): The weights held now,
                e.g. {"AAPL": 0.5, "MSFT": 0.5} (an asset left out is not held), which
                the turnover is measured from; they add a Turnover column, |w_i - w0_i|
                per asset and its sum for the portfolio. Defaults to None, which uses
                the latest weights of the Portfolio the Toolkit came from when a maximum
                turnover needs them.
            maximum_turnover (float | None, optional): The highest turnover
                Σ |w_i - w0_i| from the current weights, e.g. 0.2 to trade at most 10%
                of the portfolio each way. Defaults to None, no limit.
            include_benchmark (bool, optional): Whether to include the benchmark as an
                asset. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.
            look_through (bool, optional): Whether the sector and country bounds count
                a fund by what it holds, its sector or country weights as
                `get_look_through_exposure` shows them, instead of by its profile, which
                holds the sector of its manager and the country it is registered in. Passed
                by name. Defaults to False.

        Returns:
            pd.DataFrame: Per asset and for the portfolio, the Weight, Expected Return,
            Volatility, Sharpe Ratio and Risk Contribution, with the Worst-Case Return
            and the Worst-Case Sharpe Ratio of every asset on its own and of the
            portfolio. Returns and volatilities are annualized.

        Notes:
        - Only the uncertainty of the expected returns is modelled. Uncertainty sets on
          the covariance matrix (as in Riskfolio-Lib's worst-case optimization) need
          semidefinite programming, which is not available with SciPy's solvers.
        - Σ_μ = Σ / T is the covariance of the historical average. For the other
          expected return estimators it is an approximation of their uncertainty.
        - The box of each expected return is its own two-sided confidence interval
          from the normal distribution. Riskfolio-Lib estimates its box and ellipsoid
          by bootstrapping by default; with the same δ, Σ_μ and κ the weights agree.
        - skfolio's EmpiricalMuUncertaintySet uses only the variances of Σ_μ by default;
          the full Σ_μ here equals its full-matrix option.
        - With the ellipsoid, Σ_μ = Σ × (periods per year) / T is proportional to Σ, so
          every Sharpe ratio falls by the same κ √((periods per year) / T) and the
          maximum Sharpe portfolio equals that of `get_maximum_sharpe_weights`. The
          ellipsoid changes the weights of the utility and minimum variance objectives,
          and the box changes those of all three.
        - skfolio's EmpiricalMuUncertaintySet shares the ellipsoid κ² = χ²_n(α) and Σ_μ = Σ / T.
        - $$R(w)$$ is concave, so every objective is a convex problem, solved with SLSQP.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "JNJ", "XOM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.portfolio.get_worst_case_mean_variance_weights(
            confidence_level=0.9, maximum_weight=0.5
        )[["Weight", "Expected Return", "Worst-Case Return", "Worst-Case Sharpe Ratio"]]
        ```

        Which returns:

        |           |   Weight |   Expected Return |   Worst-Case Return |   Worst-Case Sharpe Ratio |
        |:----------|---------:|------------------:|--------------------:|--------------------------:|
        | AAPL      |      0   |            0.1932 |             -0.0122 |                   -0.1649 |
        | MSFT      |      0.5 |            0.2017 |              0.0121 |                   -0.084  |
        | JNJ       |      0   |            0.0987 |             -0.0247 |                   -0.349  |
        | XOM       |      0.5 |            0.2911 |              0.0919 |                    0.2152 |
        | Portfolio |      1   |            0.2464 |              0.052  |                    0.0941 |
        """
        returns, expected, covariance_matrix, risk_free_rate = self._get_inputs(
            period,
            include_benchmark,
            covariance,
            covariance_span,
            expected_returns,
            expected_returns_span,
        )
        # The covariance of the annualized average of T periods: Var(P r̄) = P Σ_annual / T.
        mean_covariance = (
            covariance_matrix
            * self._get_periods_per_year(period, returns.index)
            / len(returns)
        )
        current = self._get_current_weights(
            current_weights,
            covariance_matrix.index.tolist(),
            maximum_turnover is not None,
        )
        weights = optimization_model.get_worst_case_mean_variance_weights(
            expected,
            covariance_matrix,
            mean_covariance,
            uncertainty,
            confidence_level,
            objective,
            risk_free_rate,
            risk_aversion,
            target_return,
            **self._get_constraints(
                covariance_matrix.index.tolist(),
                minimum_weight,
                maximum_weight,
                sector_bounds,
                country_bounds,
                look_through,
            ),
            net_exposure=net_exposure,
            gross_exposure=gross_exposure,
            current_weights=current,
            maximum_turnover=maximum_turnover,
        )
        table = self._weights_table(
            weights, expected, covariance_matrix, risk_free_rate, rounding
        )
        portfolios = {
            **{asset: pd.Series({asset: 1.0}) for asset in covariance_matrix.index},
            PORTFOLIO_TICKER: weights,
        }
        worst = pd.Series(
            {
                name: optimization_model.get_worst_case_return(
                    portfolio,
                    expected,
                    mean_covariance,
                    uncertainty,
                    confidence_level,
                )
                for name, portfolio in portfolios.items()
            }
        )
        volatility = pd.Series(
            {
                name: np.sqrt(
                    portfolio.reindex(covariance_matrix.index).fillna(0)
                    @ covariance_matrix
                    @ portfolio.reindex(covariance_matrix.index).fillna(0)
                )
                for name, portfolio in portfolios.items()
            }
        )
        # The cash of a net exposure other than one earns the risk free rate for certain.
        cash = 1 - float(weights.sum())
        worst[PORTFOLIO_TICKER] += cash * risk_free_rate
        if "Cash" in table.index:
            worst["Cash"] = risk_free_rate
        table["Worst-Case Return"] = worst
        table["Worst-Case Sharpe Ratio"] = (worst - risk_free_rate) / volatility.where(
            volatility > optimization_model.ZERO_VOLATILITY_TOLERANCE
        )
        return self._round(self._add_turnover(table, weights, current), rounding)

    @handle_errors
    def get_distributionally_robust_cvar_weights(
        self,
        alpha: float = 0.05,
        wasserstein_radius: float = 0.0005,
        risk_aversion: float = 1.0,
        period: str = "daily",
        minimum_weight: float | dict[str, float] = 0.0,
        maximum_weight: float | dict[str, float] = 1.0,
        sector_bounds: dict[str, tuple[float, float]] | None = None,
        country_bounds: dict[str, tuple[float, float]] | None = None,
        net_exposure: float = 1.0,
        gross_exposure: float | None = None,
        current_weights: dict[str, float] | None = None,
        maximum_turnover: float | None = None,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
        *,
        look_through: bool = False,
    ) -> pd.DataFrame:
        """
        Calculate the weights of the distributionally robust mean-CVaR portfolio.

        The distributionally robust mean-CVaR portfolio minimizes the expected loss plus the risk aversion times the
        Conditional Value at Risk (CVaR) under the least favourable distribution of the returns within a Wasserstein
        ball around the historical returns. The historical returns are one sample of the distribution; the ball holds
        every distribution that lies within a transport distance ε of it, so the portfolio is protected against
        distributions with heavier losses than the sample happened to show.

        With $$X = xi' * w$$ the portfolio return, $$alpha$$ the tail probability, $$rho$$ the risk aversion and
        $$epsilon$$ the radius, the weights minimize the largest value of $$E_Q(-X) + rho * CVaR_{alpha,Q}(-X)$$ over
        the distributions Q in the ball, where the distance between two distributions is the least average 1-norm change
        in the returns of the assets that turns one into the other (the type-1
        Wasserstein distance), and returns stay at or above -100%. Mohajerin Esfahani
        and Kuhn (2018) show that this worst case is a linear programme: with the CVaR written as
        the minimum over $$tau$$ of $$tau + E(max(-X - tau, 0)) / alpha$$ the loss is the maximum of two
        linear pieces, and its worst case is the minimum of $$lambda * epsilon + sum(t=1..T, s_t) / T$$ over
        $$lambda >= 0$$, with $$s_t$$ bounding
        each piece in period t after the most harmful shift of the returns. Per asset that
        shift is either none or down to -100%, so the worst case is found exactly. At a radius of 0 it is the historical
        mean-CVaR portfolio.

        A larger radius moves the portfolio towards holdings whose losses stay small under heavier-tailed distributions
        than the sample shows, and at a radius of zero it is the historical mean-CVaR portfolio. Compare the weights
        with that historical portfolio: the gap grows with the radius, and since the radius is a choice, the result
        states how much protection was wanted rather than a forecast.

        For more information, see the following papers:

        - Mohajerin Esfahani, P. and Kuhn, D. (2018). "Data-Driven Distributionally Robust
          Optimization Using the Wasserstein Metric: Performance Guarantees and Tractable
          Reformulations." Mathematical Programming, 171(1-2), 115-166.
        - Rockafellar, R. T. and Uryasev, S. (2000). "Optimization of Conditional
          Value-at-Risk." Journal of Risk, 2(3), 21-41.

        Also known as: Wasserstein robust CVaR, DRO CVaR, distributionally robust
        mean-CVaR.

        Referenced against:
        - skfolio, DistributionallyRobustCVaR: https://skfolio.org/generated/skfolio.optimization.DistributionallyRobustCVaR.html

        Args:
            alpha (float, optional): The tail probability α of the CVaR, e.g. 0.05
                for the average of the worst 5% of periods. Defaults to 0.05.
            wasserstein_radius (float, optional): The radius ε of the Wasserstein ball, in
                returns per period of the chosen frequency: the average total change in
                the returns of all assets that the distributions considered may have.
                Defaults to 0.0005, which suits daily returns (see the Notes).
            risk_aversion (float, optional): The weight ρ of the CVaR against the
                expected loss; a high value gives the minimum worst-case CVaR portfolio.
                Defaults to 1.
            period (str, optional): The frequency of the returns. Options are: "daily" (daily returns), "weekly"
                (weekly returns), "monthly" (monthly returns), "quarterly" (quarterly returns), "yearly" (yearly
                returns). Defaults to "daily".
            minimum_weight (float | dict[str, float], optional): The lowest weight of
                every asset, or per asset, e.g. {"AAPL": 0.05} (the others keep 0); a
                negative value allows short positions. Defaults to 0.
            maximum_weight (float | dict[str, float], optional): The highest weight of
                every asset, or per asset, e.g. {"AAPL": 0.3} (the others keep 1).
                Defaults to 1.
            sector_bounds (dict[str, tuple[float, float]] | None, optional): The minimum
                and maximum total weight per sector, e.g. {"Technology": (0, 0.4)}, with
                the sector of each asset from its company profile. Defaults to None.
            country_bounds (dict[str, tuple[float, float]] | None, optional): The minimum
                and maximum total weight per country, named in full or by its two-letter
                code, e.g. {"United States": (0, 0.6)}, with the country of each asset
                from its company profile. Defaults to None.
            net_exposure (float, optional): The sum of the weights: 1 for a fully invested
                portfolio. The rest, 1 minus the net exposure, is a Cash row at the risk
                free rate (negative when borrowed above one), which the Portfolio's Expected
                Return and Sharpe Ratio include. Defaults to 1.
            gross_exposure (float | None, optional): The highest sum of the absolute
                weights, which limits the leverage of a long-short portfolio, e.g. 1.6 for
                a 130/30 portfolio. Defaults to None, no limit.
            current_weights (dict[str, float] | None, optional): The weights held now,
                e.g. {"AAPL": 0.5, "MSFT": 0.5} (an asset left out is not held), which
                the turnover is measured from; they add a Turnover column, |w_i - w0_i|
                per asset and its sum for the portfolio. Defaults to None, which uses
                the latest weights of the Portfolio the Toolkit came from when a maximum
                turnover needs them.
            maximum_turnover (float | None, optional): The highest turnover
                Σ |w_i - w0_i| from the current weights, e.g. 0.2 to trade at most 10%
                of the portfolio each way. Defaults to None, no limit.
            include_benchmark (bool, optional): Whether to include the benchmark as an
                asset. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.
            look_through (bool, optional): Whether the sector and country bounds count
                a fund by what it holds, its sector or country weights as
                `get_look_through_exposure` shows them, instead of by its profile, which
                holds the sector of its manager and the country it is registered in. Passed
                by name. Defaults to False.

        Returns:
            pd.DataFrame: Per asset and for the portfolio, the Weight, Expected Return,
            Volatility, Sharpe Ratio and Risk Contribution, with the historical CVaR and
            the Worst-Case CVaR over the Wasserstein ball (per period, positive for a
            loss) of every asset on its own and of the portfolio.

        Notes:
        - The radius is in returns per period, so it depends on the frequency. For a
          long-only portfolio and a small radius the worst case adds
          $$epsilon * (1 + rho / alpha) * max(w_i)$$ to the historical objective: the least
          favourable distribution moves the asset with the largest weight down in the
          tail periods, which favours spreading the weights. With daily returns a radius
          of about 0.002 or more already gives equal weights, so the default is 0.0005
          (skfolio's is 0.02).
        - The worst-case CVaR of an asset or portfolio is the same programme with the
          weights fixed, without the expected loss.
        - skfolio's DistributionallyRobustCVaR has the same formulation (a 1-norm transport
          cost, returns of at least -100%) and the same α = 0.05 (its β = 0.95) and ρ = 1 by
          default.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "JNJ", "XOM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.portfolio.get_distributionally_robust_cvar_weights()[
            ["Weight", "Expected Return", "CVaR", "Worst-Case CVaR"]
        ]
        ```

        Which returns:

        |           |   Weight |   Expected Return |   CVaR |   Worst-Case CVaR |
        |:----------|---------:|------------------:|-------:|------------------:|
        | AAPL      |   0.0581 |            0.1932 | 0.039  |            0.049  |
        | MSFT      |   0.2543 |            0.2017 | 0.0356 |            0.0456 |
        | JNJ       |   0.4117 |            0.0987 | 0.0227 |            0.0327 |
        | XOM       |   0.2759 |            0.2911 | 0.0373 |            0.0473 |
        | Portfolio |   1      |            0.1835 | 0.0199 |            0.0241 |
        """
        validate_alpha(alpha)
        returns, expected_returns, covariance, risk_free_rate = self._get_inputs(
            period, include_benchmark
        )
        current = self._get_current_weights(
            current_weights,
            returns.columns.tolist(),
            maximum_turnover is not None,
        )
        weights = optimization_model.get_distributionally_robust_cvar_weights(
            returns,
            alpha,
            wasserstein_radius,
            risk_aversion,
            **self._get_constraints(
                returns.columns.tolist(),
                minimum_weight,
                maximum_weight,
                sector_bounds,
                country_bounds,
                look_through,
            ),
            net_exposure=net_exposure,
            gross_exposure=gross_exposure,
            current_weights=current,
            maximum_turnover=maximum_turnover,
        )
        table = self._weights_table(
            weights, expected_returns, covariance, risk_free_rate, rounding
        )
        portfolios = {
            **{asset: pd.Series({asset: 1.0}) for asset in returns.columns},
            PORTFOLIO_TICKER: weights,
        }
        table["CVaR"] = (
            -returns.assign(**{PORTFOLIO_TICKER: returns @ weights})
        ).apply(optimization_model.get_expected_tail_loss, alpha=alpha)
        table["Worst-Case CVaR"] = pd.Series(
            {
                name: optimization_model.get_worst_case_cvar(
                    returns, portfolio, alpha, wasserstein_radius
                )
                for name, portfolio in portfolios.items()
            }
        )
        return self._round(self._add_turnover(table, weights, current), rounding)

    @handle_errors
    def get_maximum_diversification_weights(
        self,
        period: str = "daily",
        covariance: str = "sample",
        covariance_span: int = 180,
        minimum_weight: float | dict[str, float] = 0.0,
        maximum_weight: float | dict[str, float] = 1.0,
        sector_bounds: dict[str, tuple[float, float]] | None = None,
        country_bounds: dict[str, tuple[float, float]] | None = None,
        net_exposure: float = 1.0,
        gross_exposure: float | None = None,
        current_weights: dict[str, float] | None = None,
        maximum_turnover: float | None = None,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
        *,
        look_through: bool = False,
    ) -> pd.DataFrame:
        """
        Calculate the weights of the maximum diversification portfolio.

        The maximum diversification portfolio of Choueifaty and Coignard (2008) is the fully invested portfolio with
        the highest diversification ratio, the weighted average volatility of its assets divided by its own
        volatility. The ratio is one for a single asset and grows as the assets move less together, so the portfolio
        holds the assets that diversify each other most. It needs no expected returns, and when every asset has the
        same Sharpe ratio it is also the maximum Sharpe ratio portfolio.

        The weights maximize DR(w) = w'σ / √(w'Σw) subject to the weights summing to one
        and lying between the minimum and maximum weight, with σ the volatilities of the
        assets and Σ their annualized covariance matrix. The square of the ratio is the
        number of independent risk factors a long-only portfolio effectively holds.

        The ratio measures the gain from holding the assets together, and the weights go to the holdings that offset
        each other most, not to those with the best return or the lowest volatility. With the bounds not binding, the
        weight of an asset uncorrelated with the others falls as its volatility rises, so the portfolio leans towards
        the calm assets.

        For more information, see the following papers:

        - Choueifaty, Y. and Coignard, Y. (2008). "Toward Maximum Diversification." The
          Journal of Portfolio Management, 35(1), 40-51.
        - Choueifaty, Y., Froidure, T. and Reynier, J. (2013). "Properties of the Most
          Diversified Portfolio." Journal of Investment Strategies, 2(2), 49-70.

        Also known as: most diversified portfolio, MDP, maximum diversification ratio.

        Referenced against:
        - skfolio, MaximumDiversification: https://skfolio.org/generated/skfolio.optimization.MaximumDiversification.html

        Args:
            period (str, optional): The frequency of the returns the covariance matrix is estimated from. Options
                are: "daily" (daily returns), "weekly" (weekly returns), "monthly" (monthly returns), "quarterly"
                (quarterly returns), "yearly" (yearly returns). Defaults to "daily".
            covariance (str, optional): The estimator of the covariance matrix. The shrinkage and denoised
                estimators stabilize the weights when there are many assets compared to the number of periods.
                Options are: "sample" (the sample covariance, ddof=1), "ledoit_wolf" (shrunk towards the scaled
                identity, Ledoit and Wolf, 2004), "ledoit_wolf_constant_correlation" (shrunk towards the average
                correlation, Ledoit and Wolf, 2004), "ledoit_wolf_single_factor" (shrunk towards the covariance that
                the benchmark as a single factor implies, Ledoit and Wolf, 2003), "oas" (Oracle Approximating
                Shrinkage, Chen et al., 2010), "shrunk" (a fixed 10% towards the scaled identity), "semicovariance"
                (the co-movement below a zero return, Estrada, 2008), "exponential" (exponentially weighted, recent
                periods weigh most, RiskMetrics), "denoised" (the eigenvalues of the correlation matrix that random
                returns could produce averaged, Laloux et al., 2000), "denoised_spectral" (those eigenvalues set to
                zero), "denoised_shrink" (the noise correlations shrunk towards their diagonal, López de Prado,
                2020), "gerber" (co-movements beyond half a standard deviation, Gerber et al., 2022), "factor" (the
                covariance of the Fama and French five factor model with OLS loadings, Fama and French, 1993),
                "minimum_covariance_determinant" (the reweighted covariance of the half of the periods with the
                smallest covariance determinant, robust to outliers, Rousseeuw and Van Driessen, 1999), "jlogo" (the
                sparse inverse covariance on the TMFG planar graph of the correlations, Barfuss et al., 2016),
                "geodesic" (10% towards the scaled identity along the geodesic of the positive definite matrices,
                Bhatia, 2007), "regime_adjusted_ew" (exponentially weighted with a half-life of 40 periods, rescaled
                by the recent realized against predicted risk, Paleologo, 2025), "nercome" (eigenvectors from one
                part of the periods and the variances along them from the other, averaged over random splits, Lam,
                2016), "ccc_garch" (the next-period covariance of GARCH(1, 1) volatilities with constant
                correlations, Bollerslev, 1990), "mm" (the robust MM-estimator, Maronna et al., 2019), "rocke"
                (Rocke's robust S-estimator, Maronna et al., 2019). Defaults to "sample".
            covariance_span (int, optional): The span in periods of the exponentially weighted covariance; the
                weight of a period halves after about span / 2.9 periods. Defaults to 180.
            minimum_weight (float | dict[str, float], optional): The lowest weight of
                every asset, or per asset, e.g. {"AAPL": 0.05} (the others keep 0); a
                negative value allows short positions. Defaults to 0.
            maximum_weight (float | dict[str, float], optional): The highest weight of
                every asset, or per asset, e.g. {"AAPL": 0.3} (the others keep 1).
                Defaults to 1.
            sector_bounds (dict[str, tuple[float, float]] | None, optional): The minimum
                and maximum total weight per sector, e.g. {"Technology": (0, 0.4)}, with
                the sector of each asset from its company profile. Defaults to None.
            country_bounds (dict[str, tuple[float, float]] | None, optional): The minimum
                and maximum total weight per country, named in full or by its two-letter
                code, e.g. {"United States": (0, 0.6)}, with the country of each asset
                from its company profile. Defaults to None.
            net_exposure (float, optional): The sum of the weights: 1 for a fully invested
                portfolio, 0 for a market neutral one (which needs a negative
                minimum_weight). The rest, 1 minus the net exposure, is a Cash row at the
                risk free rate (negative when borrowed above one), which the Portfolio's
                Expected Return and Sharpe Ratio include. Defaults to 1.
            gross_exposure (float | None, optional): The highest sum of the absolute
                weights, which limits the leverage of a long-short portfolio, e.g. 1.6 for
                a 130/30 portfolio. Defaults to None, no limit.
            current_weights (dict[str, float] | None, optional): The weights held now,
                e.g. {"AAPL": 0.5, "MSFT": 0.5} (an asset left out is not held), which
                the turnover is measured from; they add a Turnover column, |w_i - w0_i|
                per asset and its sum for the portfolio. Defaults to None, which uses
                the latest weights of the Portfolio the Toolkit came from when a maximum
                turnover or transaction cost needs them.
            maximum_turnover (float | None, optional): The highest turnover
                Σ |w_i - w0_i| from the current weights, e.g. 0.2 to trade at most 10%
                of the portfolio each way. Defaults to None, no limit.
            include_benchmark (bool, optional): Whether to include the benchmark as an
                asset. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.
            look_through (bool, optional): Whether the sector and country bounds count
                a fund by what it holds, its sector or country weights as
                `get_look_through_exposure` shows them, instead of by its profile, which
                holds the sector of its manager and the country it is registered in. Passed
                by name. Defaults to False.

        Returns:
            pd.DataFrame: Per asset and for the portfolio, the Weight, Expected Return,
            Volatility, Sharpe Ratio and Risk Contribution, with the Diversification Ratio
            of the portfolio (one for every asset on its own). Returns and volatilities are
            annualized.

        Notes:
        - The ratio is maximized directly, so it works with any weight bounds, including
          short positions; with a negative minimum weight the ratio no longer counts
          independent risk factors.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "JNJ", "XOM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.portfolio.get_maximum_diversification_weights()[
            ["Weight", "Volatility", "Sharpe Ratio", "Risk Contribution", "Diversification Ratio"]
        ]
        ```

        Which returns:

        |           |   Weight |   Volatility |   Sharpe Ratio |   Risk Contribution |   Diversification Ratio |
        |:----------|---------:|-------------:|---------------:|--------------------:|------------------------:|
        | AAPL      |   0.0923 |       0.2786 |         0.5727 |              0.1145 |                     1   |
        | MSFT      |   0.2349 |       0.2572 |         0.6532 |              0.2687 |                     1   |
        | JNJ       |   0.4194 |       0.1673 |         0.3867 |              0.3122 |                     1   |
        | XOM       |   0.2533 |       0.2702 |         0.9522 |              0.3046 |                     1   |
        | Portfolio |   1      |       0.1405 |         1.043  |              1      |                     1.6 |
        """
        _, expected_returns, covariance_matrix, risk_free_rate = self._get_inputs(
            period, include_benchmark, covariance, covariance_span
        )
        current = self._get_current_weights(
            current_weights,
            covariance_matrix.index.tolist(),
            maximum_turnover is not None,
        )
        weights = optimization_model.get_maximum_diversification_weights(
            covariance_matrix,
            **self._get_constraints(
                covariance_matrix.index.tolist(),
                minimum_weight,
                maximum_weight,
                sector_bounds,
                country_bounds,
                look_through,
            ),
            net_exposure=net_exposure,
            gross_exposure=gross_exposure,
            current_weights=current,
            maximum_turnover=maximum_turnover,
        )
        table = self._weights_table(
            weights, expected_returns, covariance_matrix, risk_free_rate, rounding
        )
        table["Diversification Ratio"] = 1.0
        table.loc[PORTFOLIO_TICKER, "Diversification Ratio"] = (
            optimization_model.get_diversification_ratio(weights, covariance_matrix)
        )
        return self._round(self._add_turnover(table, weights, current), rounding)

    @handle_errors
    def get_minimum_tracking_error_weights(
        self,
        objective: str = "tracking_error",
        period: str = "daily",
        covariance: str = "sample",
        covariance_span: int = 180,
        expected_returns: str = "mean",
        expected_returns_span: int = 180,
        minimum_weight: float | dict[str, float] = 0.0,
        maximum_weight: float | dict[str, float] = 1.0,
        sector_bounds: dict[str, tuple[float, float]] | None = None,
        country_bounds: dict[str, tuple[float, float]] | None = None,
        net_exposure: float = 1.0,
        gross_exposure: float | None = None,
        current_weights: dict[str, float] | None = None,
        maximum_turnover: float | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
        *,
        look_through: bool = False,
    ) -> pd.DataFrame:
        """
        Calculate the weights of the portfolio of the Toolkit's assets that follows the
        benchmark most closely.

        The minimum tracking error portfolio is the fully invested portfolio with the lowest tracking error, the
        volatility of its return minus the benchmark's (Roll, 1992). With the information ratio as the objective it is
        instead the portfolio with the highest information ratio, the expected return above the benchmark per unit of
        tracking error, which is what an active manager measured against the benchmark maximizes.

        The tracking error is $$TE(w) = sqrt(var(R * w - r_b))$$, which equals
        $$sqrt(w' * Sigma_AA * w - 2 * w' * Sigma_Ab + sigma_b^2)$$, with $$Sigma_AA$$ the annualized covariance matrix
        of the assets, $$Sigma_Ab$$ their covariances with the benchmark and $$sigma_b^2$$ the benchmark's variance.
        The information ratio is $$(w' * mu + (1 - sum(w)) * r_f - mu_b) / TE(w)$$, with $$mu$$ and $$mu_b$$ the
        annualized expected returns
        and the part not invested at the risk free rate $$r_f$$, which leaves the tracking error as it is.

        A low tracking error means the portfolio's returns move with the benchmark's, not that it earns the benchmark's
        return: a steady gap above the benchmark has no volatility of its own and adds nothing to the figure. The
        information ratio, when it is the objective, adds the part not invested at the risk free rate to its numerator
        and leaves the tracking error unchanged, so an under-invested portfolio can look better on that ratio for
        reasons unrelated to its holdings.

        For more information, see the following papers:

        - Roll, R. (1992). "A Mean/Variance Analysis of Tracking Error." The Journal of
          Portfolio Management, 18(4), 13-22.
        - Jorion, P. (2003). "Portfolio Optimization with Tracking-Error Constraints."
          Financial Analysts Journal, 59(5), 70-82.
        - Grinold, R.C. and Kahn, R.N. (2000). "Active Portfolio Management." 2nd edition,
          McGraw-Hill.

        Also known as: index tracking, benchmark tracking, minimum active risk portfolio.

        Referenced against:
        - skfolio, BenchmarkTracker (tracking error): https://skfolio.org/generated/skfolio.optimization.BenchmarkTracker.html
        - PyPortfolioOpt, objective_functions.ex_post_tracking_error (tracking error): https://pyportfolioopt.readthedocs.io/en/latest/MeanVariance.html#pypfopt.objective_functions.ex_post_tracking_error
        - skfolio, MeanRisk (information ratio): https://skfolio.org/generated/skfolio.optimization.MeanRisk.html

        Args:
            objective (str, optional): Options are: "tracking_error" (the lowest tracking error),
                "information_ratio" (the highest information ratio). Defaults to "tracking_error".
            period (str, optional): The frequency of the returns. Options are: "daily" (daily returns), "weekly"
                (weekly returns), "monthly" (monthly returns), "quarterly" (quarterly returns), "yearly" (yearly
                returns). Defaults to "daily".
            covariance (str, optional): The estimator of the covariance matrix of the assets and the benchmark.
                Options are: "sample" (the sample covariance, ddof=1), "ledoit_wolf" (shrunk towards the scaled
                identity, Ledoit and Wolf, 2004), "ledoit_wolf_constant_correlation" (shrunk towards the average
                correlation, Ledoit and Wolf, 2004), "ledoit_wolf_single_factor" (shrunk towards the covariance that
                the benchmark as a single factor implies, Ledoit and Wolf, 2003), "oas" (Oracle Approximating
                Shrinkage, Chen et al., 2010), "shrunk" (a fixed 10% towards the scaled identity), "semicovariance"
                (the co-movement below a zero return, Estrada, 2008), "exponential" (exponentially weighted, recent
                periods weigh most, RiskMetrics), "denoised" (the eigenvalues of the correlation matrix that random
                returns could produce averaged, Laloux et al., 2000), "denoised_spectral" (those eigenvalues set to
                zero), "denoised_shrink" (the noise correlations shrunk towards their diagonal, López de Prado,
                2020), "gerber" (co-movements beyond half a standard deviation, Gerber et al., 2022), "factor" (the
                covariance of the Fama and French five factor model with OLS loadings, Fama and French, 1993),
                "minimum_covariance_determinant" (the reweighted covariance of the half of the periods with the
                smallest covariance determinant, robust to outliers, Rousseeuw and Van Driessen, 1999), "jlogo" (the
                sparse inverse covariance on the TMFG planar graph of the correlations, Barfuss et al., 2016),
                "geodesic" (10% towards the scaled identity along the geodesic of the positive definite matrices,
                Bhatia, 2007), "regime_adjusted_ew" (exponentially weighted with a half-life of 40 periods, rescaled
                by the recent realized against predicted risk, Paleologo, 2025), "nercome" (eigenvectors from one
                part of the periods and the variances along them from the other, averaged over random splits, Lam,
                2016), "ccc_garch" (the next-period covariance of GARCH(1, 1) volatilities with constant
                correlations, Bollerslev, 1990), "mm" (the robust MM-estimator, Maronna et al., 2019), "rocke"
                (Rocke's robust S-estimator, Maronna et al., 2019). Defaults to "sample".
            covariance_span (int, optional): The span in periods of the exponentially weighted covariance; the
                weight of a period halves after about span / 2.9 periods. Defaults to 180.
            expected_returns (str, optional): The estimator of the expected returns. Options are: "mean" (the
                historical average), "geometric" (the compounded average), "exponential" (the exponentially weighted
                average, recent periods weigh most), "exponential_geometric" (that average compounded over a year),
                "capm" (the returns the Capital Asset Pricing Model implies from each asset's beta to the benchmark,
                Sharpe, 1964), "bayes_stein" (the averages shrunk towards that of the minimum variance portfolio,
                Jorion, 1986), "james_stein" (the averages shrunk towards their grand mean, James and Stein, 1961),
                "bodnar_okhrin_parolya" (the averages and their grand mean combined with optimal weights, Bodnar,
                Okhrin and Parolya, 2019). Defaults to "mean".
            expected_returns_span (int, optional): The span in periods of the exponentially weighted expected
                returns. Defaults to 180.
            minimum_weight (float | dict[str, float], optional): The lowest weight of
                every asset, or per asset, e.g. {"AAPL": 0.05} (the others keep 0); a
                negative value allows short positions. Defaults to 0.
            maximum_weight (float | dict[str, float], optional): The highest weight of
                every asset, or per asset, e.g. {"AAPL": 0.3} (the others keep 1).
                Defaults to 1.
            sector_bounds (dict[str, tuple[float, float]] | None, optional): The minimum
                and maximum total weight per sector, e.g. {"Technology": (0, 0.4)}, with
                the sector of each asset from its company profile. Defaults to None.
            country_bounds (dict[str, tuple[float, float]] | None, optional): The minimum
                and maximum total weight per country, named in full or by its two-letter
                code, e.g. {"United States": (0, 0.6)}, with the country of each asset
                from its company profile. Defaults to None.
            net_exposure (float, optional): The sum of the weights: 1 for a fully invested
                portfolio, 0 for a market neutral one (which needs a negative
                minimum_weight). The rest, 1 minus the net exposure, is a Cash row at the
                risk free rate (negative when borrowed above one), which the Portfolio's
                Expected Return and Sharpe Ratio include. Defaults to 1.
            gross_exposure (float | None, optional): The highest sum of the absolute
                weights, which limits the leverage of a long-short portfolio, e.g. 1.6 for
                a 130/30 portfolio. Defaults to None, no limit.
            current_weights (dict[str, float] | None, optional): The weights held now,
                e.g. {"AAPL": 0.5, "MSFT": 0.5} (an asset left out is not held), which
                the turnover is measured from; they add a Turnover column, |w_i - w0_i|
                per asset and its sum for the portfolio. Defaults to None, which uses
                the latest weights of the Portfolio the Toolkit came from when a maximum
                turnover or transaction cost needs them.
            maximum_turnover (float | None, optional): The highest turnover
                Σ |w_i - w0_i| from the current weights, e.g. 0.2 to trade at most 10%
                of the portfolio each way. Defaults to None, no limit.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.
            look_through (bool, optional): Whether the sector and country bounds count
                a fund by what it holds, its sector or country weights as
                `get_look_through_exposure` shows them, instead of by its profile, which
                holds the sector of its manager and the country it is registered in. Passed
                by name. Defaults to False.

        Returns:
            pd.DataFrame: Per asset and for the portfolio, the Weight, Expected Return,
            Volatility, Sharpe Ratio and Risk Contribution, and against the benchmark the
            Active Return, Tracking Error and Information Ratio (each asset on its own and
            the portfolio). Returns, volatilities and tracking errors are annualized.

        Notes:
        - The returns are taken between the periods in which every asset and the benchmark
          have a return, with the returns of a period in which one market is closed carried,
          compounded, into the next.
        - With the sample covariance the tracking error equals the annualized standard
          deviation (with $$n - 1$$ in the denominator) of the historical active returns $$R * w - r_b$$.
        - The information ratio needs an asset that expects more than the benchmark;
          otherwise no portfolio has a positive information ratio and an error is raised.
        - The weights sum to the net exposure, one by default, and lie between the minimum and maximum weight.
        - The benchmark is the Toolkit's (SPY by default) and is not one of the assets.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "JNJ", "XOM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.portfolio.get_minimum_tracking_error_weights()[
            ["Weight", "Expected Return", "Active Return", "Tracking Error", "Information Ratio"]
        ]
        ```

        Which returns:

        |           |   Weight |   Expected Return |   Active Return |   Tracking Error |   Information Ratio |
        |:----------|---------:|------------------:|----------------:|-----------------:|--------------------:|
        | AAPL      |   0.249  |            0.1933 |          0.0411 |           0.1861 |              0.2209 |
        | MSFT      |   0.3641 |            0.2017 |          0.0495 |           0.1693 |              0.2923 |
        | JNJ       |   0.2149 |            0.0984 |         -0.0538 |           0.2113 |             -0.2545 |
        | XOM       |   0.172  |            0.291  |          0.1388 |           0.2658 |              0.5224 |
        | Portfolio |   1      |            0.1928 |          0.0406 |           0.0881 |              0.4603 |
        """
        _, expected, covariance_matrix, risk_free_rate = self._get_inputs(
            period,
            True,
            covariance,
            covariance_span,
            expected_returns,
            expected_returns_span,
        )
        if BENCHMARK_TICKER not in covariance_matrix.index:
            raise InvalidArgumentError(
                "The tracking error needs the returns of a benchmark; set benchmark_ticker in the "
                "Toolkit."
            )
        current = self._get_current_weights(
            current_weights,
            covariance_matrix.index.drop(BENCHMARK_TICKER).tolist(),
            maximum_turnover is not None,
        )
        weights = optimization_model.get_minimum_tracking_error_weights(
            expected,
            covariance_matrix,
            BENCHMARK_TICKER,
            objective,
            **self._get_constraints(
                covariance_matrix.index.drop(BENCHMARK_TICKER).tolist(),
                minimum_weight,
                maximum_weight,
                sector_bounds,
                country_bounds,
                look_through,
            ),
            net_exposure=net_exposure,
            gross_exposure=gross_exposure,
            current_weights=current,
            maximum_turnover=maximum_turnover,
            risk_free_rate=risk_free_rate,
        )
        assets = weights.index
        table = self._weights_table(
            weights,
            expected[assets],
            covariance_matrix.loc[assets, assets],
            risk_free_rate,
            rounding,
        )
        # Each row on its own, the Cash row as cash only, against the benchmark.
        tracking = pd.DataFrame(
            {
                asset: optimization_model.get_tracking_error(
                    pd.Series({asset: 1.0}),
                    expected,
                    covariance_matrix,
                    BENCHMARK_TICKER,
                    risk_free_rate,
                )
                for asset in table.index.drop(PORTFOLIO_TICKER)
            }
        ).T
        tracking.loc[PORTFOLIO_TICKER] = optimization_model.get_tracking_error(
            weights, expected, covariance_matrix, BENCHMARK_TICKER, risk_free_rate
        )
        return self._round(
            self._add_turnover(pd.concat([table, tracking], axis=1), weights, current),
            rounding,
        )

    @handle_errors
    def get_growth_optimal_weights(
        self,
        method: str = "exact",
        fraction: float = 1.0,
        period: str = "daily",
        covariance: str = "sample",
        covariance_span: int = 180,
        expected_returns: str = "mean",
        expected_returns_span: int = 180,
        minimum_weight: float | dict[str, float] = 0.0,
        maximum_weight: float | dict[str, float] = 1.0,
        sector_bounds: dict[str, tuple[float, float]] | None = None,
        country_bounds: dict[str, tuple[float, float]] | None = None,
        net_exposure: float = 1.0,
        gross_exposure: float | None = None,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
        *,
        look_through: bool = False,
    ) -> pd.DataFrame:
        """
        Calculate the weights of the growth optimal (Kelly) portfolio.

        The growth optimal portfolio, the Kelly criterion of Kelly (1956) applied to a portfolio, is the fully
        invested portfolio with the highest expected logarithmic growth of wealth, which in the long run ends up with
        more wealth than any other strategy with near certainty (Breiman, 1961). Because the full Kelly portfolio is
        volatile and sensitive to errors in the expected returns, investors often hold a fraction of it (fractional
        Kelly) and keep the rest in cash.

        The exact method maximizes the average log return over the historical returns,
        $$sum(t=1..T, ln(1 + r_t' * w)) / T$$. The approximate method maximizes its second-order
        approximation $$w' * mu - w' * Sigma * w / 2$$, which is a mean-variance portfolio with a risk aversion
        of one; it uses the expected returns and covariance matrix instead of the returns
        themselves. Both keep the weights summing to one and between the minimum and
        maximum weight. The weights are then multiplied by the fraction and the remainder,
        1 - fraction, is held in cash at the risk free rate (borrowed when the fraction is
        above one).

        The growth mix is the one that compounds fastest over these returns, not the one with the highest average
        return: the logarithm falls without limit as a period's return approaches minus one hundred per cent, so one
        period with a near-total loss weighs heavily against an asset. The approximate method is a mean-variance
        portfolio with a fixed risk aversion, so its weights match the exact ones only where the returns are small and
        close to normal, and a gap between the two methods shows that the second-order approximation is not adequate for
        these returns.

        For more information, see the following papers:

        - Kelly, J.L. (1956). "A New Interpretation of Information Rate." Bell System
          Technical Journal, 35(4), 917-926.
        - Breiman, L. (1961). "Optimal Gambling Systems for Favorable Games." Proceedings of
          the Fourth Berkeley Symposium on Mathematical Statistics and Probability, 1,
          65-78.
        - Thorp, E.O. (2006). "The Kelly Criterion in Blackjack, Sports Betting and the
          Stock Market." Handbook of Asset and Liability Management, 1, 385-428.

        Also known as: Kelly portfolio, log-optimal portfolio, maximum geometric return,
        fractional Kelly.

        Referenced against:
        - Riskfolio-Lib, Portfolio.optimization (Kelly criterion): https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/portfolio.html#Portfolio.Portfolio.optimization

        Args:
            method (str, optional): Options are: "exact" (the historical log returns), "approximate" (the
                mean-variance approximation). Defaults to "exact".
            fraction (float, optional): The share of the growth optimal portfolio to hold,
                e.g. 0.5 for half Kelly; the rest is cash. Defaults to 1.
            period (str, optional): The frequency of the returns. Options are: "daily" (daily returns), "weekly"
                (weekly returns), "monthly" (monthly returns), "quarterly" (quarterly returns), "yearly" (yearly
                returns). Defaults to "daily".
            covariance (str, optional): The estimator of the covariance matrix, used by the "approximate" method and
                for the volatility and risk contributions. Options are: "sample" (the sample covariance, ddof=1),
                "ledoit_wolf" (shrunk towards the scaled identity, Ledoit and Wolf, 2004),
                "ledoit_wolf_constant_correlation" (shrunk towards the average correlation, Ledoit and Wolf, 2004),
                "ledoit_wolf_single_factor" (shrunk towards the covariance that the benchmark as a single factor
                implies, Ledoit and Wolf, 2003), "oas" (Oracle Approximating Shrinkage, Chen et al., 2010), "shrunk"
                (a fixed 10% towards the scaled identity), "semicovariance" (the co-movement below a zero return,
                Estrada, 2008), "exponential" (exponentially weighted, recent periods weigh most, RiskMetrics),
                "denoised" (the eigenvalues of the correlation matrix that random returns could produce averaged,
                Laloux et al., 2000), "denoised_spectral" (those eigenvalues set to zero), "denoised_shrink" (the
                noise correlations shrunk towards their diagonal, López de Prado, 2020), "gerber" (co-movements
                beyond half a standard deviation, Gerber et al., 2022), "factor" (the covariance of the Fama and
                French five factor model with OLS loadings, Fama and French, 1993), "minimum_covariance_determinant"
                (the reweighted covariance of the half of the periods with the smallest covariance determinant,
                robust to outliers, Rousseeuw and Van Driessen, 1999), "jlogo" (the sparse inverse covariance on the
                TMFG planar graph of the correlations, Barfuss et al., 2016), "geodesic" (10% towards the scaled
                identity along the geodesic of the positive definite matrices, Bhatia, 2007), "regime_adjusted_ew"
                (exponentially weighted with a half-life of 40 periods, rescaled by the recent realized against
                predicted risk, Paleologo, 2025), "nercome" (eigenvectors from one part of the periods and the
                variances along them from the other, averaged over random splits, Lam, 2016), "ccc_garch" (the
                next-period covariance of GARCH(1, 1) volatilities with constant correlations, Bollerslev, 1990),
                "mm" (the robust MM-estimator, Maronna et al., 2019), "rocke" (Rocke's robust S-estimator, Maronna
                et al., 2019). Defaults to "sample".
            covariance_span (int, optional): The span in periods of the exponentially weighted covariance; the
                weight of a period halves after about span / 2.9 periods. Defaults to 180.
            expected_returns (str, optional): The estimator of the expected returns. Options are: "mean" (the
                historical average), "geometric" (the compounded average), "exponential" (the exponentially weighted
                average, recent periods weigh most), "exponential_geometric" (that average compounded over a year),
                "capm" (the returns the Capital Asset Pricing Model implies from each asset's beta to the benchmark,
                Sharpe, 1964), "bayes_stein" (the averages shrunk towards that of the minimum variance portfolio,
                Jorion, 1986), "james_stein" (the averages shrunk towards their grand mean, James and Stein, 1961),
                "bodnar_okhrin_parolya" (the averages and their grand mean combined with optimal weights, Bodnar,
                Okhrin and Parolya, 2019). Defaults to "mean".
            expected_returns_span (int, optional): The span in periods of the exponentially weighted expected
                returns. Defaults to 180.
            minimum_weight (float | dict[str, float], optional): The lowest weight of
                every asset, or per asset, e.g. {"AAPL": 0.05} (the others keep 0); a
                negative value allows short positions. Defaults to 0.
            maximum_weight (float | dict[str, float], optional): The highest weight of
                every asset, or per asset, e.g. {"AAPL": 0.3} (the others keep 1).
                Defaults to 1.
            sector_bounds (dict[str, tuple[float, float]] | None, optional): The minimum
                and maximum total weight per sector, e.g. {"Technology": (0, 0.4)}, with
                the sector of each asset from its company profile. Defaults to None.
            country_bounds (dict[str, tuple[float, float]] | None, optional): The minimum
                and maximum total weight per country, named in full or by its two-letter
                code, e.g. {"United States": (0, 0.6)}, with the country of each asset
                from its company profile. Defaults to None.
            net_exposure (float, optional): The sum of the weights: 1 for a fully
                invested portfolio, 0 for a market neutral one (which needs a negative
                minimum_weight). Defaults to 1.
            gross_exposure (float | None, optional): The highest sum of the absolute
                weights, which limits the leverage of a long-short portfolio, e.g. 1.6 for
                a 130/30 portfolio. Defaults to None, no limit.
            include_benchmark (bool, optional): Whether to include the benchmark as an
                asset. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.
            look_through (bool, optional): Whether the sector and country bounds count
                a fund by what it holds, its sector or country weights as
                `get_look_through_exposure` shows them, instead of by its profile, which
                holds the sector of its manager and the country it is registered in. Passed
                by name. Defaults to False.

        Returns:
            pd.DataFrame: Per asset, for the Cash (when the fraction is not one) and for the
            portfolio, the Weight, Expected Return, Volatility, Sharpe Ratio and Risk
            Contribution, with the Log Growth, the annualized average log return of each
            asset on its own and of the portfolio. Returns and volatilities are annualized.

        Notes:
        - With historical average returns the full Kelly weights tend to concentrate in the
          assets that happened to grow fastest; a fraction below one or a maximum weight
          tempers that. The expected returns only enter the approximate method; the
          exact method uses the returns themselves.
        - The log growth is the average of $$ln(1 + r)$$ per period times the number of periods
          in a year, so the growth of daily returns is comparable to that of monthly ones.
        - The weight bounds, sector and country bounds and exposures apply to the full
          Kelly portfolio; the fraction then scales it, so the weights sum to the fraction
          times the net exposure and the rest is cash.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "JNJ", "XOM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.portfolio.get_growth_optimal_weights(fraction=0.5, maximum_weight=0.4)
        ```

        Which returns:

        |           |   Weight |   Expected Return |   Volatility |   Sharpe Ratio |   Risk Contribution |   Log Growth |
        |:----------|---------:|------------------:|-------------:|---------------:|--------------------:|-------------:|
        | AAPL      |      0.1 |            0.1933 |       0.2786 |         0.5727 |              0.2141 |       0.1547 |
        | MSFT      |      0.2 |            0.2017 |       0.2572 |         0.6532 |              0.4118 |       0.1687 |
        | JNJ       |      0   |            0.0984 |       0.1673 |         0.3867 |              0      |       0.0844 |
        | XOM       |      0.2 |            0.291  |       0.2702 |         0.9522 |              0.374  |       0.2544 |
        | Cash      |      0.5 |            0.0337 |       0      |                |              0      |       0.0337 |
        | Portfolio |      1   |            0.1347 |       0.0959 |         1.0531 |              1      |       0.1301 |
        """
        returns, expected, covariance_matrix, risk_free_rate = self._get_inputs(
            period,
            include_benchmark,
            covariance,
            covariance_span,
            expected_returns,
            expected_returns_span,
        )
        weights = optimization_model.get_growth_optimal_weights(
            returns,
            expected,
            covariance_matrix,
            method,
            fraction,
            **self._get_constraints(
                returns.columns.tolist(),
                minimum_weight,
                maximum_weight,
                sector_bounds,
                country_bounds,
                look_through,
            ),
            net_exposure=net_exposure,
            gross_exposure=gross_exposure,
        )
        periods_per_year = self._get_periods_per_year(period, returns.index)
        cash = 1 - fraction * net_exposure
        growth = np.log1p(returns).mean() * periods_per_year
        portfolio_growth = (
            np.log1p(
                returns @ weights + cash * risk_free_rate / periods_per_year
            ).mean()
            * periods_per_year
        )

        # The cash is an asset without risk that earns the risk free rate; the table adds
        # it to the weights, so the portfolio's expected return and Sharpe ratio include it.
        growth["Cash"] = np.log1p(risk_free_rate / periods_per_year) * periods_per_year
        table = self._weights_table(
            weights, expected, covariance_matrix, risk_free_rate, rounding
        )
        table["Log Growth"] = growth
        table.loc[PORTFOLIO_TICKER, "Log Growth"] = portfolio_growth
        return self._round(table, rounding)

    @handle_errors
    def get_resampled_efficient_weights(
        self,
        objective: str = "maximum_sharpe",
        resamples: int = 500,
        resampling: str = "parametric",
        seed: int | None = 0,
        risk_aversion: float = 2.5,
        period: str = "daily",
        covariance: str = "sample",
        covariance_span: int = 180,
        expected_returns: str = "mean",
        expected_returns_span: int = 180,
        minimum_weight: float | dict[str, float] = 0.0,
        maximum_weight: float | dict[str, float] = 1.0,
        sector_bounds: dict[str, tuple[float, float]] | None = None,
        country_bounds: dict[str, tuple[float, float]] | None = None,
        net_exposure: float = 1.0,
        gross_exposure: float | None = None,
        current_weights: dict[str, float] | None = None,
        maximum_turnover: float | None = None,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
        *,
        look_through: bool = False,
    ) -> pd.DataFrame:
        """
        Calculate the weights of the resampled efficient portfolio (Michaud resampling).

        The resampled efficient portfolio of Michaud (1998) is the average of the optimal weights over many return
        histories that could have been observed instead of the actual one. A single optimization takes the estimated
        expected returns and covariances at face value and piles into the assets whose estimates happen to be highest;
        averaging over resampled histories only gives an asset a large weight when it earns it in most of them, which
        makes the weights more diversified and more stable from one estimate to the next.

        Every draw has as many periods as the returns. With parametric resampling, as in
        Michaud, the draws come from a multivariate normal distribution with the
        estimated expected returns and covariance; with the bootstrap they are periods of
        the actual returns drawn with replacement, which keeps their fat tails and skew.
        The objective is optimized on the sample mean and sample covariance of every draw
        within the constraints, and the weights are averaged.

        A weight in the resampled portfolio is an average over the draws, so an asset that is favoured in only a few of
        them gets a small weight even when a single optimization on the estimates would have given it a large one.
        Compare the result with the weights of the same objective on the estimates themselves: a large gap marks assets
        whose weight rests on the noise in their estimates, which the averaging spreads out.

        For more information, see the following sources:

        - Michaud, R. O. (1998). "Efficient Asset Management: A Practical Guide to Stock
          Portfolio Optimization and Asset Allocation." Harvard Business School Press.
        - Scherer, B. (2002). "Portfolio Resampling: Review and Critique." Financial
          Analysts Journal, 58(6), 98-109.

        Also known as: Michaud resampling, resampled efficiency, resampled efficient
        frontier, portfolio resampling.

        Referenced against:
        - Riskfolio-Lib, Portfolio.optimization (every draw): https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/portfolio.html#Portfolio.Portfolio.optimization

        Args:
            objective (str, optional): The portfolio optimized in every draw. Options are: "maximum_sharpe" (the
                highest Sharpe ratio), "minimum_variance" (the lowest variance), "mean_variance" (the utility with
                the risk aversion). Defaults to "maximum_sharpe".
            resamples (int, optional): The number of resampled return histories. The
                average settles as their number grows; 500 keeps the weights within
                about a percentage point of their limit for a handful of assets.
                Defaults to 500.
            resampling (str, optional): How the histories are drawn. Options are: "parametric" (a multivariate
                normal distribution with the estimated expected returns and covariance), "bootstrap" (the actual
                periods, drawn with replacement). Defaults to "parametric".
            seed (int | None, optional): The seed of the random draws; the same seed
                gives the same weights. Defaults to 0; None draws anew on every call.
            risk_aversion (float, optional): The risk aversion of the mean-variance objective. Defaults to 2.5.
            period (str, optional): The frequency of the returns. Options are: "daily" (daily returns), "weekly"
                (weekly returns), "monthly" (monthly returns), "quarterly" (quarterly returns), "yearly" (yearly
                returns). Defaults to "daily".
            covariance (str, optional): The estimator of the covariance matrix the "parametric" draws come from and
                the table reports. Options are: "sample" (the sample covariance, ddof=1), "ledoit_wolf" (shrunk
                towards the scaled identity, Ledoit and Wolf, 2004), "ledoit_wolf_constant_correlation" (shrunk
                towards the average correlation, Ledoit and Wolf, 2004), "ledoit_wolf_single_factor" (shrunk towards
                the covariance that the benchmark as a single factor implies, Ledoit and Wolf, 2003), "oas" (Oracle
                Approximating Shrinkage, Chen et al., 2010), "shrunk" (a fixed 10% towards the scaled identity),
                "semicovariance" (the co-movement below a zero return, Estrada, 2008), "exponential" (exponentially
                weighted, recent periods weigh most, RiskMetrics), "denoised" (the eigenvalues of the correlation
                matrix that random returns could produce averaged, Laloux et al., 2000), "denoised_spectral" (those
                eigenvalues set to zero), "denoised_shrink" (the noise correlations shrunk towards their diagonal,
                López de Prado, 2020), "gerber" (co-movements beyond half a standard deviation, Gerber et al.,
                2022), "factor" (the covariance of the Fama and French five factor model with OLS loadings, Fama and
                French, 1993), "minimum_covariance_determinant" (the reweighted covariance of the half of the
                periods with the smallest covariance determinant, robust to outliers, Rousseeuw and Van Driessen,
                1999), "jlogo" (the sparse inverse covariance on the TMFG planar graph of the correlations, Barfuss
                et al., 2016), "geodesic" (10% towards the scaled identity along the geodesic of the positive
                definite matrices, Bhatia, 2007), "regime_adjusted_ew" (exponentially weighted with a half-life of
                40 periods, rescaled by the recent realized against predicted risk, Paleologo, 2025), "nercome"
                (eigenvectors from one part of the periods and the variances along them from the other, averaged
                over random splits, Lam, 2016), "ccc_garch" (the next-period covariance of GARCH(1, 1) volatilities
                with constant correlations, Bollerslev, 1990), "mm" (the robust MM-estimator, Maronna et al., 2019),
                "rocke" (Rocke's robust S-estimator, Maronna et al., 2019). Defaults to "sample".
            covariance_span (int, optional): The span in periods of the exponentially weighted covariance; the
                weight of a period halves after about span / 2.9 periods. Defaults to 180.
            expected_returns (str, optional): The estimator of the expected returns the "parametric" draws are
                centred on. Options are: "mean" (the historical average), "geometric" (the compounded average),
                "exponential" (the exponentially weighted average, recent periods weigh most),
                "exponential_geometric" (that average compounded over a year), "capm" (the returns the Capital Asset
                Pricing Model implies from each asset's beta to the benchmark, Sharpe, 1964), "bayes_stein" (the
                averages shrunk towards that of the minimum variance portfolio, Jorion, 1986), "james_stein" (the
                averages shrunk towards their grand mean, James and Stein, 1961), "bodnar_okhrin_parolya" (the
                averages and their grand mean combined with optimal weights, Bodnar, Okhrin and Parolya, 2019).
                Defaults to "mean".
            expected_returns_span (int, optional): The span in periods of the exponentially weighted expected
                returns. Defaults to 180.
            minimum_weight (float | dict[str, float], optional): The lowest weight of
                every asset, or per asset, e.g. {"AAPL": 0.05} (the others keep 0); a
                negative value allows short positions. Defaults to 0.
            maximum_weight (float | dict[str, float], optional): The highest weight of
                every asset, or per asset, e.g. {"AAPL": 0.3} (the others keep 1).
                Defaults to 1.
            sector_bounds (dict[str, tuple[float, float]] | None, optional): The minimum
                and maximum total weight per sector, e.g. {"Technology": (0, 0.4)}, with
                the sector of each asset from its company profile. Defaults to None.
            country_bounds (dict[str, tuple[float, float]] | None, optional): The minimum
                and maximum total weight per country, named in full or by its two-letter
                code, e.g. {"United States": (0, 0.6)}, with the country of each asset
                from its company profile. Defaults to None.
            net_exposure (float, optional): The sum of the weights: 1 for a fully invested
                portfolio, 0 for a market neutral one. The rest, 1 minus the net exposure,
                is a Cash row at the risk free rate (negative when borrowed above one),
                which the Portfolio's Expected Return and Sharpe Ratio include. Defaults to
                1.
            gross_exposure (float | None, optional): The highest sum of the absolute
                weights, which limits the leverage of a long-short portfolio, e.g. 1.6 for
                a 130/30 portfolio. Defaults to None, no limit.
            current_weights (dict[str, float] | None, optional): The weights held now,
                e.g. {"AAPL": 0.5, "MSFT": 0.5} (an asset left out is not held), which
                the turnover is measured from; they add a Turnover column, |w_i - w0_i|
                per asset and its sum for the portfolio. Defaults to None, which uses
                the latest weights of the Portfolio the Toolkit came from when a maximum
                turnover needs them.
            maximum_turnover (float | None, optional): The highest turnover
                Σ |w_i - w0_i| from the current weights, e.g. 0.2 to trade at most 10%
                of the portfolio each way. Defaults to None, no limit.
            include_benchmark (bool, optional): Whether to include the benchmark as an
                asset. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.
            look_through (bool, optional): Whether the sector and country bounds count
                a fund by what it holds, its sector or country weights as
                `get_look_through_exposure` shows them, instead of by its profile, which
                holds the sector of its manager and the country it is registered in. Passed
                by name. Defaults to False.

        Returns:
            pd.DataFrame: Per asset and for the portfolio, the Weight (the average over
            the draws), Expected Return, Volatility, Sharpe Ratio and Risk Contribution
            from the estimated expected returns and covariance, with the Weight Standard
            Deviation over the draws per asset: how uncertain the optimal weight of the
            asset is. Returns and volatilities are annualized.

        Notes:
        - The constraints are linear (or convex, for the gross exposure and turnover), so
          the average of weights that meet them meets them too.
        - The expected returns and covariance of every draw are its sample mean and
          sample covariance; the estimators above set the distribution the parametric
          draws come from. A draw without a solution (e.g. one in which no asset beats
          the risk free rate for the maximum Sharpe ratio) is left out of the average,
          with a warning that says how many were.
        - The resampled portfolio is not on the efficient frontier of the estimates: it
          gives up some expected Sharpe ratio, measured on those estimates, for weights
          that depend less on them (Scherer, 2002).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "JNJ", "XOM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.portfolio.get_resampled_efficient_weights()[
            ["Weight", "Expected Return", "Volatility", "Sharpe Ratio", "Weight Standard Deviation"]
        ]
        ```

        Which returns:

        |           |   Weight |   Expected Return |   Volatility |   Sharpe Ratio |   Weight Standard Deviation |
        |:----------|---------:|------------------:|-------------:|---------------:|----------------------------:|
        | AAPL      |   0.097  |            0.1932 |       0.2786 |         0.5725 |                      0.1559 |
        | MSFT      |   0.2598 |            0.2017 |       0.2571 |         0.6534 |                      0.212  |
        | JNJ       |   0.2171 |            0.0987 |       0.1673 |         0.3884 |                      0.2159 |
        | XOM       |   0.4261 |            0.2911 |       0.2702 |         0.9524 |                      0.2297 |
        | Portfolio |   1      |            0.2166 |       0.1622 |         1.1273 |                             |
        """
        returns, expected, covariance_matrix, risk_free_rate = self._get_inputs(
            period,
            include_benchmark,
            covariance,
            covariance_span,
            expected_returns,
            expected_returns_span,
        )
        current = self._get_current_weights(
            current_weights, returns.columns.tolist(), maximum_turnover is not None
        )
        draws = optimization_model.get_resampled_efficient_weights(
            returns,
            expected,
            covariance_matrix,
            self._get_periods_per_year(period, returns.index),
            objective,
            resamples,
            resampling,
            seed,
            risk_free_rate,
            risk_aversion,
            **self._get_constraints(
                returns.columns.tolist(),
                minimum_weight,
                maximum_weight,
                sector_bounds,
                country_bounds,
                look_through,
            ),
            net_exposure=net_exposure,
            gross_exposure=gross_exposure,
            current_weights=current,
            maximum_turnover=maximum_turnover,
        )
        if len(draws) < resamples:
            logger.warning(
                "%d of the %d resampled histories have no %s portfolio and are left "
                "out of the average.",
                resamples - len(draws),
                resamples,
                objective.replace("_", " "),
            )
        weights = draws.mean()
        table = self._weights_table(
            weights, expected, covariance_matrix, risk_free_rate, rounding
        )
        table["Weight Standard Deviation"] = draws.std(ddof=1)
        return self._round(self._add_turnover(table, weights, current), rounding)

    @handle_errors
    def get_black_litterman_weights(
        self,
        views: dict[str, float] | None = None,
        view_confidences: dict[str, float] | None = None,
        market_weights: dict[str, float] | None = None,
        risk_aversion: float | str = 2.5,
        tau: float = 0.05,
        method: Literal["standard", "augmented", "bayesian"] = "standard",
        factor_views: dict[str, float] | None = None,
        factor_view_confidences: dict[str, float] | None = None,
        factors: pd.DataFrame | None = None,
        region: str = "United States",
        period: str = "daily",
        covariance: str = "sample",
        covariance_span: int = 180,
        minimum_weight: float | dict[str, float] = 0.0,
        maximum_weight: float | dict[str, float] = 1.0,
        sector_bounds: dict[str, tuple[float, float]] | None = None,
        country_bounds: dict[str, tuple[float, float]] | None = None,
        net_exposure: float = 1.0,
        gross_exposure: float | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
        *,
        look_through: bool = False,
    ) -> pd.DataFrame:
        """
        Calculate the Black-Litterman expected returns and the weights they lead to.

        Black-Litterman builds a portfolio from the market's weights and an investor's own views on what assets will
        return: without views it holds the market, and each view tilts the weights away from it, in proportion to the
        confidence in that view. It exists because historical average returns make mean-variance weights extreme and
        unstable, so the expected returns start instead from those at which holding the market portfolio is optimal.

        Views are absolute ({"AAPL": 0.10}: AAPL returns 10% a year in total, risk free rate included) or relative
        ({"AAPL-MSFT": 0.02}: AAPL beats MSFT by 2% a year). Without a confidence, a view is as uncertain as the
        variance of the view portfolio scaled by $$tau$$, the uncertainty of the implied returns relative to the
        covariance (He and Litterman, 1999); a confidence c scales that by $$(1 - c) / c$$, the method of Idzorek (2005)
        in the closed form of Walters (2014), so a confidence of 0.5 keeps that uncertainty and one close to 1 moves
        the return all the way to the view. The risk aversion is 2.5 by default, the value He and Litterman (1999) use
        for the world market, or the one the benchmark implies, its annualized average excess return over its
        annualized variance. The weights are the mean-variance portfolio of the posterior returns with the same risk
        aversion. Without views, or with relative views only, the risk free rate shifts every return by the same
        amount and leaves the weights unchanged; an absolute view is compared with the implied total return, so there
        it matters.

        The Black-Litterman Model of Black and Litterman (1992) combines the implied returns of the market with views on
        the assets. The implied excess returns are the reverse optimization of the market weights: the returns for which
        the market portfolio is the mean-variance optimum. A Bayesian update then blends them with the views, each weighed
        by its uncertainty.

        The formula for the Black-Litterman Model starts from the implied returns Pi, with $$delta$$ the risk aversion,
        $$Sigma$$ the annualized covariance matrix of the assets, $$w_m$$ the market weights and $$r_f$$ the risk free
        rate, which makes them total returns like the absolute views:

        - Pi = delta * Sigma * w_m + r_f

        Every view k is a row $$p_k$$ of the matrix P, the weights of its view portfolio, with the view return $$Q_k$$ and
        the uncertainty $$Omega_k$$ from $$tau$$ and the confidence $$c_k$$:

        - Omega_k = tau * p_k' * Sigma * p_k * (1 - c_k) / c_k

        The posterior returns $$mu$$ move the implied returns towards the views, and M is the uncertainty that remains in
        them:

        - mu = Pi + tau * Sigma * P' * (P * tau * Sigma * P' + Omega)^(-1) * (Q - P * Pi)
        - M = tau * Sigma - tau * Sigma * P' * (P * tau * Sigma * P' + Omega)^(-1) * P * tau * Sigma
        - Sigma_Post = Sigma + M

        A view moves not only the assets it names but every asset correlated with them, which is what keeps the
        weights balanced: a view that AAPL will do well also lifts the expected return of correlated stocks such as
        MSFT. Without views $$M = tau * Sigma$$ and the weights are the market weights.

        The Augmented Black-Litterman Model of Cheung (2009) takes views on factors next to, or instead of, views on
        the assets. The assets and the factors, by default the five factors of Fama and French (Mkt-RF, SMB, HML, RMW
        and CMA) with loadings from an OLS regression of the assets on the factors, form one vector, so a view on a
        factor ({"HML": 0.03}, value beats growth by 3% a year) moves every asset through its covariance with that
        factor.

        The formula for the Augmented Black-Litterman Model starts from the implied returns Pi of the assets and $$Pi_f$$
        of the factors, the factor premiums the market portfolio implies, with $$delta$$ the risk aversion, $$Sigma$$ the
        annualized covariance matrix of the assets, $$Sigma_f$$ that of the factors, B the loadings of the assets on the
        factors, $$w_m$$ the market weights and $$r_f$$ the risk free rate:

        - Pi = delta * Sigma * w_m + r_f
        - Pi_f = delta * Sigma_f * B' * w_m

        It stacks the two into $$Pi_a$$, with the covariance $$Sigma_a$$ that holds $$Sigma$$, $$B * Sigma_f$$, its
        transpose and $$Sigma_f$$ as its four blocks, and the views on assets and factors as the rows of $$P_a$$ with the
        view returns Q and the uncertainties $$Omega_k$$ from $$tau$$ and the confidence $$c_k$$:

        - Omega_k = tau * p_k' * Sigma_a * p_k * (1 - c_k) / c_k
        - mu_a = Pi_a + tau * Sigma_a * P_a' * (P_a * tau * Sigma_a * P_a' + Omega)^(-1) * (Q - P_a * Pi_a)

        The posterior returns of the assets are the asset part of $$mu_a$$. Factor views are premiums, without the risk
        free rate; without factor views and with the factors left out, it is the Black-Litterman Model itself.

        Compare the posterior return of each asset with its implied return: a move for an asset that no view names shows
        how much its loading on the viewed factors carries the change, which is the channel the augmented model adds to
        the asset-only one. A factor view that the implied premium already matches leaves the returns where they were,
        so a result far from the implied return needs a view that the market portfolio does not agree with.

        The Bayesian Black-Litterman Model of Kolm and Ritter (2017) puts the views on the factors of a factor model
        rather than on the assets: the prior is the factor model itself, with the historical average factor returns as
        the prior factor premiums, the views update those premiums, and the asset returns follow from the model. It
        takes views on the factors only, never on the assets, and needs no market weights.

        The formula for the Bayesian Black-Litterman Model starts from the prior factor premiums $$mu_f$$, the historical
        average factor returns with uncertainty $$tau * Sigma_f$$, and the views on the factors as the rows of P with the
        view returns Q and the uncertainties Omega; the posterior premiums $$Pi_hat$$ and their uncertainty $$S_hat$$ are:

        - S_hat = tau * Sigma_f - tau * Sigma_f * P' * (P * tau * Sigma_f * P' + Omega)^(-1) * P * tau * Sigma_f
        - Pi_hat = mu_f + tau * Sigma_f * P' * (P * tau * Sigma_f * P' + Omega)^(-1) * (Q - P * mu_f)

        The asset returns and their covariance follow from the factor model, with $$alpha$$ the intercepts, B the loadings
        and D the residual variances of the assets:

        - mu = alpha + B * Pi_hat
        - Sigma_Post = B * Sigma_f * B' + D + B * S_hat * B'

        Without views the expected return of every asset is its average return, $$alpha + B * mu_f$$, and the weights are
        the mean-variance portfolio of $$mu$$ and $$Sigma_Post$$; a view on a factor moves every asset in proportion to
        its loading on that factor.

        The posterior covariance adds the uncertainty of the premiums to the factor covariance and the residual
        variance, so the residual part does not shrink with the views: an asset with a large residual variance keeps its
        risk whatever is said about the factors. The intercept of each asset is not moved by the views, so an asset with
        a high intercept keeps part of its return from the history however the views are set.

        For more information, see the following papers:

        - Black-Litterman Model: Black, F. and Litterman, R. (1992). "Global Portfolio Optimization." Financial
          Analysts Journal, 48(5), 28-43.
        - Black-Litterman Model: He, G. and Litterman, R. (1999). "The Intuition Behind Black-Litterman Model
          Portfolios." Goldman Sachs Investment Management Research.
        - Black-Litterman Model: Idzorek, T. (2005). "A Step-by-Step Guide to the Black-Litterman Model: Incorporating
          User-Specified Confidence Levels." Working paper.
        - Black-Litterman Model: Walters, J. (2014). "The Black-Litterman Model in Detail." SSRN Working Paper
          1314585.
        - Augmented Black-Litterman Model: Cheung, W. (2009). "The Augmented Black-Litterman Model: A Ranking-Free
          Approach to Factor-Based Portfolio Construction and Beyond." SSRN Working Paper 1347648.
        - Bayesian Black-Litterman Model: Kolm, P. and Ritter, G. (2017). "On the Bayesian Interpretation of
          Black-Litterman." European Journal of Operational Research, 258(2), 564-572.

        Also known as:
        - Black-Litterman Model: BL model, equilibrium returns with views, implied returns
        - Augmented Black-Litterman Model: augmented Black-Litterman, factor views
        - Bayesian Black-Litterman Model: Bayesian Black-Litterman, BLB, factor model views

        Referenced against:
        - PyPortfolioOpt, BlackLittermanModel (Black-Litterman Model): https://github.com/PyPortfolio/PyPortfolioOpt/blob/v1.6.0/pypfopt/black_litterman.py#L86
        - Riskfolio-Lib, augmented_black_litterman (Augmented Black-Litterman Model): https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/parameters.html#ParamsEstimation.augmented_black_litterman
        - Riskfolio-Lib, black_litterman_bayesian (Bayesian Black-Litterman Model): https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/parameters.html#ParamsEstimation.black_litterman_bayesian

        Shares similar logic:
        - Riskfolio-Lib, black_litterman (Black-Litterman Model): https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/parameters.html#ParamsEstimation.black_litterman
        - PyPortfolioOpt, market_implied_risk_aversion: https://pyportfolioopt.readthedocs.io/en/latest/BlackLitterman.html#pypfopt.black_litterman.market_implied_risk_aversion

        Args:
            views (dict[str, float] | None, optional): The annualized views, absolute views
                as total returns, as described above, for the standard and augmented models (the
                Bayesian model takes factor views only). Defaults to None, which returns the
                market implied returns.
            view_confidences (dict[str, float] | None, optional): The confidence per view,
                between 0 and 1. Defaults to None, which sets each view's uncertainty to the
                variance of the view scaled by tau.
            market_weights (dict[str, float] | None, optional): The market weight per asset.
                Defaults to None, which uses today's market capitalizations of the assets
                (whatever the date range) in one currency: that of the Toolkit, or otherwise
                USD at the latest exchange rate. Pass the weights of another date to weigh
                the assets as they were then.
            risk_aversion (float | str, optional): The risk aversion δ of the market, or
                "market" for the one the benchmark implies, (E[r_m] - r_f) / σ²_m, with
                the benchmark's arithmetic average return and variance (ddof=1) per
                period both annualized by the number of periods in a year, on the periods
                of the assets' returns (a benchmark return of a period that is left out is
                carried into the next one, compounded). Defaults to 2.5.
            tau (float, optional): The uncertainty of the implied returns relative to the
                covariance matrix. Defaults to 0.05.
            method (str, optional): The model. Options are: "standard" (Black-Litterman Model, views on assets),
                "augmented" (Augmented Black-Litterman Model, views on assets and factors), "bayesian" (Bayesian
                Black-Litterman Model, views on factors only, given as factor_views). Defaults to "standard".
            factor_views (dict[str, float] | None, optional): The annualized views on factors, a premium ({"HML":
                0.03}) or the difference of two ({"SMB-HML": 0.01}), for the augmented and Bayesian models. Defaults
                to None.
            factor_view_confidences (dict[str, float] | None, optional): The confidence per
                factor view, between 0 and 1. Defaults to None, which sets each view's
                uncertainty to the variance of the view scaled by tau.
            factors (pd.DataFrame | None, optional): The factor returns, one column per
                factor, at the frequency of the period. Defaults to None, the Fama and
                French five factors of the region.
            region (str, optional): The region of the Fama and French factors. Defaults to
                "United States".
            period (str, optional): The frequency of the returns the covariance matrix is estimated from. Options
                are: "daily" (daily returns), "weekly" (weekly returns), "monthly" (monthly returns), "quarterly"
                (quarterly returns), "yearly" (yearly returns). Defaults to "daily".
            covariance (str, optional): The estimator of the covariance matrix. The shrinkage and denoised
                estimators stabilize the weights when there are many assets compared to the number of periods.
                Options are: "sample" (the sample covariance, ddof=1), "ledoit_wolf" (shrunk towards the scaled
                identity, Ledoit and Wolf, 2004), "ledoit_wolf_constant_correlation" (shrunk towards the average
                correlation, Ledoit and Wolf, 2004), "ledoit_wolf_single_factor" (shrunk towards the covariance that
                the benchmark as a single factor implies, Ledoit and Wolf, 2003), "oas" (Oracle Approximating
                Shrinkage, Chen et al., 2010), "shrunk" (a fixed 10% towards the scaled identity), "semicovariance"
                (the co-movement below a zero return, Estrada, 2008), "exponential" (exponentially weighted, recent
                periods weigh most, RiskMetrics), "denoised" (the eigenvalues of the correlation matrix that random
                returns could produce averaged, Laloux et al., 2000), "denoised_spectral" (those eigenvalues set to
                zero), "denoised_shrink" (the noise correlations shrunk towards their diagonal, López de Prado,
                2020), "gerber" (co-movements beyond half a standard deviation, Gerber et al., 2022), "factor" (the
                covariance of the Fama and French five factor model with OLS loadings, Fama and French, 1993),
                "minimum_covariance_determinant" (the reweighted covariance of the half of the periods with the
                smallest covariance determinant, robust to outliers, Rousseeuw and Van Driessen, 1999), "jlogo" (the
                sparse inverse covariance on the TMFG planar graph of the correlations, Barfuss et al., 2016),
                "geodesic" (10% towards the scaled identity along the geodesic of the positive definite matrices,
                Bhatia, 2007), "regime_adjusted_ew" (exponentially weighted with a half-life of 40 periods, rescaled
                by the recent realized against predicted risk, Paleologo, 2025), "nercome" (eigenvectors from one
                part of the periods and the variances along them from the other, averaged over random splits, Lam,
                2016), "ccc_garch" (the next-period covariance of GARCH(1, 1) volatilities with constant
                correlations, Bollerslev, 1990), "mm" (the robust MM-estimator, Maronna et al., 2019), "rocke"
                (Rocke's robust S-estimator, Maronna et al., 2019). Defaults to "sample".
            covariance_span (int, optional): The span in periods of the exponentially weighted covariance; the
                weight of a period halves after about span / 2.9 periods. Defaults to 180.
            minimum_weight (float | dict[str, float], optional): The lowest weight of
                every asset, or per asset, e.g. {"AAPL": 0.05} (the others keep 0); a
                negative value allows short positions. Defaults to 0.
            maximum_weight (float | dict[str, float], optional): The highest weight of
                every asset, or per asset, e.g. {"AAPL": 0.3} (the others keep 1).
                Defaults to 1.
            sector_bounds (dict[str, tuple[float, float]] | None, optional): The minimum
                and maximum total weight per sector, e.g. {"Technology": (0, 0.4)}, with
                the sector of each asset from its company profile. Defaults to None.
            country_bounds (dict[str, tuple[float, float]] | None, optional): The minimum
                and maximum total weight per country, named in full or by its two-letter
                code, e.g. {"United States": (0, 0.6)}, with the country of each asset
                from its company profile. Defaults to None.
            net_exposure (float, optional): The sum of the weights: 1 for a fully invested
                portfolio, 0 for a market neutral one (which needs a negative
                minimum_weight). The rest, 1 minus the net exposure, is a Cash row at the
                risk free rate (negative when borrowed above one), which the Portfolio's
                Expected Return and Sharpe Ratio include. Defaults to 1.
            gross_exposure (float | None, optional): The highest sum of the absolute
                weights, which limits the leverage of a long-short portfolio, e.g. 1.6 for
                a 130/30 portfolio. Defaults to None, no limit.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.
            look_through (bool, optional): Whether the sector and country bounds count
                a fund by what it holds, its sector or country weights as
                `get_look_through_exposure` shows them, instead of by its profile, which
                holds the sector of its manager and the country it is registered in. Passed
                by name. Defaults to False.

        Returns:
            pd.DataFrame: Per asset its Market Weight, Implied Return, Black-Litterman Return
            (both annualized total returns), Posterior Volatility (annualized) and the
            resulting Weight; with the Bayesian model the Prior Return in place of the
            Market Weight and Implied Return.

        Notes:
        - The Posterior Volatility is the square root of the diagonal of the posterior covariance matrix, Σ + M for
          the standard and augmented models (He and Litterman, 1999): the volatility to expect for each asset once
          the estimation error of its return is counted too. The weights use Σ itself, so that without views they
          are the market weights.
        - The posterior returns are computed as Π + τΣP'(PτΣP' + Ω)⁻¹(Q - PΠ), the same as the textbook
          ((τΣ)⁻¹ + P'Ω⁻¹P)⁻¹((τΣ)⁻¹Π + P'Ω⁻¹Q) without inverting Σ or Ω, so a singular covariance and a
          view with full confidence work.
        - The risk aversion the market implies is refused when the benchmark earned no more than
          the risk free rate over the period, as that implies no positive risk aversion.
        - The factor models are estimated on the periods in which the assets and the
          factors all have a return.
        - The augmented model agrees with Riskfolio-Lib's `augmented_black_litterman` (with τ =
          1 / T, its choice) when the loadings hold no intercept: Riskfolio-Lib adds the
          intercepts to the posterior returns when they do, which Cheung (2009) does not.
          It does not invert the stacked covariance, which is singular when an asset is
          itself a factor (the benchmark and Mkt-RF), where Riskfolio-Lib's inverse
          loses its accuracy.
        - The Bayesian model takes the prior N(μ_f, τΣ_f); Riskfolio-Lib's
          `black_litterman_bayesian` takes N(μ_f, Σ_f) with views of uncertainty
          τ p'Σ_f p, τ = 1 / T, which gives the result here with a tau of 1 and a confidence
          of $$T / (T + 1)$$ for every view.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "JNJ", "XOM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.portfolio.get_black_litterman_weights(
            views={"XOM": 0.10, "AAPL-MSFT": 0.02}
        )
        ```

        Which returns:

        |      |   Market Weight |   Implied Return |   Black-Litterman Return |   Posterior Volatility |   Weight |
        |:-----|----------------:|-----------------:|-------------------------:|-----------------------:|---------:|
        | AAPL |          0.4861 |           0.1751 |                   0.1772 |                 0.2846 |   0.4727 |
        | MSFT |          0.3834 |           0.1538 |                   0.1556 |                 0.2631 |   0.3768 |
        | JNJ  |          0.0647 |           0.0511 |                   0.0522 |                 0.1714 |   0.016  |
        | XOM  |          0.0658 |           0.0697 |                   0.0847 |                 0.2736 |   0.1345 |
        """
        methods = ("standard", "augmented", "bayesian")
        check_option("method", method, methods)
        if method == "standard" and factor_views:
            raise InvalidArgumentError(
                "Factor views need method='augmented' or method='bayesian'."
            )
        if method == "bayesian" and views:
            raise InvalidArgumentError(
                "The Bayesian model takes views on factors only; use factor_views."
            )
        returns, _, covariance_matrix, risk_free_rate = self._get_inputs(
            period, False, covariance, covariance_span
        )
        assets = covariance_matrix.index.tolist()

        if risk_aversion == "market":
            benchmark = self._get_benchmark_returns(period, returns.index)
            if benchmark is None:
                raise InvalidArgumentError(
                    "The market risk aversion needs a benchmark; set benchmark_ticker in the Toolkit "
                    "or pass a number as risk_aversion."
                )
            risk_aversion = optimization_model.get_market_implied_risk_aversion(
                benchmark,
                self._get_periods_per_year(period, returns.index),
                risk_free_rate,
            )
        elif isinstance(risk_aversion, str):
            raise InvalidArgumentError(
                f"The risk aversion must be a number or 'market', not '{risk_aversion}'."
            )

        if method != "standard":
            periods_per_year = self._get_periods_per_year(period, returns.index)
            aligned, factor_returns = self._align_factors(
                returns, self._get_factor_returns(period, factors, region)
            )
            loadings = estimation_model.get_factor_loadings(aligned, factor_returns)
            factor_covariance = factor_returns.cov() * periods_per_year

        if method == "bayesian":
            _, _, residual_variance = estimation_model.get_factor_model(
                aligned, factor_returns, loadings
            )
            black_litterman, posterior_covariance = (
                optimization_model.get_bayesian_black_litterman_returns(
                    loadings.assign(Intercept=loadings["Intercept"] * periods_per_year),
                    factor_returns.mean() * periods_per_year,
                    factor_covariance,
                    residual_variance * periods_per_year,
                    factor_views or {},
                    factor_view_confidences,
                    tau,
                )
            )
            weights = optimization_model.get_mean_variance_weights(
                black_litterman["Black-Litterman Return"],
                posterior_covariance,
                risk_aversion=risk_aversion,
                **self._get_constraints(
                    assets,
                    minimum_weight,
                    maximum_weight,
                    sector_bounds,
                    country_bounds,
                    look_through,
                ),
                net_exposure=net_exposure,
                gross_exposure=gross_exposure,
            )
            table = pd.concat(
                [
                    black_litterman,
                    pd.Series(
                        np.sqrt(np.diag(posterior_covariance)),
                        index=posterior_covariance.index,
                        name="Posterior Volatility",
                    ),
                    weights,
                ],
                axis=1,
            )
            return self._round(table, rounding)

        if market_weights is not None:
            market = pd.Series(market_weights, dtype=float).reindex(assets)
        else:
            profile = self._get_profile(
                "pass the market weights of the assets with market_weights"
            )
            # Market caps in different listing currencies are only comparable in one.
            market_caps, currency = (
                self._market_cap_function()
                if self._market_cap_function is not None
                else None
            ) or (profile.loc["Market Capitalization"], "")
            market = pd.to_numeric(market_caps.reindex(assets), errors="coerce")
            logger.warning(
                "The market weights are the assets' market capitalizations of today%s, "
                "whatever the date range; pass market_weights for those of another date.",
                f" in {currency}" if currency else "",
            )
        if market.isna().any():
            missing = ", ".join(market[market.isna()].index)
            raise ValueError(
                f"No market weight for {missing}; pass market_weights explicitly."
            )

        if method == "augmented":
            black_litterman, posterior_covariance = (
                optimization_model.get_augmented_black_litterman_returns(
                    covariance_matrix,
                    market,
                    factor_covariance,
                    loadings.drop(columns="Intercept"),
                    views=views,
                    view_confidences=view_confidences,
                    factor_views=factor_views,
                    factor_view_confidences=factor_view_confidences,
                    risk_aversion=risk_aversion,
                    tau=tau,
                    risk_free_rate=risk_free_rate,
                )
            )
        else:
            black_litterman, posterior_covariance = (
                optimization_model.get_black_litterman_returns(
                    covariance_matrix,
                    market,
                    views=views,
                    view_confidences=view_confidences,
                    risk_aversion=risk_aversion,
                    tau=tau,
                    risk_free_rate=risk_free_rate,
                )
            )
        weights = optimization_model.get_mean_variance_weights(
            black_litterman["Black-Litterman Return"],
            covariance_matrix,
            risk_aversion=risk_aversion,
            **self._get_constraints(
                assets,
                minimum_weight,
                maximum_weight,
                sector_bounds,
                country_bounds,
                look_through,
            ),
            net_exposure=net_exposure,
            gross_exposure=gross_exposure,
        )
        table = pd.concat(
            [
                (market / market.sum()).rename("Market Weight"),
                black_litterman,
                pd.Series(
                    np.sqrt(np.diag(posterior_covariance)),
                    index=posterior_covariance.index,
                    name="Posterior Volatility",
                ),
                weights,
            ],
            axis=1,
        )
        return self._round(table, rounding)

    @handle_errors
    def get_weight_limit_check(
        self,
        weights: dict[str, float] | None = None,
        minimum_weight: float | dict[str, float] = 0.0,
        maximum_weight: float | dict[str, float] = 1.0,
        sector_bounds: dict[str, tuple[float, float]] | None = None,
        country_bounds: dict[str, tuple[float, float]] | None = None,
        net_exposure: float = 1.0,
        gross_exposure: float | None = None,
        current_weights: dict[str, float] | None = None,
        maximum_turnover: float | None = None,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
        *,
        look_through: bool = False,
    ) -> pd.DataFrame:
        """
        Check weights against the limits the optimizers take: per limit the value the weights
        give it, the limit and how far the value is over or under it.

        The optimizers find weights that meet a set of limits; this checks weights that already exist, such as
        those held now or those of a proposal, against the same limits. The weights are checked as they are given:
        they are not scaled to sum to one and nothing is optimized. Every limit is read as the optimizers read it:

        - Per asset, the weight $$w_i$$ against the minimum and maximum weight.
        - Per sector and country with bounds, the total weight of its assets, the sum of their $$w_i$$.
        - The net exposure $$sum(i=1..N, w_i)$$, which the optimizers hold at exactly the net exposure asked for.
        - The gross exposure $$sum(i=1..N, abs(w_i))$$ against the gross exposure limit, when given.
        - The turnover $$sum(i=1..N, abs(w_i - w_{0,i}))$$ from the current weights $$w_{0,i}$$ against
          the maximum turnover, when there are current weights.

        Read each row as one limit: a Difference of zero, shown as Within in the Result column, means the weights meet
        it, and a positive or negative Difference is the amount by which the value is over the maximum or under the
        minimum, in the same decimal units as the weights. The Result column restates that amount in percentage points,
        and a breach here is a breach of the weights as given, because nothing is scaled or repaired.

        For more information, see the following paper, which the turnover is defined as in:

        - Lobo, M. S., Fazel, M. and Boyd, S. (2007). "Portfolio Optimization with Linear
          and Fixed Transaction Costs." Annals of Operations Research, 152(1), 341-365.

        Also known as: constraint check, limit check, compliance check, mandate check,
        investment guideline check.

        Data source:
        - FinancialModelingPrep, Company Profile Data (profile):
          https://site.financialmodelingprep.com/developer/docs/stable/profile-symbol

        Args:
            weights (dict[str, float] | None, optional): The weight per asset to check, e.g.
                {"AAPL": 0.38, "MSFT": 0.62}; an asset left out has a weight of 0. Defaults to
                None, which uses the latest weights of the Portfolio the Toolkit came from, as
                they are (the same weights the turnover is then measured from). Without
                such a Portfolio the weights are needed: equal weights are not assumed, as
                they are nobody's holdings. A latest weight the Portfolio does not know (a
                holding has no price) is refused for an asset that is checked, not read as 0.
            minimum_weight (float | dict[str, float], optional): The lowest weight of
                every asset, or per asset, e.g. {"AAPL": 0.05} (the others keep 0); a
                negative value allows short positions. Defaults to 0.
            maximum_weight (float | dict[str, float], optional): The highest weight of
                every asset, or per asset, e.g. {"AAPL": 0.3} (the others keep 1).
                Defaults to 1.
            sector_bounds (dict[str, tuple[float, float]] | None, optional): The minimum
                and maximum total weight per sector, e.g. {"Technology": (0, 0.4)}, with
                the sector of each asset from its company profile. Defaults to None.
            country_bounds (dict[str, tuple[float, float]] | None, optional): The minimum
                and maximum total weight per country, named in full or by its two-letter
                code, e.g. {"United States": (0, 0.6)}, with the country of each asset
                from its company profile. Defaults to None.
            net_exposure (float, optional): The sum the weights should have: 1 for a fully
                invested portfolio, 0 for a market neutral one. Defaults to 1.
            gross_exposure (float | None, optional): The highest sum of the absolute
                weights, e.g. 1.6 for a 130/30 portfolio. Defaults to None, no limit.
            current_weights (dict[str, float] | None, optional): The weights held now,
                e.g. {"AAPL": 0.5, "MSFT": 0.5} (an asset left out is not held), which
                the turnover is measured from. Defaults to None, which uses the latest
                weights of the Portfolio the Toolkit came from when a maximum turnover
                needs them.
            maximum_turnover (float | None, optional): The highest turnover
                Σ |w_i - w0_i| from the current weights, e.g. 0.2 to trade at most 10%
                of the portfolio each way. Defaults to None, no limit.
            include_benchmark (bool, optional): Whether to include the benchmark as an
                asset. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.
            look_through (bool, optional): Whether the sector and country bounds count
                a fund by what it holds, its sector or country weights as
                `get_look_through_exposure` shows them, instead of by its profile, which
                holds the sector of its manager and the country it is registered in. Passed
                by name. Defaults to False.

        Returns:
            pd.DataFrame: Per limit the Value the weights give it, its Minimum and Maximum
            (NaN where there is none), the Difference (the value minus the limit it is
            outside of: positive when over the maximum, negative when under the minimum,
            0 when within) and the Result in words: "Within", "No limit" or the difference
            in percentage points, e.g. "8 percentage points over".

        Notes:
        - A value is compared with its limit as the optimizers compare the weights they
          find, within their tolerance of 1e-8, so the weights an optimizer returns pass
          the limits it was given. Weights copied from a rounded table can be outside a
          limit by that rounding; a Difference smaller than the rounding is shown unrounded.
        - Each row checks one limit, within that tolerance. Whether any weights can meet
          all the limits together, which an optimizer checks before it starts, is another
          question and not asked here: limits that contradict each other are checked row
          by row, and so is a net exposure of 0 without short positions, which only a
          portfolio that holds nothing meets.
        - Limits that cannot be read (a value that is not a finite number, a minimum above
          its maximum) are refused.
        - The sector and country of each asset are those of its company profile, as for
          the optimizers (an asset without one, such as the benchmark, is in none). With
          look-through they are what the assets hold, also as for the optimizers:
          the Value of a sector or country is $$sum(i=1..N, s_{i,g} * w_i)$$, a fund by its
          share $$s_{i,g}$$ in it and a stock fully towards its own.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "JNJ", "XOM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
        )

        toolkit.portfolio.get_weight_limit_check(
            weights={"AAPL": 0.38, "MSFT": 0.32, "JNJ": 0.2, "XOM": 0.1},
            maximum_weight=0.3,
            sector_bounds={"Technology": (0, 0.6)},
            current_weights={"AAPL": 0.25, "MSFT": 0.25, "JNJ": 0.25, "XOM": 0.25},
            maximum_turnover=0.2,
        )
        ```

        Which returns:

        | Limit             |   Value |   Minimum |   Maximum |   Difference | Result                    |
        |:------------------|--------:|----------:|----------:|-------------:|:--------------------------|
        | Weight AAPL       |    0.38 |         0 |       0.3 |         0.08 | 8 percentage points over  |
        | Weight MSFT       |    0.32 |         0 |       0.3 |         0.02 | 2 percentage points over  |
        | Weight JNJ        |    0.2  |         0 |       0.3 |         0    | Within                    |
        | Weight XOM        |    0.1  |         0 |       0.3 |         0    | Within                    |
        | Sector Technology |    0.7  |         0 |       0.6 |         0.1  | 10 percentage points over |
        | Net Exposure      |    1    |         1 |       1   |         0    | Within                    |
        | Turnover          |    0.4  |           |       0.2 |         0.2  | 20 percentage points over |
        """
        assets = self._get_assets(include_benchmark)
        latest = (self._portfolio_weights or {}).get("daily", pd.DataFrame())
        # A weight the Portfolio does not know is not a weight of 0: for an asset that is
        # checked it is refused where it would be read, as the weights to check or the
        # weights to trade from. An asset the Portfolio does not hold has a weight of 0.
        unknown = (
            []
            if latest.empty
            else [
                asset
                for asset in latest.columns[latest.iloc[-1].isna()]
                if asset in assets
            ]
        )
        if unknown and (
            weights is None
            or (current_weights is None and maximum_turnover is not None)
        ):
            # The benchmark by its ticker: handle_errors reads an error that names the
            # Benchmark as a benchmark that is not set.
            names = [
                str(
                    self._benchmark_name
                    if asset == BENCHMARK_TICKER and self._benchmark_name
                    else asset
                )
                for asset in unknown
            ]
            raise ValueError(
                "The latest weights of the Portfolio are unknown for "
                f"{', '.join(names)} (a holding has no price); pass "
                + ("the weights to check" if weights is None else "current_weights")
                + " instead."
            )
        if weights is None and latest.empty:
            # Equal weights, the default of the measures of a portfolio, are no holdings
            # to check: a row could read "Within" for weights nobody has.
            raise InvalidArgumentError(
                "No weights are given and the Toolkit does not come from a Portfolio, so "
                "there are no weights to check: pass the weights."
            )
        if weights is None:
            # As they are, which the turnover is measured from as well, and not scaled to
            # one as for the measures of a fully invested portfolio (_resolve_weights).
            given = latest.iloc[-1].reindex(assets).fillna(0).astype(float)
        else:
            given = pd.Series(weights, dtype=float)
            check_weight_assets(given.index, assets, self._benchmark_name)
            given = given.reindex(assets, fill_value=0.0)
        table = optimization_model.get_weight_limit_check(
            given,
            **self._get_constraints(
                assets,
                minimum_weight,
                maximum_weight,
                sector_bounds,
                country_bounds,
                look_through,
            ),
            net_exposure=net_exposure,
            gross_exposure=gross_exposure,
            current_weights=self._get_current_weights(
                current_weights, assets, maximum_turnover is not None
            ),
            maximum_turnover=maximum_turnover,
        )
        rounded = self._round(table, rounding)
        # A difference smaller than the rounding is kept (to ten decimals, past the
        # tolerance of the comparison), so that it does not read as 0 next to the Result
        # that names it.
        rounded["Difference"] = rounded["Difference"].where(
            rounded["Difference"] != 0, table["Difference"].round(10)
        )
        return rounded
