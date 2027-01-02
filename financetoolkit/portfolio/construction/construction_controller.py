"""Portfolio Construction Module"""

__docformat__ = "google"

from collections.abc import Callable

import numpy as np
import pandas as pd

from financetoolkit.portfolio.construction.analysis.analysis_controller import (
    AnalysisConstruction,
)
from financetoolkit.portfolio.construction.attribution.attribution_controller import (
    AttributionConstruction,
)
from financetoolkit.portfolio.construction.optimization import optimization_model
from financetoolkit.portfolio.construction.optimization.optimization_controller import (
    OptimizationConstruction,
)
from financetoolkit.portfolio.helpers import (
    BENCHMARK_TICKER,
    PORTFOLIO_TICKER,
    WEIGHT_SUM_TOLERANCE,
    check_weight_assets,
)
from financetoolkit.risk.helpers import trades_on_weekends
from financetoolkit.utilities.dataframe_model import filter_shown_columns
from financetoolkit.utilities.error_model import InvalidArgumentError, check_period
from financetoolkit.utilities.logger_model import get_logger
from financetoolkit.utilities.sources_model import track_sources
from financetoolkit.utilities.statistics_model import PERIODS_PER_YEAR, apply_rounding

logger = get_logger()


PERIODS = ["daily", "weekly", "monthly", "quarterly", "yearly"]


# The number of daily periods by which an asset's first return may follow that of the others
# before it counts as a later listing that shortens the sample, rather than a market that was
# closed on the first days (a long weekend).
LATE_LISTING_PERIODS = 5


@filter_shown_columns
@track_sources
class PortfolioConstructionBase:
    """
    The data every portfolio construction topic shares: the assets, returns, risk-free rate, benchmark, current weights, constraints and the weights table.
    """

    def __init__(
        self,
        tickers: str | list[str],
        historical_data: dict[str, pd.DataFrame] | None = None,
        risk_free_rate_data: dict[str, pd.Series] | None = None,
        benchmark_name: str | None = None,
        portfolio_weights: dict | None = None,
        price_function: Callable[[list[str], str, str], pd.DataFrame] | None = None,
        profile_function: Callable[[], pd.DataFrame] | None = None,
        market_cap_function: Callable[[], tuple[pd.Series, str] | None] | None = None,
        fund_function: Callable[[str, list[str]], pd.DataFrame] | None = None,
        currency_function: Callable[[], pd.Series] | None = None,
        rounding: int | None = 4,
        start_date: str | None = None,
        end_date: str | None = None,
    ):
        """
        Initializes the Portfolio Construction Controller Class.

        Args:
            tickers (str | list[str]): The tickers of the Toolkit instance.
            historical_data (dict[str, pd.DataFrame] | None, optional): The historical data
                per period. Defaults to None.
            risk_free_rate_data (dict[str, pd.Series] | None, optional): The annualized
                risk free rate per period. Defaults to None.
            benchmark_name (str | None, optional): The ticker of the benchmark, e.g. "SPY".
                Defaults to None.
            portfolio_weights (dict | None, optional): The weights of a Portfolio over time,
                per period, used when no weights are given. Defaults to None.
            price_function (Callable | None, optional): Retrieves the daily prices of other
                tickers over a date range, for stress tests and sector returns. Defaults
                to None.
            profile_function (Callable | None, optional): Retrieves the company profiles
                (sector, country, market capitalization); with the provider's isEtf and
                isFund rows the look-through bounds tell a stock from a fund. Defaults
                to None.
            market_cap_function (Callable | None, optional): Retrieves today's market
                capitalization of the assets in one currency, with that currency. Defaults
                to None, which takes them from the profiles as they are.
            fund_function (Callable | None, optional): Retrieves the sector, country or
                holding weights of funds. Defaults to None.
            currency_function (Callable | None, optional): Retrieves the currency each
                asset is listed in, which its prices are quoted in. Defaults to None.
            rounding (int | None, optional): The number of decimals to round the results
                to. Defaults to 4.
            start_date (str | None, optional): The start date of the data. Defaults to None.
            end_date (str | None, optional): The end date of the data. Defaults to None.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "JNJ", "XOM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.portfolio.get_maximum_sharpe_weights()
        ```
        """
        self._tickers = [tickers] if isinstance(tickers, str) else list(tickers)
        self._historical_data = historical_data if historical_data is not None else {}
        self._risk_free_rate_data = (
            risk_free_rate_data if risk_free_rate_data is not None else {}
        )
        self._benchmark_name = benchmark_name
        self._portfolio_weights = portfolio_weights
        self._price_function = price_function
        self._profile_function = profile_function
        self._market_cap_function = market_cap_function
        self._fund_function = fund_function
        self._currency_function = currency_function
        self._currencies: pd.Series | None = None
        self._rounding: int | None = rounding
        self._start_date = start_date
        self._end_date = end_date
        self._profile: pd.DataFrame | None = None
        self._factor_datasets: dict[str, pd.DataFrame] = {}

    def _get_assets(self, include_benchmark: bool = False) -> list[str]:
        """The assets to build the portfolio from, without the Portfolio pseudo-ticker."""
        assets = [
            ticker
            for ticker in self._tickers
            if ticker not in (PORTFOLIO_TICKER, BENCHMARK_TICKER)
        ]
        if include_benchmark:
            assets.append(BENCHMARK_TICKER)
        return assets

    def _get_loaded_assets(self, period: str, include_benchmark: bool) -> list[str]:
        """The assets with returns in the historical data of the period."""
        check_period(period, PERIODS)
        columns = self._historical_data[period]["Return"].columns
        return [
            asset for asset in self._get_assets(include_benchmark) if asset in columns
        ]

    def _get_currencies(self, assets: list[str]) -> pd.Series:
        """
        The currency each asset is listed in, which its prices are quoted in, for the
        assets whose currency is known; pence (GBp) and pounds (GBP) are kept apart.
        """
        if self._currencies is None:
            currencies = (
                self._currency_function()
                if self._currency_function is not None
                else None
            )
            self._currencies = (
                currencies if currencies is not None else pd.Series(dtype=object)
            )
        currencies = self._currencies.reindex(assets)
        return currencies[
            currencies.map(lambda value: isinstance(value, str) and value != "")
        ]

    def _check_currencies(self, assets: list[str]) -> None:
        """
        Logs a warning when the assets are listed in different currencies: their prices and
        returns are taken as listed, not converted, so a weighted sum adds up returns in
        each asset's own currency, without the moves of the exchange rates between them.
        """
        currencies = self._get_currencies(assets)
        if len(set(currencies)) > 1:
            logger.warning(
                "The assets' prices are in different currencies (%s) and are not converted: "
                "each return is in its asset's own listing currency, without the exchange rate "
                "moves an investor in one currency sees.",
                ", ".join(
                    f"{asset}: {currency}" for asset, currency in currencies.items()
                ),
            )

    def _get_returns(
        self, period: str, include_benchmark: bool, assets: list[str] | None = None
    ) -> pd.DataFrame:
        """
        The returns of the assets between the periods in which every one of them has a
        return. A period in which an asset has no return (its market was closed) is left out,
        and the returns of the other assets in it are carried into the next period that is
        kept, compounded, so no return is lost: $$prod(1 + r_t) - 1$$ over the periods since the
        last one kept. The periods before an asset's first return stay out, so a late listing
        shortens the sample of every asset, which a logged warning names.

        An optimizer chooses among all loaded assets, so all of them decide the periods; the
        weights of a given portfolio pass only the assets it holds, so an asset it leaves out
        (with a shorter history) does not shorten its sample.
        """
        if assets is None:
            assets = self._get_loaded_assets(period, include_benchmark)
            if len(assets) < 2:  # noqa: PLR2004
                raise ValueError(
                    "A portfolio needs the returns of at least two assets."
                )
        self._check_currencies(assets)
        # Historical data supplied to the Toolkit can reach beyond its date range.
        raw = self._historical_data[period]["Return"].loc[
            self._start_date : self._end_date, assets
        ]
        kept = raw.notna().all(axis=1)
        if kept.sum() < len(assets) + 1:
            shortest = raw.notna().sum().sort_values().head(3)
            raise ValueError(
                f"There are only {kept.sum()} periods in which every asset has a "
                "return; use a longer date range or a higher frequency, or leave out the "
                "assets with the fewest returns: "
                + ", ".join(f"{asset} ({count})" for asset, count in shortest.items())
                + "."
            )
        # The growth of each asset, flat on the periods without a return, so the change in it
        # between two kept periods is the compounded return of every period in between. A
        # kept period right after another keeps its own return, unchanged by the rounding of
        # the growth, as does the first, whose periods before lie outside the sample.
        growth = (1 + raw.fillna(0)).cumprod()
        returns = growth[kept].pct_change()
        follows_kept = kept.shift(1, fill_value=True)[kept]
        follows_kept.iloc[0] = True
        returns.loc[follows_kept] = raw[kept].loc[follows_kept]

        # Daily returns can start a few days apart when a market is closed on the first days.
        first_returns = raw.apply(
            lambda column: int(np.flatnonzero(column.notna().to_numpy())[0])
        )
        late = first_returns[
            first_returns
            > first_returns.min() + (LATE_LISTING_PERIODS if period == "daily" else 0)
        ]
        if not late.empty:
            logger.warning(
                "The sample starts on %s, the first period in which every asset has a return, "
                "and ends on %s (%d periods): %s had no return before it, which shortens the "
                "sample of the other assets.",
                returns.index[0],
                returns.index[-1],
                len(returns),
                ", ".join(late.index),
            )
        return returns

    def _get_held_weights(
        self,
        weights: dict[str, float] | pd.Series | None,
        period: str,
        include_benchmark: bool,
        cash: bool = True,
    ) -> pd.Series:
        """
        The weights of the loaded assets the portfolio holds (a weight other than zero), with
        the rest held as cash or, with cash=False, scaled to one (see _resolve_weights).
        """
        resolved = self._resolve_weights(
            weights, self._get_loaded_assets(period, include_benchmark), cash
        )
        return resolved[resolved != 0]

    def _get_weights_over_time(
        self,
        weights: dict[str, float] | pd.Series | None,
        period: str,
        assets: list[str],
        index: pd.Index,
    ) -> pd.DataFrame:
        """
        The weight of every asset at the start of each period: the weights as given,
        rebalanced to them every period, or, without weights, those of the Portfolio the
        Toolkit came from at the end of the period before (the weights held while the
        period's return was earned), and otherwise equal weights.
        """
        portfolio_weights = (self._portfolio_weights or {}).get(period)
        if (
            weights is None
            and portfolio_weights is not None
            and not portfolio_weights.empty
        ):
            held = (
                portfolio_weights.reindex(columns=assets)
                .shift(1)
                .reindex(index)
                .astype(float)
            )
            return held.fillna(0)
        resolved = self._resolve_weights(weights, assets)
        return pd.DataFrame(
            np.tile(resolved.to_numpy(), (len(index), 1)), index=index, columns=assets
        )

    @staticmethod
    def _get_periods_per_year(period: str, index: pd.Index) -> int:
        """
        The number of periods in a year that annualizes returns of the period: 365 for
        daily returns on calendar days, which have returns on Saturdays and Sundays (such
        as those of cryptocurrencies, see `trades_on_weekends`), and otherwise that of
        `PERIODS_PER_YEAR`, 252 trading days for daily returns, as the risk module counts.
        """
        if period == "daily" and trades_on_weekends(index):
            return 365
        return PERIODS_PER_YEAR[period]

    def _get_risk_free_rate(self, period: str, index: pd.Index) -> float:
        """The average annualized risk free rate over the periods, 0 when unknown."""
        risk_free = self._risk_free_rate_data.get(period)
        if risk_free is None or risk_free.empty:
            return 0.0
        risk_free_rate = risk_free.reindex(index).mean()
        return 0.0 if pd.isna(risk_free_rate) else float(risk_free_rate)

    def _get_benchmark_returns(
        self, period: str, index: pd.Index | None = None
    ) -> pd.Series | None:
        """
        The returns of the benchmark per period, None when there is no benchmark. With an
        index (the periods the assets' returns are kept on, see _get_returns), a return of
        the benchmark in a period that is not kept is carried into the next kept period,
        compounded, as the assets' returns are, so no return of the benchmark is lost:
        $$prod(1 + r_t) - 1$$ over the periods since the last one kept. The first kept period has
        its own return only, and a kept period without any benchmark return since the last
        one has none.
        """
        benchmark = self._historical_data[period]["Return"].get(BENCHMARK_TICKER)
        if benchmark is None or index is None or len(index) == 0:
            return benchmark
        benchmark = benchmark.loc[index[0] : index[-1]].dropna()
        # Each return goes to the first kept period on or after its own.
        into = index[index.searchsorted(benchmark.index)]
        grouped = benchmark.groupby(into)
        compounded = (1 + benchmark).groupby(into).prod().sub(1)
        # A period that carries nothing keeps its own return, unchanged by the compounding.
        compounded = compounded.where(grouped.count() > 1, grouped.first())
        return compounded.reindex(index)

    def _get_factor_returns(
        self,
        period: str,
        factors: pd.DataFrame | None = None,
        region: str = "United States",
    ) -> pd.DataFrame:
        """
        The factor returns per period: the given factors, or the Fama and French five
        factors of the region (Ken French's daily file without the risk free rate),
        compounded within each period, $$prod(1 + f_d) - 1$$, for the periods other than daily.
        Given factors keep the periods they share with the returns: their dates are read
        as the period they fall in.
        """
        check_period(period, PERIODS)
        index = self._historical_data[period]["Return"].index
        if factors is not None:
            table = pd.DataFrame(factors).astype(float)
            dates = (
                table.index
                if isinstance(table.index, pd.PeriodIndex)
                else pd.PeriodIndex(pd.to_datetime(table.index), freq=index.freq)
            )
            table.index = dates.asfreq(index.freq)
            return table[~table.index.duplicated(keep="last")].dropna(how="any")

        # Lazily imported: the factor files are the Performance module's data source.
        from financetoolkit.performance import performance_model  # noqa: PLC0415

        if region not in self._factor_datasets:
            self._factor_datasets[region] = (
                performance_model.obtain_fama_and_french_dataset(region=region)
            )
        daily = self._factor_datasets[region].drop(columns="RF", errors="ignore")
        if period == "daily":
            return daily.dropna(how="any")
        return (
            (1 + daily)
            .groupby(daily.index.asfreq(index.freq))
            .prod(min_count=1)
            .sub(1)
            .dropna(how="any")
        )

    def _align_factors(
        self, returns: pd.DataFrame, factors: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        The returns and the factor returns on the periods both have. Ken French publishes
        the factors about a month after the month ends, so the latest periods of the
        returns have no factors yet and are left out.
        """
        periods = returns.index.intersection(factors.index)
        if len(periods) <= factors.shape[1] + 2:  # noqa: PLR2004
            raise ValueError(
                f"The returns and the factors share only {len(periods)} periods, too few "
                f"to estimate a model on {factors.shape[1]} factors; use a longer date "
                "range or a higher frequency."
            )
        return returns.loc[periods], factors.loc[periods]

    def _get_inputs(
        self,
        period: str,
        include_benchmark: bool,
        covariance: str = "sample",
        covariance_span: int = 180,
        expected_returns: str = "mean",
        expected_returns_span: int = 180,
        assets: list[str] | None = None,
    ) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, float]:
        """
        The returns, annualized expected returns, covariance and risk free rate of the
        assets, by default all loaded assets (see _get_returns).
        """
        returns = self._get_returns(period, include_benchmark, assets)
        risk_free_rate = self._get_risk_free_rate(period, returns.index)
        expected, covariance_matrix = (
            optimization_model.get_expected_returns_and_covariance(
                returns,
                self._get_periods_per_year(period, returns.index),
                covariance,
                covariance_span,
                expected_returns,
                expected_returns_span,
                (
                    self._get_benchmark_returns(period, returns.index)
                    if expected_returns == "capm"
                    or covariance == "ledoit_wolf_single_factor"
                    else None
                ),
                risk_free_rate,
                self._get_factor_returns(period) if covariance == "factor" else None,
            )
        )
        return returns, expected, covariance_matrix, risk_free_rate

    def _resolve_weights(
        self,
        weights: dict[str, float] | pd.Series | None,
        assets: list[str],
        cash: bool = True,
    ) -> pd.Series:
        """
        The weights to examine: as given, otherwise the latest weights of the Portfolio the
        Toolkit came from, otherwise equal weights. Given weights that do not sum to one
        leave the rest, 1 - Σw, as cash at the risk free rate (borrowed at it when the
        weights sum to more than one), as the optimizers hold a net exposure below one;
        with cash=False, for a measure of the invested weights alone, they are scaled to
        sum to one. Either is logged as a warning.
        """
        if weights is not None:
            resolved = pd.Series(weights, dtype=float)
            check_weight_assets(resolved.index, assets, self._benchmark_name)
            resolved = resolved.reindex(assets).fillna(0)
        elif self._portfolio_weights:
            latest = self._portfolio_weights.get("daily", pd.DataFrame())
            latest = latest.iloc[-1] if not latest.empty else pd.Series(dtype=float)
            # A holding without a price leaves the value of the portfolio, and every weight, unknown.
            if not latest.empty and latest.isna().all():
                raise ValueError(
                    "The latest weights of the Portfolio are unknown because one of its holdings "
                    "has no price; pass the weights to use instead."
                )
            resolved = latest.reindex(assets).fillna(0).astype(float)
            # The Portfolio's weights describe it fully invested, whatever it holds besides.
            if resolved.sum() > 0:
                resolved = resolved / resolved.sum()
        else:
            # Equal weights that already sum to one, so they hold no cash.
            resolved = pd.Series(1 / max(len(assets), 1), index=assets)

        total = resolved.sum()
        if total == 0:
            raise InvalidArgumentError(
                "The weights sum to zero; pass weights that sum to a positive number."
            )
        # A negative net weight is a portfolio that is net short with more than its value in
        # cash, which the measures of a long portfolio do not describe.
        if total < 0:
            raise InvalidArgumentError(
                f"The weights sum to {total:.4f}; a portfolio needs a positive net weight."
            )
        if abs(total - 1) <= WEIGHT_SUM_TOLERANCE:
            return resolved
        if not cash:
            logger.warning(
                "The weights sum to %.4f and are scaled to one, as this measure describes the "
                "invested part of the portfolio.",
                total,
            )
            return resolved / total
        logger.warning(
            "The weights sum to %.4f: the rest, %.4f, is %s at the risk free rate.",
            total,
            abs(1 - total),
            "held as cash" if total < 1 else "borrowed",
        )
        return resolved

    def _round(self, table: pd.DataFrame, rounding: int | None) -> pd.DataFrame:
        """The table rounded to the given decimals, or to the Toolkit's rounding when None."""
        return apply_rounding(
            table, rounding if rounding is not None else self._rounding
        )

    def _get_profile(self, alternative: str = "") -> pd.DataFrame:
        """
        The company profiles, retrieved once. Without them a ValueError names what needs them and, as the alternative, the argument that
        supplies the same information; nothing is cached, so a later call tries again.
        """
        if self._profile is None:
            profile = (
                self._profile_function() if self._profile_function is not None else None
            )
            if profile is None or profile.empty:
                raise ValueError(
                    "Company profiles (market capitalizations, sectors and countries) are "
                    "not available: neither Financial Modeling Prep nor Yahoo Finance "
                    "gave them."
                    + (f" Alternatively, {alternative}." if alternative else "")
                )
            self._profile = profile
        return self._profile

    def _get_classification(
        self, assets: list[str], row: str, alternative: str = ""
    ) -> pd.Series:
        """
        The sector or country of each asset from the company profiles, with countries
        named in full ("United States" rather than "US"); empty for an asset without one.
        """
        profile = self._get_profile(alternative)
        values = (
            profile.loc[row].reindex(assets)
            if row in profile.index
            else pd.Series(index=assets, dtype=object)
        )
        values = values.where(
            values.map(lambda value: isinstance(value, str) and value != "")
        )
        if row == "Country":
            # Lazily imported: the country names live with the Economics data.
            from financetoolkit.economics.helpers import COUNTRY_CODES  # noqa: PLC0415

            values = values.map(lambda value: COUNTRY_CODES.get(value, value))
        return values

    def _get_known_funds(self, assets: list[str]) -> list[str]:
        """The assets the company profiles mark as an ETF or a fund, see `_get_known_stocks`."""
        profile = self._get_profile()
        return [
            asset
            for asset in assets
            if asset in profile.columns
            and any(
                mark in profile.index
                and str(profile.loc[mark, asset]).strip().lower()
                in ("true", "1", "1.0")
                for mark in ("isEtf", "isFund")
            )
        ]

    def _get_known_stocks(self, assets: list[str]) -> list[str]:
        """
        The assets the company profiles tell from a fund: those the provider marks as
        neither an ETF nor a fund (the `isEtf` and `isFund` rows of the profile). An asset
        without both marks, or profiles without those rows, cannot be told.
        """
        profile = self._get_profile()
        return [
            asset
            for asset in assets
            if asset in profile.columns
            and all(
                mark in profile.index
                # False as the provider gives it, or as a cache may hand it back.
                and str(profile.loc[mark, asset]).strip().lower()
                in ("false", "0", "0.0")
                for mark in ("isEtf", "isFund")
            )
        ]


# ruff: noqa: E501


@filter_shown_columns
@track_sources
class PortfolioConstruction(
    OptimizationConstruction,
    AnalysisConstruction,
    AttributionConstruction,
    PortfolioConstructionBase,
):
    """
    The Portfolio Construction module builds and examines portfolios from the assets of a
    Toolkit.

    Optimal weights (minimum variance, maximum Sharpe ratio, mean-variance, risk parity,
    Hierarchical Risk Parity, Hierarchical Equal Risk Contribution, Nested Clustered
    Optimization, Black-Litterman, minimum CVaR, minimum drawdown, maximum Omega ratio,
    maximum CVaR ratio, maximum diversification, minimum tracking error, growth optimal,
    resampled efficient), the efficient frontier, a walk-forward backtest of the optimizers
    against equal weights, risk contributions to volatility, expected shortfall,
    semideviation, mean absolute deviation, drawdowns and the other risk measures of the
    Risk module, per asset and per factor, the risk metrics of given weights, a whole-share
    allocation of the weights, diversification metrics, historical stress tests,
    look-through exposure, a Brinson-Fachler attribution against the benchmark, a factor
    attribution and the return contributions per period, and the estimates behind the
    weights: expected returns, covariance and codependence matrices, factor loadings, asset
    clusters, coskewness and cokurtosis, their bootstrapped uncertainty and Entropy Pooling
    of views. Black-Litterman takes views on assets and, augmented or Bayesian, on factors.
    The optimizers take weight bounds per asset, sector and country bounds from the company
    profiles, for long-short portfolios a net and gross exposure and, from current weights,
    a maximum turnover.

    Prices and returns are in each asset's own listing currency, not converted to one: a
    portfolio of assets in different currencies adds up returns in those currencies, which a
    logged warning names. A Toolkit with a currency (Toolkit(currency="EUR")) converts them
    to that currency first. Given weights that sum to less than one hold the rest as cash at
    the risk free rate, and weights above one borrow the difference at it.
    """
