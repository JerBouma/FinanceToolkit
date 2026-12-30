"""Portfolio Analysis Module"""

__docformat__ = "google"

import functools
from typing import Literal

import numpy as np
import pandas as pd

from financetoolkit.portfolio.construction.analysis import backtest_model
from financetoolkit.portfolio.construction.attribution import attribution_model
from financetoolkit.portfolio.construction.optimization import (
    estimation_model,
    optimization_model,
)
from financetoolkit.portfolio.helpers import (
    BENCHMARK_TICKER,
    PORTFOLIO_TICKER,
    WEIGHT_SUM_TOLERANCE,
)
from financetoolkit.risk.helpers import get_observations_per_year
from financetoolkit.utilities.dataframe_model import filter_shown_columns
from financetoolkit.utilities.error_model import (
    InvalidArgumentError,
    check_option,
    check_period,
    handle_errors,
    validate_alpha,
)
from financetoolkit.utilities.logger_model import get_logger
from financetoolkit.utilities.sources_model import track_sources
from financetoolkit.utilities.statistics_model import PERIODS_PER_YEAR
from financetoolkit.utilities.transform_model import transform_result

# ruff: noqa: E501

logger = get_logger()

# The optimizers a backtest can compare, with the names they are shown under.
BACKTEST_METHODS = {
    "minimum_variance": "Minimum Variance",
    "maximum_sharpe": "Maximum Sharpe",
    "mean_variance": "Mean Variance",
    "risk_parity": "Risk Parity",
    "hierarchical_risk_parity": "Hierarchical Risk Parity",
    "inverse_volatility": "Inverse Volatility",
    "maximum_diversification": "Maximum Diversification",
    "hierarchical_equal_risk_contribution": "Hierarchical Equal Risk Contribution",
    "nested_clustered_optimization": "Nested Clustered Optimization",
    "minimum_cvar": "Minimum CVaR",
    "minimum_drawdown": "Minimum Drawdown",
    "maximum_omega": "Maximum Omega",
    "maximum_cvar_ratio": "Maximum CVaR Ratio",
    "minimum_mad": "Minimum MAD",
    "minimum_semideviation": "Minimum Semideviation",
    "random": "Random",
    "equal_weight": "Equal Weight",
}

# The seed of the generator that draws the random portfolios, one per backtest, so the
# same backtest gives the same random portfolios.
RANDOM_BACKTEST_SEED = 0

# The expected return estimators, with the names they are shown under.
EXPECTED_RETURN_NAMES = {
    "mean": "Mean",
    "geometric": "Geometric",
    "exponential": "Exponential",
    "exponential_geometric": "Exponential Geometric",
    "capm": "CAPM",
    "bayes_stein": "Bayes-Stein",
    "james_stein": "James-Stein",
    "bodnar_okhrin_parolya": "Bodnar-Okhrin-Parolya",
    "centroid": "Centroid",
}

DEFAULT_BACKTEST_METHODS = (
    "minimum_variance",
    "maximum_sharpe",
    "risk_parity",
    "hierarchical_risk_parity",
    "maximum_diversification",
    "inverse_volatility",
)


@filter_shown_columns
@track_sources
class AnalysisConstruction:
    """
    Analysis of a set of weights and of the estimates behind them.

    Risk contributions, diversification and risk metrics, the discrete allocation, the
    walk-forward optimization backtest, the expected return, covariance and codependence
    estimates, asset clusters, the coskewness and cokurtosis matrices and the uncertainty of
    the estimates.
    """

    @handle_errors
    def get_risk_contributions(
        self,
        weights: dict[str, float] | None = None,
        risk_measure: str = "volatility",
        alpha: float = 0.05,
        period: str = "daily",
        covariance: str = "sample",
        covariance_span: int = 180,
        include_benchmark: bool = False,
        rolling: int | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate how much each asset contributes to the risk of a portfolio.

        The risk contribution of an asset is its weight times its marginal contribution, the change in the risk of the
        portfolio from a small increase in that weight. Litterman (1997) used this decomposition to find the hot spots
        of a portfolio, the positions that add most to its risk, and the hedges that reduce it. For a risk measure
        that doubles when every weight doubles, Euler's theorem makes the contributions add up to the risk of the
        portfolio (Tasche, 2000), so they split that risk among the assets: the Euler allocation. A large position in
        a calm asset can contribute less risk than a small one in a volatile asset, and an asset that tends to gain
        when the portfolio loses contributes a negative amount, as it hedges the rest. The percentage contribution,
        the risk contribution over the risk of the portfolio, compares directly with the weight: an asset whose share
        of the risk lies far above its share of the capital is a hot spot.

        The Volatility Contribution splits the volatility of the portfolio, the standard deviation of its returns from
        the covariance estimate, among the assets. Menchero and Davis (2011) showed that the marginal contribution
        equals the volatility of the asset times its correlation with the portfolio, so every contribution reads as
        exposure times volatility times correlation.

        The formula for the Volatility Contribution starts from the annualized volatility $$sigma_p$$ of the portfolio,
        with $$w_i$$ the weight of asset i of the N assets and $$Sigma$$ the annualized covariance matrix:

        - sigma_p = sqrt(sum(i=1..N, sum(j=1..N, w_i * w_j * Sigma_{i,j})))

        The marginal contribution $$MC_i$$ is the derivative of $$sigma_p$$ by the weight of asset i, which equals the
        volatility $$sigma_i$$ of the asset times its correlation $$rho_{i,p}$$ with the portfolio:

        - MC_i = sum(j=1..N, Sigma_{i,j} * w_j) / sigma_p
        - MC_i = sigma_i * rho_{i,p}

        The risk contribution $$RC_i$$ is the weight times the marginal contribution, and the contributions add up to
        $$sigma_p$$:

        - RC_i = w_i * MC_i

        A percentage contribution above the weight means the asset adds more than its size to the volatility, through
        its own volatility, its correlation with the rest or both, and a negative correlation with the portfolio gives
        a negative contribution. The covariance matrix describes co-movement on average, so these contributions say
        little about how the assets behave in a crash, which the tail and drawdown contributions address.

        The Conditional Value at Risk Contribution splits the expected shortfall (CVaR) of the portfolio, the average
        loss in its worst periods, among the assets. The expected shortfall doubles when the weights double, and its
        derivative by the weight of an asset is the average loss of that asset in the worst periods of the portfolio
        (Tasche, 2000; Scaillet, 2004), so the contributions show which assets lose when the portfolio does.

        The formula for the Conditional Value at Risk Contribution starts from the returns $$X_t$$ of the portfolio in
        each of the T periods, with $$w_i$$ the weight and $$r_{i,t}$$ the return of asset i of the N assets:

        - X_t = sum(i=1..N, w_i * r_{i,t})

        It weighs the periods by the tail probabilities $$p_t$$ of Rockafellar and Uryasev (2002): $$1 / (alpha * T)$$ for
        each of the $$floor(alpha * T)$$ lowest returns of the portfolio, what is left of a total of 1 for the next one
        and zero for the others, with $$alpha$$ the tail probability:

        - CVaR = -sum(t=1..T, p_t * X_t)

        The marginal contribution $$MC_i$$ is the same average of the returns of asset i, and the risk contribution
        $$RC_i$$ the weight times it:

        - MC_i = -sum(t=1..T, p_t * r_{i,t})
        - RC_i = w_i * MC_i

        The contributions add up to the expected shortfall per period (e.g. daily), not annualized. An asset can have
        a modest volatility contribution and a large one here when it falls together with the rest in the worst
        periods. Only the tail share of the periods enters, so the contributions move more from one sample to the next
        than those of the volatility.

        The Semideviation Contribution splits the downside deviation of the portfolio below a return of zero (Sortino
        and Price, 1994) among the assets. Only the periods in which the portfolio loses count, and an asset
        contributes by losing in those periods.

        The formula for the Semideviation Contribution starts from the returns $$X_t$$ of the portfolio in each of the T
        periods, with $$w_i$$ the weight and $$r_{i,t}$$ the return of asset i of the N assets, and their semideviation
        SD:

        - X_t = sum(i=1..N, w_i * r_{i,t})
        - SD = sqrt(sum(t=1..T, min(X_t, 0)^2) / T)

        The marginal contribution $$MC_i$$ is the derivative of SD by the weight of asset i, and the risk contribution
        $$RC_i$$ the weight times it:

        - MC_i = sum(t=1..T, min(X_t, 0) * r_{i,t}) / (T * SD)
        - RC_i = w_i * MC_i

        The contributions add up to the semideviation per period. Gains of the portfolio, however large, do not enter,
        so an asset that only adds upside swings contributes little.

        The Mean Absolute Deviation Contribution splits the mean absolute deviation of the portfolio returns from
        their average (Konno and Yamazaki, 1991) among the assets. An asset contributes by moving with the deviations
        of the portfolio from its mean.

        The formula for the Mean Absolute Deviation Contribution starts from the returns $$X_t$$ of the portfolio in each
        of the T periods, with $$w_i$$ the weight and $$r_{i,t}$$ the return of asset i of the N assets, and their mean
        absolute deviation MAD around their average $$mu_p$$:

        - X_t = sum(i=1..N, w_i * r_{i,t})
        - MAD = sum(t=1..T, abs(X_t - mu_p)) / T

        The marginal contribution $$MC_i$$ weighs the deviations of asset i from its average $$mu_i$$ by the sign of the
        deviation of the portfolio, and the risk contribution $$RC_i$$ is the weight times it:

        - MC_i = sum(t=1..T, sign(X_t - mu_p) * (r_{i,t} - mu_i)) / T
        - RC_i = w_i * MC_i

        The contributions add up to the mean absolute deviation per period. Each deviation counts in proportion to its
        size rather than its square, so a single extreme period weighs less than in the volatility contribution.

        The Conditional Drawdown at Risk Contribution splits the Conditional Drawdown at Risk (CDaR) of the portfolio,
        the average of its deepest drawdowns (Chekhlov, Uryasev and Zabarankin, 2005), among the assets. Every
        drawdown of the portfolio is the sum of the falls of the assets since the peak of the portfolio, so the
        marginal contribution of an asset is its average fall over the worst drawdown periods of the portfolio
        (Goldberg and Mahmoud, 2017).

        The formula for the Conditional Drawdown at Risk Contribution starts from the uncompounded cumulative returns
        $$C_{i,t}$$ of every asset and $$Y_t$$ of the portfolio, with $$w_i$$ the weight and $$r_{i,s}$$ the return of
        asset i of the N assets in period s, both zero before the first period:

        - C_{i,t} = sum(s=1..t, r_{i,s})
        - Y_t = sum(i=1..N, w_i * C_{i,t})

        The drawdown $$D_t$$ of the portfolio is its distance below its peak, with k the latest period up to t in which
        the portfolio stood at its highest, and $$d_{i,t}$$ is the part of asset i, its own fall since that peak:

        - D_t = Y_k - Y_t
        - d_{i,t} = C_{i,k} - C_{i,t}

        With the tail probabilities $$p_t$$ of Rockafellar and Uryasev (2002), $$1 / (alpha * T)$$ for each of the
        $$floor(alpha * T)$$ deepest of the T drawdowns, what is left of a total of 1 for the next one and zero for the
        others, with $$alpha$$ the tail probability, the CDaR, the marginal contribution $$MC_i$$ and the risk
        contribution $$RC_i$$ are:

        - CDaR = sum(t=1..T, p_t * D_t)
        - MC_i = sum(t=1..T, p_t * d_{i,t})
        - RC_i = w_i * MC_i

        The contributions add up to the CDaR of the uncompounded cumulative return, per period. They show which assets
        drove the deepest falls of the portfolio, which matters to an investor who judges a strategy by its drawdowns;
        the deepest drawdowns often belong to a single episode, so they rest on few independent observations.

        The Value at Risk Contribution splits the historical Value at Risk of the portfolio, the loss that only the
        worst $$alpha$$ share of the periods exceed, among the assets.

        The formula for the Value at Risk Contribution starts from the returns $$X_t$$ of the portfolio, with $$w_i$$ the
        weight and $$r_{i,t}$$ the return of asset i of the N assets, and their alpha quantile $$Q(X, alpha)$$ with the
        sign turned, with $$alpha$$ the tail probability:

        - X_t = sum(i=1..N, w_i * r_{i,t})
        - VaR = -Q(X, alpha)

        The marginal contribution $$MC_i$$ follows from central differences of $$VaR(w)$$ at the weights w, with $$e_i$$
        the vector with 1 for asset i and 0 elsewhere and h a small step, and the risk contribution $$RC_i$$ is the weight
        times it:

        - MC_i = (VaR(w + h * e_i) - VaR(w - h * e_i)) / (2 * h)
        - RC_i = w_i * MC_i

        The contributions add up to the Value at Risk per period. The quantile rests on the returns of the one or two
        periods at it, so the marginal contribution of an asset is close to its loss in those periods and jumps when
        another period takes their place.

        The Entropic Value at Risk Contribution splits the Entropic Value at Risk (EVaR) of the portfolio among the
        assets. Ahmadi-Javid (2012) defined the EVaR as the tightest upper bound on the Value at Risk that the
        Chernoff inequality gives from the moment generating function of the losses; it lies between the Conditional
        Value at Risk and the largest loss.

        The formula for the Entropic Value at Risk Contribution starts from the returns $$X_t$$ of the portfolio, with
        $$w_i$$ the weight and $$r_{i,t}$$ the return of asset i of the N assets, and their EVaR, with E the average over
        the periods, $$alpha$$ the tail probability and $$z_0$$ the value of $$z > 0$$ at which the bound is lowest:

        - X_t = sum(i=1..N, w_i * r_{i,t})
        - EVaR = z_0 * ln(E(exp(-X_t / z_0)) / alpha)

        The marginal contribution $$MC_i$$ follows from central differences of $$EVaR(w)$$ at the weights w, with $$e_i$$
        the vector with 1 for asset i and 0 elsewhere and h a small step, and the risk contribution $$RC_i$$ is the weight
        times it:

        - MC_i = (EVaR(w + h * e_i) - EVaR(w - h * e_i)) / (2 * h)
        - RC_i = w_i * MC_i

        The contributions add up to the EVaR per period. Every loss enters with an exponential weight, so the largest
        losses dominate and the contributions lean towards the assets that fell most in the worst periods.

        The Worst Realization Contribution splits the largest loss of the portfolio over the sample, its lowest return
        with the sign turned (Young, 1998), among the assets.

        The formula for the Worst Realization Contribution starts from the returns $$X_t$$ of the portfolio, with $$w_i$$
        the weight and $$r_{i,t}$$ the return of asset i of the N assets, and the lowest of them over the periods:

        - X_t = sum(i=1..N, w_i * r_{i,t})
        - WR = -min(X_t)

        The marginal contribution $$MC_i$$ follows from central differences of $$WR(w)$$ at the weights w, with $$e_i$$
        the vector with 1 for asset i and 0 elsewhere and h a small step, and the risk contribution $$RC_i$$ is the weight
        times it:

        - MC_i = (WR(w + h * e_i) - WR(w - h * e_i)) / (2 * h)
        - RC_i = w_i * MC_i

        The contributions add up to the worst realization, and as it is a single period, the marginal contribution of
        every asset is its loss in that period: the decomposition describes one day (or month) and changes completely
        when another period becomes the worst.

        The Gini Mean Difference Contribution splits the Gini mean difference of the portfolio, the average absolute
        difference between its returns in two periods (Yitzhaki, 1982), among the assets. It measures the dispersion
        of the returns like the volatility, with absolute rather than squared differences.

        The formula for the Gini Mean Difference Contribution starts from the returns $$X_t$$ of the portfolio in each of
        the T periods, with $$w_i$$ the weight and $$r_{i,t}$$ the return of asset i of the N assets, and their Gini mean
        difference GMD:

        - X_t = sum(i=1..N, w_i * r_{i,t})
        - GMD = sum(s=1..T, sum(t=1..T, abs(X_s - X_t))) / (T * (T - 1))

        The marginal contribution $$MC_i$$ follows from central differences of $$GMD(w)$$ at the weights w, with $$e_i$$
        the vector with 1 for asset i and 0 elsewhere and h a small step, and the risk contribution $$RC_i$$ is the weight
        times it:

        - MC_i = (GMD(w + h * e_i) - GMD(w - h * e_i)) / (2 * h)
        - RC_i = w_i * MC_i

        The contributions add up to the Gini mean difference per period. Gains and losses count alike, so it splits
        the dispersion of the portfolio rather than its losses.

        The Tail Gini Contribution splits the Tail Gini of the portfolio among the assets. The Tail Gini of Furman,
        Wang and Zitikis (2017) measures the losses in the worst $$alpha$$ share of the returns and, unlike the
        Conditional Value at Risk, also how far those losses spread out; it is a weighted sum of the Conditional Value
        at Risk at tail probabilities up to alpha (Cajas, 2021).

        The formula for the Tail Gini Contribution starts from the Conditional Value at Risk $$CVaR(alpha_j)$$ of the
        portfolio returns $$X_t$$, the sum of the weights $$w_i$$ times the returns $$r_{i,t}$$ of the N assets, at
        $$m = 100$$ tail probabilities $$alpha_1$$ to $$alpha_m = alpha$$ spaced evenly from 0.0001, weighed with the
        coefficients $$c_j$$, the middle one for every j from 2 to $$m - 1$$:

        - X_t = sum(i=1..N, w_i * r_{i,t})
        - TG = sum(j=1..m, c_j * CVaR(alpha_j))
        - c_1 = alpha_2 * alpha_1 / alpha^2
        - c_j = (alpha_{j+1} - alpha_{j-1}) * alpha_j / alpha^2
        - c_m = (alpha_m - alpha_{m-1}) / alpha

        The marginal contribution $$MC_i$$ follows from central differences of $$TG(w)$$ at the weights w, with $$e_i$$
        the vector with 1 for asset i and 0 elsewhere and h a small step, and the risk contribution $$RC_i$$ is the weight
        times it:

        - MC_i = (TG(w + h * e_i) - TG(w - h * e_i)) / (2 * h)
        - RC_i = w_i * MC_i

        The contributions add up to the Tail Gini per period. The worst returns within the tail weigh more than in the
        Conditional Value at Risk, so the assets that fell most in the very worst periods take a larger share.

        The Lower Partial Moment Contribution splits the first lower partial moment of the portfolio below a return of
        zero, the average shortfall below zero (Bawa, 1975), among the assets.

        The formula for the Lower Partial Moment Contribution starts from the returns $$X_t$$ of the portfolio in each of
        the T periods, with $$w_i$$ the weight and $$r_{i,t}$$ the return of asset i of the N assets, and their first
        lower partial moment LPM:

        - X_t = sum(i=1..N, w_i * r_{i,t})
        - LPM = sum(t=1..T, max(-X_t, 0)) / T

        The marginal contribution $$MC_i$$ follows from central differences of $$LPM(w)$$ at the weights w, with $$e_i$$
        the vector with 1 for asset i and 0 elsewhere and h a small step, and the risk contribution $$RC_i$$ is the weight
        times it:

        - MC_i = (LPM(w + h * e_i) - LPM(w - h * e_i)) / (2 * h)
        - RC_i = w_i * MC_i

        The contributions add up to the lower partial moment per period. Unlike in the semideviation, a shortfall
        counts in proportion to its size rather than its square.

        The Kurtosis Contribution splits the kurtosis measure of the portfolio, the square root of the fourth central
        moment of its returns, among the assets. The fourth power weighs the largest deviations from the mean far more
        than the variance does, so the measure reacts to fat tails.

        The formula for the Kurtosis Contribution starts from the returns $$X_t$$ of the portfolio in each of the T
        periods, with $$w_i$$ the weight and $$r_{i,t}$$ the return of asset i of the N assets, their average $$mu_p$$ and
        the kurtosis measure K:

        - X_t = sum(i=1..N, w_i * r_{i,t})
        - K = sqrt(sum(t=1..T, (X_t - mu_p)^4) / T)

        The marginal contribution $$MC_i$$ follows from central differences of $$K(w)$$ at the weights w, with $$e_i$$ the
        vector with 1 for asset i and 0 elsewhere and h a small step. Doubling every weight multiplies K by four, so half
        of the weight times the marginal contribution gives the risk contribution $$RC_i$$:

        - MC_i = (K(w + h * e_i) - K(w - h * e_i)) / (2 * h)
        - RC_i = w_i * MC_i / 2

        The contributions add up to the kurtosis measure per period. An asset with rare, large moves contributes more
        here than to the volatility.

        The Maximum Drawdown Contribution splits the maximum drawdown of the uncompounded cumulative return of the
        portfolio, its largest fall from a peak, among the assets.

        The formula for the Maximum Drawdown Contribution starts from the uncompounded cumulative return $$Y_t$$ of the
        portfolio, with $$w_i$$ the weight and $$r_{i,s}$$ the return of asset i of the N assets in period s, its
        drawdowns $$D_t$$ below the running peak $$P_t$$ (the highest Y up to t, and at least zero) and the largest of
        them:

        - Y_t = sum(s=1..t, sum(i=1..N, w_i * r_{i,s}))
        - D_t = P_t - Y_t
        - MDD = max(D_t)

        The marginal contribution $$MC_i$$ follows from central differences of $$MDD(w)$$ at the weights w, with $$e_i$$
        the vector with 1 for asset i and 0 elsewhere and h a small step, and the risk contribution $$RC_i$$ is the weight
        times it:

        - MC_i = (MDD(w + h * e_i) - MDD(w - h * e_i)) / (2 * h)
        - RC_i = w_i * MC_i

        The contributions add up to the maximum drawdown and describe a single episode: the assets that drove the
        worst fall of the sample.

        The Average Drawdown Contribution splits the average drawdown of the uncompounded cumulative return of the
        portfolio over all periods among the assets.

        The formula for the Average Drawdown Contribution starts from the uncompounded cumulative return $$Y_t$$ of the
        portfolio, with $$w_i$$ the weight and $$r_{i,s}$$ the return of asset i of the N assets in period s, its
        drawdowns $$D_t$$ below the running peak $$P_t$$ (the highest Y up to t, and at least zero) and their average over
        the T periods:

        - Y_t = sum(s=1..t, sum(i=1..N, w_i * r_{i,s}))
        - D_t = P_t - Y_t
        - ADD = sum(t=1..T, D_t) / T

        The marginal contribution $$MC_i$$ follows from central differences of $$ADD(w)$$ at the weights w, with $$e_i$$
        the vector with 1 for asset i and 0 elsewhere and h a small step, and the risk contribution $$RC_i$$ is the weight
        times it:

        - MC_i = (ADD(w + h * e_i) - ADD(w - h * e_i)) / (2 * h)
        - RC_i = w_i * MC_i

        The contributions add up to the average drawdown per period. Every drawdown period counts, so long and shallow
        drawdowns weigh as much as short and deep ones of the same area.

        The Drawdown at Risk Contribution splits the Drawdown at Risk (DaR) of the portfolio, the drawdown of the
        uncompounded cumulative return that only the deepest $$alpha$$ share of the drawdowns exceed (Chekhlov, Uryasev
        and Zabarankin, 2005), among the assets.

        The formula for the Drawdown at Risk Contribution starts from the uncompounded cumulative return $$Y_t$$ of the
        portfolio, with $$w_i$$ the weight and $$r_{i,s}$$ the return of asset i of the N assets in period s, its
        drawdowns $$D_t$$ below the running peak $$P_t$$ (the highest Y up to t, and at least zero) and their
        $$1 - alpha$$ quantile $$Q(D, 1 - alpha)$$, with $$alpha$$ the tail probability:

        - Y_t = sum(s=1..t, sum(i=1..N, w_i * r_{i,s}))
        - D_t = P_t - Y_t
        - DaR = Q(D, 1 - alpha)

        The marginal contribution $$MC_i$$ follows from central differences of $$DaR(w)$$ at the weights w, with $$e_i$$
        the vector with 1 for asset i and 0 elsewhere and h a small step, and the risk contribution $$RC_i$$ is the weight
        times it:

        - MC_i = (DaR(w + h * e_i) - DaR(w - h * e_i)) / (2 * h)
        - RC_i = w_i * MC_i

        The contributions add up to the Drawdown at Risk. Like the Value at Risk, it rests on the one or two periods
        at the quantile, so the contributions jump when another period takes their place.

        The Entropic Drawdown at Risk Contribution splits the Entropic Drawdown at Risk (EDaR) of the portfolio, the
        Entropic Value at Risk of Ahmadi-Javid (2012) applied to the drawdowns of the uncompounded cumulative return,
        among the assets. It lies between the Conditional Drawdown at Risk and the maximum drawdown.

        The formula for the Entropic Drawdown at Risk Contribution starts from the uncompounded cumulative return $$Y_t$$
        of the portfolio, with $$w_i$$ the weight and $$r_{i,s}$$ the return of asset i of the N assets in period s, its
        drawdowns $$D_t$$ below the running peak $$P_t$$ (the highest Y up to t, and at least zero) and their entropic
        bound, with E the average over the periods, $$alpha$$ the tail probability and $$z_0$$ the value of $$z > 0$$ at
        which the bound is lowest:

        - Y_t = sum(s=1..t, sum(i=1..N, w_i * r_{i,s}))
        - D_t = P_t - Y_t
        - EDaR = z_0 * ln(E(exp(D_t / z_0)) / alpha)

        The marginal contribution $$MC_i$$ follows from central differences of $$EDaR(w)$$ at the weights w, with $$e_i$$
        the vector with 1 for asset i and 0 elsewhere and h a small step, and the risk contribution $$RC_i$$ is the weight
        times it:

        - MC_i = (EDaR(w + h * e_i) - EDaR(w - h * e_i)) / (2 * h)
        - RC_i = w_i * MC_i

        The contributions add up to the EDaR. The deepest drawdowns weigh exponentially more than the others, so the
        assets behind the worst falls take most of it.

        The Ulcer Index Contribution splits the Ulcer Index of the portfolio, the root mean square of the drawdowns of
        its uncompounded cumulative return (Martin and McCann, 1989), among the assets. Squaring the drawdowns
        penalizes deep and long drawdowns most.

        The formula for the Ulcer Index Contribution starts from the uncompounded cumulative return $$Y_t$$ of the
        portfolio, with $$w_i$$ the weight and $$r_{i,s}$$ the return of asset i of the N assets in period s, its
        drawdowns $$D_t$$ below the running peak $$P_t$$ (the highest Y up to t, and at least zero) and their root mean
        square over the T periods:

        - Y_t = sum(s=1..t, sum(i=1..N, w_i * r_{i,s}))
        - D_t = P_t - Y_t
        - UI = sqrt(sum(t=1..T, D_t^2) / T)

        The marginal contribution $$MC_i$$ follows from central differences of $$UI(w)$$ at the weights w, with $$e_i$$
        the vector with 1 for asset i and 0 elsewhere and h a small step, and the risk contribution $$RC_i$$ is the weight
        times it:

        - MC_i = (UI(w + h * e_i) - UI(w - h * e_i)) / (2 * h)
        - RC_i = w_i * MC_i

        The contributions add up to the Ulcer Index per period, and the assets that fall when the portfolio stays
        under water longest contribute most.

        For more information, see the following papers:

        - Volatility Contribution: Litterman, R. (1997). "Hot Spots and Hedges." The Journal of Portfolio Management,
          23(5), 52-75.
        - Volatility Contribution: Menchero, J. and Davis, B. (2011). "Risk Contribution Is Exposure Times Volatility
          Times Correlation." The Journal of Portfolio Management, 37(2), 97-106.
        - Conditional Value at Risk Contribution: Tasche, D. (2000). "Conditional Expectations as Quantile
          Derivatives." Working paper, arXiv math/0104190.
        - Conditional Value at Risk Contribution: Scaillet, O. (2004). "Nonparametric Estimation and Sensitivity
          Analysis of Expected Shortfall." Mathematical Finance, 14(1), 115-129.
        - Conditional Value at Risk Contribution, Conditional Drawdown at Risk Contribution: Rockafellar, R. T. and
          Uryasev, S. (2002). "Conditional Value-at-Risk for General Loss Distributions." Journal of Banking &
          Finance, 26(7), 1443-1471.
        - Semideviation Contribution: Sortino, F. A. and Price, L. N. (1994). "Performance Measurement in a Downside
          Risk Framework." The Journal of Investing, 3(3), 59-64.
        - Mean Absolute Deviation Contribution: Konno, H. and Yamazaki, H. (1991). "Mean-Absolute Deviation Portfolio
          Optimization Model and Its Applications to Tokyo Stock Market." Management Science, 37(5), 519-531.
        - Conditional Drawdown at Risk Contribution, Drawdown at Risk Contribution, Maximum Drawdown Contribution,
          Average Drawdown Contribution: Chekhlov, A., Uryasev, S. and Zabarankin, M. (2005). "Drawdown Measure in
          Portfolio Optimization." International Journal of Theoretical and Applied Finance, 8(1), 13-58.
        - Conditional Drawdown at Risk Contribution: Goldberg, L. R. and Mahmoud, O. (2017). "Drawdown: From Practice
          to Theory and Back Again." Mathematics and Financial Economics, 11(3), 275-297.
        - Entropic Value at Risk Contribution, Entropic Drawdown at Risk Contribution: Ahmadi-Javid, A. (2012).
          "Entropic Value-at-Risk: A New Coherent Risk Measure." Journal of Optimization Theory and Applications,
          155(3), 1105-1123.
        - Worst Realization Contribution: Young, M. R. (1998). "A Minimax Portfolio Selection Rule with Linear
          Programming Solution." Management Science, 44(5), 673-683.
        - Gini Mean Difference Contribution: Yitzhaki, S. (1982). "Stochastic Dominance, Mean Variance, and Gini's
          Mean Difference." The American Economic Review, 72(1), 178-185.
        - Tail Gini Contribution: Furman, E., Wang, R. and Zitikis, R. (2017). "Gini-Type Measures of Risk and
          Variability: Gini Shortfall, Capital Allocations, and Heavy-Tailed Risks." Journal of Banking & Finance, 83,
          70-84.
        - Tail Gini Contribution: Cajas, D. (2021). "OWA Portfolio Optimization: A Disciplined Convex Programming
          Framework." SSRN Working Paper 3988927.
        - Lower Partial Moment Contribution: Bawa, V. S. (1975). "Optimal Rules for Ordering Uncertain Prospects."
          Journal of Financial Economics, 2(1), 95-121.
        - Ulcer Index Contribution: Martin, P. G. and McCann, B. B. (1989). "The Investor's Guide to Fidelity Funds."
          John Wiley & Sons, New York.

        Also known as:
        - Volatility Contribution: component risk, percentage contribution to risk
        - Conditional Value at Risk Contribution: component CVaR, component expected shortfall, CVaR contribution
        - Semideviation Contribution: downside risk contribution, downside deviation contribution
        - Mean Absolute Deviation Contribution: MAD contribution
        - Conditional Drawdown at Risk Contribution: CDaR contribution, drawdown contribution
        - Value at Risk Contribution: component VaR
        - Entropic Value at Risk Contribution: EVaR contribution
        - Worst Realization Contribution: worst loss contribution, minimax contribution
        - Gini Mean Difference Contribution: GMD contribution
        - Tail Gini Contribution: Gini shortfall contribution
        - Lower Partial Moment Contribution: LPM contribution, shortfall contribution
        - Kurtosis Contribution: fourth moment contribution
        - Maximum Drawdown Contribution: MDD contribution
        - Average Drawdown Contribution: ADD contribution
        - Drawdown at Risk Contribution: DaR contribution
        - Entropic Drawdown at Risk Contribution: EDaR contribution
        - Ulcer Index Contribution: UI contribution, ulcer contribution

        Referenced against:
        - Riskfolio-Lib, Risk_Contribution (Conditional Value at Risk Contribution): https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/risk.html#RiskFunctions.Risk_Contribution
        - Riskfolio-Lib, Risk_Contribution (other risk measures): https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/risk.html#RiskFunctions.Risk_Contribution

        Shares similar logic:
        - Riskfolio-Lib, Risk_Contribution (Volatility Contribution): https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/risk.html#RiskFunctions.Risk_Contribution

        Args:
            weights (dict[str, float] | None, optional): The weight per asset; weights that sum to less than one hold the rest, 1 - Σw, as cash at the risk
                free rate, and weights above one borrow the difference at it
                (cash has no risk and contributes nothing). Defaults to None, which uses the
                latest weights of the Portfolio the Toolkit came from, or equal weights.
            risk_measure (str, optional): The risk measure. Options are: "volatility" (Volatility Contribution, of
                the covariance estimate), "cvar" (Conditional Value at Risk Contribution, the expected shortfall),
                "semideviation" (Semideviation Contribution, below a return of zero), "mad" (Mean Absolute Deviation
                Contribution), "cdar" (Conditional Drawdown at Risk Contribution), "var" (Value at Risk Contribution,
                historical), "evar" (Entropic Value at Risk Contribution), "worst_realization" (Worst Realization
                Contribution, the largest loss), "gini_mean_difference" (Gini Mean Difference Contribution),
                "tail_gini" (Tail Gini Contribution), "lower_partial_moment" (Lower Partial Moment Contribution, first
                order below zero), "kurtosis" (Kurtosis Contribution, the square root of the fourth central moment),
                "maximum_drawdown" (Maximum Drawdown Contribution), "average_drawdown" (Average Drawdown
                Contribution), "drawdown_at_risk" (Drawdown at Risk Contribution), "entropic_drawdown_at_risk"
                (Entropic Drawdown at Risk Contribution), "ulcer_index" (Ulcer Index Contribution). Defaults to
                "volatility".
            alpha (float, optional): The tail probability of the tail measures (the
                expected shortfall, CDaR, VaR, EVaR, Tail Gini, Drawdown at Risk and EDaR),
                e.g. 0.05 for the worst 5% of periods or drawdowns. Defaults to 0.05.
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
            rolling (int | None, optional): The number of periods in a trailing window that moves
                through time, e.g. 252 for a year of daily returns: the volatility contributions
                on the sample covariance of each window, one row per period, with the weights held
                fixed. Only for the volatility with the sample covariance. Defaults to None, which
                uses every period at once.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: With rolling, per date the Volatility, Correlation with Portfolio,
            Marginal Contribution, Risk Contribution and Percentage Contribution of each asset
            and the Total, the fields as the first column level. Otherwise per asset and in
            total, the Weight, Marginal Contribution, Risk
            Contribution and Percentage Contribution: annualized volatility terms, or per period
            terms of the other measures, with losses and drawdowns positive. The volatility also
            has the Volatility of each asset and its Correlation with Portfolio (the portfolio's
            volatility and 1 in the total). For the kurtosis
            measure the marginal contribution is the derivative of the measure and the risk
            contribution half the weight times it. The assets held (a weight other than zero)
            are listed, over the periods in which each of them has a return; a loaded asset
            without weight does not shorten the sample.

        Notes:
        - The volatility contributions are annualized; the other measures are per period of the chosen frequency
          (e.g. daily), taken of the historical returns, with losses and drawdowns positive.
        - The contributions of the Value at Risk, Entropic Value at Risk, worst realization, Gini mean difference,
          Tail Gini, lower partial moment, kurtosis, maximum and average drawdown, Drawdown at Risk, Entropic
          Drawdown at Risk and Ulcer Index come from central finite differences with a step of 1e-7 (1e-4 for the
          entropic measures, which are found by a numerical minimization of their own). The drawdown measures are
          those of the uncompounded cumulative return (the absolute drawdowns of Riskfolio-Lib), which scale with
          the weights.
        - The semideviation and the lower partial moment stay below a return of zero: another threshold would not
          scale with the weights, and the contributions would not add up.
        - The Value at Risk and Drawdown at Risk are the Risk module's quantiles, interpolated
          between two periods, where Riskfolio-Lib takes a single period (the ⌈αT⌉-th worst), so
          their contributions mix two periods and differ from Riskfolio-Lib's; the other
          measures match Riskfolio-Lib's to 1e-8.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "JNJ", "XOM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.portfolio.get_risk_contributions(
            weights={"AAPL": 0.4, "MSFT": 0.3, "JNJ": 0.2, "XOM": 0.1},
            risk_measure="cvar",
        )
        ```

        Which returns:

        | Asset   |   Weight |   Marginal Contribution |   Risk Contribution |   Percentage Contribution |
        |:--------|---------:|------------------------:|--------------------:|--------------------------:|
        | AAPL    |      0.4 |                  0.0352 |              0.0141 |                    0.5365 |
        | MSFT    |      0.3 |                  0.0306 |              0.0092 |                    0.3492 |
        | JNJ     |      0.2 |                  0.0082 |              0.0016 |                    0.0625 |
        | XOM     |      0.1 |                  0.0136 |              0.0014 |                    0.0518 |
        | Total   |      1   |                         |              0.0263 |                    1      |
        """
        validate_alpha(alpha)
        measures = (
            "volatility",
            "cvar",
            *optimization_model.HISTORICAL_RISK_MEASURES,
            *optimization_model.FINITE_DIFFERENCE_RISK_MEASURES,
        )
        check_option("risk_measure", risk_measure, measures)
        if rolling is not None and (risk_measure, covariance) != (
            "volatility",
            "sample",
        ):
            raise InvalidArgumentError(
                "rolling is available for risk_measure='volatility' with covariance='sample', "
                f"not risk_measure={risk_measure!r} with covariance={covariance!r}; leave rolling "
                "out for the other measures and estimators."
            )
        # Only the assets held decide the periods, so an asset left out of the weights with
        # a shorter history does not shorten the sample.
        resolved = self._get_held_weights(weights, period, include_benchmark)
        if rolling is not None:
            returns = self._get_returns(
                period, include_benchmark, resolved.index.tolist()
            )
            if not optimization_model.MINIMUM_WINDOW <= rolling <= len(returns):
                raise InvalidArgumentError(
                    f"rolling must be between {optimization_model.MINIMUM_WINDOW} and the {len(returns)} {period} returns, not "
                    f"{rolling}."
                )
            table = optimization_model.get_rolling_risk_contributions(
                resolved,
                returns,
                rolling,
                self._get_periods_per_year(period, returns.index),
            )
            table.index.name = "Date"
            table.columns.names = [None, "Asset"]
            return self._round(table, rounding)
        returns, _, covariance_matrix, _ = self._get_inputs(
            period,
            include_benchmark,
            covariance,
            covariance_span,
            assets=resolved.index.tolist(),
        )
        if risk_measure == "volatility":
            table = optimization_model.get_risk_contributions(
                resolved, covariance_matrix
            )
        elif risk_measure == "cvar":
            table = optimization_model.get_expected_shortfall_contributions(
                resolved, returns, alpha
            )
        elif risk_measure in optimization_model.FINITE_DIFFERENCE_RISK_MEASURES:
            table = optimization_model.get_finite_difference_risk_contributions(
                resolved, returns, risk_measure, alpha
            )
        else:
            table = optimization_model.get_historical_risk_contributions(
                resolved, returns, risk_measure, alpha
            )
        table.index.name = "Asset"
        total = pd.Series(np.nan, index=table.columns)
        for column in ("Weight", "Risk Contribution", "Percentage Contribution"):
            total[column] = table[column].sum()
        if "Volatility" in table.columns:
            # The portfolio's own volatility, which is perfectly correlated with itself.
            total["Volatility"] = total["Risk Contribution"]
            total["Correlation with Portfolio"] = 1.0
        table.loc["Total"] = total
        return self._round(table, rounding)

    @handle_errors
    def get_diversification_metrics(
        self,
        weights: dict[str, float] | None = None,
        period: str = "daily",
        covariance: str = "sample",
        covariance_span: int = 180,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series:
        """
        Calculate how diversified a portfolio is, by the concentration of its weights and
        by how its risk spreads over independent sources.

        Diversification spreads a portfolio over holdings that do not all fall at the same time. It can be measured in
        two ways: by how concentrated the weights are, which counts the holdings, and by how the risk spreads over
        independent sources, which also counts how much the holdings move together. A portfolio of many stocks that
        all follow the market is spread by the first measure and concentrated by the second.

        The four measures are the following:

        - Herfindahl-Hirschman Index: $$sum(i=1..N, w_i^2)$$, from $$1 / N$$ for equal weights to 1 for a single
          asset.
        - Effective Number of Assets: $$1 / sum(i=1..N, w_i^2)$$, the number of equally weighted assets
          that would be as concentrated.
        - Diversification Ratio: the weighted average volatility of the assets over the
          portfolio's volatility, $$w' * sigma / sqrt(w' * Sigma * w)$$; one for a single asset, higher as the
          assets move less together (Choueifaty and Coignard, 2008).
        - Effective Number of Bets: the covariance matrix is split into uncorrelated
          principal components, $$p_k$$ is the share of the portfolio's variance from
          component k, and the number of bets is $$exp(-sum(k=1..N, p_k * ln(p_k)))$$: 1 when all risk comes
          from one source and N when it spreads evenly over all of them (Meucci, 2009).
          Equal weights in assets that all follow the market are many assets but close
          to one bet.

        The Herfindahl-Hirschman Index and the Effective Number of Assets carry the same information inverted, so the
        two should never disagree, and the Diversification Ratio and the Effective Number of Bets are the measures to
        read beside them. A Diversification Ratio near one means the portfolio's risk is almost the weighted average of
        its assets' volatilities, so holding them together gained little, whatever the number of holdings.

        For more information, see the following papers:

        - Choueifaty, Y. and Coignard, Y. (2008). "Toward Maximum Diversification." The
          Journal of Portfolio Management, 35(1), 40-51.
        - Meucci, A. (2009). "Managing Diversification." Risk, 22(5), 74-79.

        Also known as: concentration, HHI, effective N, ENB, diversification ratio.

        Referenced against:
        - skfolio, Portfolio (diversification and effective_number_assets): https://skfolio.org/generated/skfolio.portfolio.Portfolio.html

        Args:
            weights (dict[str, float] | None, optional): The weight per asset, scaled to sum
                to one, as the concentration describes the invested part of the portfolio.
                Defaults to None, which uses the latest weights of the Portfolio the Toolkit
                came from, or equal weights.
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
            pd.Series: The Herfindahl-Hirschman Index, Effective Number of Assets,
            Diversification Ratio and Effective Number of Bets of the portfolio, from
            the covariance of the assets held (a weight other than zero) over the periods
            in which each of them has a return.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "JNJ", "XOM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.portfolio.get_diversification_metrics(
            weights={"AAPL": 0.4, "MSFT": 0.3, "JNJ": 0.2, "XOM": 0.1}
        )
        ```

        Which returns:

        |                            |   Portfolio |
        |:---------------------------|------------:|
        | Herfindahl-Hirschman Index |      0.3    |
        | Effective Number of Assets |      3.3333 |
        | Diversification Ratio      |      1.343  |
        | Effective Number of Bets   |      1.1298 |
        """
        resolved = self._get_held_weights(
            weights, period, include_benchmark, cash=False
        )
        _, _, covariance_matrix, _ = self._get_inputs(
            period,
            include_benchmark,
            covariance,
            covariance_span,
            assets=resolved.index.tolist(),
        )
        metrics = optimization_model.get_diversification_metrics(
            resolved, covariance_matrix
        )
        metrics.name = PORTFOLIO_TICKER
        return self._round(metrics.to_frame(), rounding)[PORTFOLIO_TICKER]

    @handle_errors
    def get_portfolio_risk_metrics(
        self,
        weights: dict[str, float] | None = None,
        alpha: float = 0.05,
        period: str = "daily",
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the return and risk of a portfolio with given weights over the Toolkit's date
        range, next to the benchmark.

        The portfolio risk metrics are the annualized return, the volatility, the risk-adjusted Sharpe and Sortino
        ratios, the deepest fall and the losses in the worst periods of a set of weights, next to the benchmark: they
        summarise what holding those weights would have meant over the date range. They are the quick check of a
        portfolio from an optimizer or of a set of weights chosen by hand. The portfolio's return in each period is the
        weighted return of its assets, $$r_{p,t} = sum(i=1..N, w_i * r_{i,t})$$, which holds the weights constant by
        rebalancing to them
        every period, and the measures use the formulas of the Performance and Risk modules.

        The formula for the return and risk metrics is as follows:

        - Annualized Return = prod(t=1..T, 1 + r_t)^(P / T) - 1
        - Annualized Volatility = std(r_t) * sqrt(P)
        - Sharpe Ratio = mean(Excess_t) / std(Excess_t) * sqrt(P)
        - Sortino Ratio = mean(Excess_t) / sqrt(sum(t=1..T, min(Excess_t, 0)^2) / T) * sqrt(P)
        - Maximum Drawdown = min(Wealth_t / Peak_t - 1)
        - Conditional Value at Risk = sum(t=1..T, I_t * r_t) / sum(t=1..T, I_t)

        Where $$r_t$$ is the portfolio return of each of the T periods, P the periods per year,
        $$Excess_t = r_t - Risk Free Rate / P$$, $$Wealth_t$$ the compounded value of 1 invested at the start and
        $$Peak_t$$ its running high, from $$Peak_0 = 1$$. The Maximum Drawdown is the largest fall of the compounded value
        from its peak, the minimum over every period. The Value at Risk is the historical $$alpha$$ quantile of the
        returns per period and $$I_t$$ is 1 when $$r_t <= Value at Risk$$ and 0 otherwise.

        Losses, drawdowns, the Value at Risk and the Conditional Value at Risk are
        negative returns, as in the Risk module.

        Read the annualized return and volatility together, since a higher return bought with a higher volatility is not
        better on its own; the Sharpe and Sortino ratios combine the two against the risk free rate, and the benchmark
        column shows what the same date range would have given without the weights. The Sortino ratio counts only the
        shortfalls below the risk free rate, so it does not penalize large gains the way the Sharpe ratio does, and the
        drawdown and the tail loss come from the periods in this date range, so a range without a crash shows little of
        the worst case.

        For more information, see the following papers:

        - Sharpe, W. F. (1966). "Mutual Fund Performance." The Journal of Business, 39(1),
          119-138.
        - Sortino, F. A. and Price, L. N. (1994). "Performance Measurement in a Downside
          Risk Framework." The Journal of Investing, 3(3), 59-64.
        - Rockafellar, R. T. and Uryasev, S. (2002). "Conditional Value-at-Risk for General
          Loss Distributions." Journal of Banking & Finance, 26(7), 1443-1471.

        Also known as: portfolio risk report, portfolio VaR.

        Args:
            weights (dict[str, float] | None, optional): The weight per asset; weights that sum to less than one hold the rest, 1 - Σw, as cash at the risk
                free rate, and weights above one borrow the difference at it.
                Defaults to None, which uses the latest weights of the Portfolio the Toolkit
                came from, or equal weights.
            alpha (float, optional): The tail probability of the Value at Risk and the
                Conditional Value at Risk, e.g. 0.05 for the worst 5% of periods.
                Defaults to 0.05.
            period (str, optional): The frequency of the returns. Options are: "daily" (daily returns), "weekly"
                (weekly returns), "monthly" (monthly returns), "quarterly" (quarterly returns), "yearly" (yearly
                returns). Defaults to "daily".
            include_benchmark (bool, optional): Whether to include the benchmark as an
                asset. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The Annualized Return, Annualized Volatility, Sharpe Ratio,
            Sortino Ratio, Maximum Drawdown, Value at Risk and Conditional Value at Risk of
            the Portfolio and, when there is one, the Benchmark over the same periods:
            those in which every asset held (a weight other than zero) has a return, so a
            loaded asset without weight does not shorten the sample. A return of an asset or
            of the benchmark in a period that is left out is carried into the next period
            that is kept, compounded, so no return is lost.

        Notes:
        - The standard deviations divide by $$n - 1$$ (Sharpe, 1966; Sortino and Price, 1994) and the Sortino ratio's
          downside deviation is that below zero. $$Q_alpha$$ uses linear interpolation.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "JNJ", "XOM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.portfolio.get_portfolio_risk_metrics(
            weights={"AAPL": 0.4, "MSFT": 0.3, "JNJ": 0.2, "XOM": 0.1}
        )
        ```

        Which returns:

        |                           |   Portfolio |   Benchmark |
        |:--------------------------|------------:|------------:|
        | Annualized Return         |      0.1847 |      0.1472 |
        | Annualized Volatility     |      0.1855 |      0.1711 |
        | Sharpe Ratio              |      0.8247 |      0.6912 |
        | Sortino Ratio             |      1.211  |      0.996  |
        | Maximum Drawdown          |     -0.1977 |     -0.245  |
        | Value at Risk             |     -0.0185 |     -0.0166 |
        | Conditional Value at Risk |     -0.0263 |     -0.0248 |
        """
        # Only the assets held decide the periods, so an asset left out of the weights with
        # a shorter history does not shorten the sample.
        validate_alpha(alpha)
        resolved = self._get_held_weights(weights, period, include_benchmark)
        returns = self._get_returns(period, include_benchmark, resolved.index.tolist())
        periods_per_year = self._get_periods_per_year(period, returns.index)
        risk_free_rate = self._get_risk_free_rate(period, returns.index)
        # The rest of the weights, 1 - Σw, earns the risk free rate spread evenly over the
        # periods, as the Sharpe ratio counts it, or costs it when borrowed.
        series = {
            PORTFOLIO_TICKER: returns @ resolved
            + (1 - resolved.sum()) * risk_free_rate / periods_per_year
        }
        benchmark = self._get_benchmark_returns(period, returns.index)
        if benchmark is not None:
            series[BENCHMARK_TICKER] = benchmark
        paths = pd.DataFrame(series)
        # The benchmark can start later or trade on fewer days than the assets, so each is
        # measured with the risk free rate and the periods per year of its own dates.
        dates = {name: path.dropna().index for name, path in paths.items()}
        metrics = optimization_model.get_portfolio_risk_metrics(
            paths,
            pd.Series(
                {
                    name: self._get_periods_per_year(period, index)
                    for name, index in dates.items()
                }
            ),
            pd.Series(
                {
                    name: self._get_risk_free_rate(period, index)
                    for name, index in dates.items()
                }
            ),
            alpha,
        )
        return self._round(metrics, rounding)

    @handle_errors
    def get_discrete_allocation(
        self,
        weights: dict[str, float] | None = None,
        portfolio_value: float = 10000,
        method: str = "integer",
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate how many whole shares to buy of each asset to hold weights with a portfolio
        value, at the latest traded (split-adjusted) closing price.

        Discrete allocation turns target weights into the number of whole shares to buy. Weights rarely come out in
        whole shares, so some cash is left over and the weights held differ a little from the targets; the smaller the
        portfolio value compared to the share prices, the larger the difference. With $$t_i = w_i * V$$ the target
        amount of
        asset i and $$p_i$$ its price, there are two ways to choose the shares:

        - The integer programme: the number of shares $$n_i$$ that minimizes the absolute
          deviation from the target amounts with the leftover cash c counted as a
          holding with a target of zero, which minimizes $$sum(i=1..N, abs(t_i - n_i * p_i)) + c$$
          subject to $$sum(i=1..N, n_i * p_i) + c = V$$ and $$c >= 0$$, solved as an integer programme (Cornuejols, Peña
          and Tütüncü, 2018).
        - The greedy allocation: every position is first rounded down to whole shares and the
          leftover cash then buys one more share at a time of the asset furthest below
          its target amount, while its price fits the cash. It is quick and its result is
          close to that of the integer programme, which can do better by leaving out a
          share of one asset to buy more of another.

        A short weight becomes a negative number of shares, with the proceeds funding
        the long positions: weights that sum to one keep a net investment of the
        portfolio value. Short positions are rounded to a larger short, so the leftover
        cash is never negative. The integer programme holds a long position at no more
        than the whole shares that reach its target, but leaves the size of a short
        position open: one more share short raises the cash for a long share that is
        further below its own target, which can lower the total deviation.

        For more information, see the following book:

        - Cornuejols, G., Peña, J. and Tütüncü, R. (2018). "Optimization Methods in
          Finance." 2nd edition, Cambridge University Press.

        Also known as: share allocation, lot sizing.

        Shares similar logic:
        - PyPortfolioOpt, DiscreteAllocation.lp_portfolio (integer programme): https://pyportfolioopt.readthedocs.io/en/latest/Postprocessing.html#pypfopt.discrete_allocation.DiscreteAllocation.lp_portfolio
        - PyPortfolioOpt, DiscreteAllocation.greedy_portfolio (greedy allocation): https://pyportfolioopt.readthedocs.io/en/latest/Postprocessing.html#pypfopt.discrete_allocation.DiscreteAllocation.greedy_portfolio

        Args:
            weights (dict[str, float] | None, optional): The weight per asset, e.g. those
                of one of the optimizers; weights that sum to less than one hold the rest, 1 - Σw, as cash at the risk
                free rate, and weights above one borrow the difference at it
                (a negative Leftover Cash). Defaults to None, which uses the latest weights
                of the Portfolio the Toolkit came from, or equal weights.
            portfolio_value (float, optional): The amount to invest, in the currency of
                the prices, which all assets must share. Defaults to 10000.
            method (str, optional): Options are: "integer" (the integer programme), "greedy" (the greedy
                allocation). Defaults to "integer".
            include_benchmark (bool, optional): Whether to include the benchmark as an
                asset. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per asset the Price, Shares, Amount (shares times price),
            Target Weight and Weight held (the amount over the portfolio value), a
            Leftover Cash row (with the cash the weights leave, negative when they borrow)
            and a Total row that sums to the portfolio value.

        Raises:
            InvalidArgumentError: When the assets are listed in different currencies
                (pence and pounds count as different ones), as their amounts cannot be added
                up to one portfolio value. A Toolkit with a currency has all prices in it.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "JNJ", "XOM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        weights = toolkit.portfolio.get_maximum_sharpe_weights()["Weight"]

        toolkit.portfolio.get_discrete_allocation(
            weights=weights.drop("Portfolio").to_dict(), portfolio_value=25000
        )
        ```

        Which returns:

        | Asset         |   Price |   Shares |   Amount |   Target Weight |   Weight |
        |:--------------|--------:|---------:|---------:|----------------:|---------:|
        | AAPL          |  271.86 |        1 |   271.86 |          0.014  |   0.0109 |
        | MSFT          |  483.62 |       16 |  7737.92 |          0.3121 |   0.3095 |
        | JNJ           |  206.95 |       24 |  4966.8  |          0.1998 |   0.1987 |
        | XOM           |  120.34 |       99 | 11913.7  |          0.4741 |   0.4765 |
        | Leftover Cash |         |          |   109.76 |          0      |   0.0044 |
        | Total         |         |          | 25000    |          1      |   1      |
        """
        closes = self._historical_data["daily"]["Close"].loc[: self._end_date]
        assets = [
            asset
            for asset in self._get_assets(include_benchmark)
            if asset in closes.columns
        ]
        currencies = self._get_currencies(assets)
        if len(set(currencies)) > 1:
            raise InvalidArgumentError(
                "The prices are in different currencies ("
                + ", ".join(
                    f"{asset}: {currency}" for asset, currency in currencies.items()
                )
                + "; pence and pounds count as different currencies), so their amounts cannot "
                "be added up to one portfolio value. Please allocate the assets of each currency "
                "separately, with the weights and the portfolio value in that currency."
            )
        resolved = self._resolve_weights(weights, assets)
        # The latest traded price of each asset, which can be of an earlier day for an
        # asset that did not trade on the last day.
        prices = closes[assets].ffill().iloc[-1]
        table = optimization_model.get_discrete_allocation(
            resolved, prices, portfolio_value, method
        )
        table.index.name = "Asset"
        table.loc["Total"] = [
            np.nan,
            np.nan,
            table["Amount"].sum(),
            table["Target Weight"].sum(),
            table["Weight"].sum(),
        ]
        return self._round(table, rounding)

    @handle_errors
    def get_optimization_backtest(
        self,
        methods: list[str] | str | None = None,
        rebalancing: str = "monthly",
        lookback: int = 252,
        transaction_cost: float = 0.0,
        maximum_turnover: float | None = None,
        covariance: str = "sample",
        covariance_span: int = 180,
        expected_returns: str = "mean",
        expected_returns_span: int = 180,
        minimum_weight: float | dict[str, float] = 0.0,
        maximum_weight: float | dict[str, float] = 1.0,
        output: str = "summary",
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Backtest the portfolio optimizers out of sample against equal weights (1/N) and the
        benchmark.

        An out-of-sample backtest shows how the weights of a portfolio optimizer would have done when they were set
        with only the data known at the time. On every rebalancing date (the last trading day of each month, quarter
        or year) each optimizer sets its weights from the daily returns of a lookback window up to and including that
        date, and the portfolio holds them from the next day on, so no weight is estimated with a return it is then
        measured on (walk-forward). Between rebalancing dates the weights drift with the prices, as those of a
        portfolio that does not trade. The 1/N portfolio is rebalanced to equal weights on the same dates and the
        benchmark is bought and held.

        Each rebalancing trades from the drifted weights to the new ones. Its turnover is
        $$sum(i=1..N, abs(w_{i,new} - w_{i,drifted}))$$ and its cost the transaction cost times the turnover,
        taken from the portfolio's value, so the returns shown are after costs
        (DeMiguel, Garlappi and Uppal, 2009). With a maximum turnover, a portfolio trades
        towards its new weights only as far as the limit allows. DeMiguel et al. found
        that none of fourteen optimizers consistently beat 1/N out of sample, because the
        estimation error in the expected returns outweighs the gain from optimizing; a
        backtest shows whether that holds for these assets.

        Compare the optimizer's line with the equal-weight and benchmark lines after costs: a gap over these dates says
        the optimizer did better here, but one history cannot separate skill from luck, so a small gap is not evidence
        in either direction. Set the turnover beside the costs it generated, since a strategy whose gross gain is
        consumed by trading costs does not beat the 1/N portfolio in practice, whatever its gross line shows.

        For more information, see the following papers:

        - DeMiguel, V., Garlappi, L. and Uppal, R. (2009). "Optimal Versus Naive
          Diversification: How Inefficient Is the 1/N Portfolio Strategy?" The Review of
          Financial Studies, 22(5), 1915-1953.
        - Konno, H. and Yamazaki, H. (1991). "Mean-Absolute Deviation Portfolio
          Optimization Model and Its Applications to Tokyo Stock Market." Management
          Science, 37(5), 519-531.
        - Estrada, J. (2008). "Mean-Semivariance Optimization: A Heuristic Approach."
          Journal of Applied Finance, 18(1), 57-72.
        - Rubin, D. B. (1981). "The Bayesian Bootstrap." The Annals of Statistics, 9(1),
          130-134.

        Also known as: walk-forward backtest, rolling optimization backtest.

        Args:
            methods (list[str] | str | None, optional): The optimizers to backtest, as a list or comma separated.
                Options are: "minimum_variance" (Minimum Variance), "maximum_sharpe" (Maximum Sharpe),
                "mean_variance" (a risk aversion of 2.5), "risk_parity" (Risk Parity), "hierarchical_risk_parity"
                (Hierarchical Risk Parity), "inverse_volatility" (Inverse Volatility), "maximum_diversification"
                (Maximum Diversification), "hierarchical_equal_risk_contribution" (Hierarchical Equal Risk
                Contribution), "nested_clustered_optimization" (minimum variance within and across the clusters),
                "minimum_cvar" (95%), "minimum_drawdown" (the 95% CDaR), "maximum_omega" (a minimum acceptable
                return of 0), "maximum_cvar_ratio" (95%), "minimum_mad" (the lowest mean absolute deviation, Konno
                and Yamazaki, 1991), "minimum_semideviation" (the lowest semideviation below a return of 0, Estrada,
                2008), "random" (weights drawn uniformly from all long-only portfolios, a flat Dirichlet, with a
                generator seeded at 0 so the backtest is reproducible), "equal_weight" (Equal Weight). Equal weights
                and the benchmark are always included. Defaults to None, which backtests minimum variance, maximum
                Sharpe, risk parity, Hierarchical Risk Parity, maximum diversification and inverse volatility.
            rebalancing (str, optional): How often the weights are set anew. Options are: "monthly" (every month),
                "quarterly" (every quarter), "yearly" (every year). Defaults to "monthly".
            lookback (int, optional): The number of daily returns each estimation uses.
                The backtest starts on the first rebalancing date with that many returns
                up to and including it. Defaults to 252, a year of trading days.
            transaction_cost (float, optional): The cost per unit of weight traded, e.g.
                0.001 for 10 basis points. The first investment is free, so every
                portfolio starts from the same value. Defaults to 0.
            maximum_turnover (float | None, optional): The highest turnover of a
                rebalancing, e.g. 0.2. Defaults to None, no limit.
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
                every asset, or per asset, for the optimizers that take weight bounds (all
                but inverse volatility, nested clustered optimization and random).
                Defaults to 0.
            maximum_weight (float | dict[str, float], optional): The highest weight of
                every asset, or per asset, for the optimizers that take weight bounds.
                Defaults to 1.
            output (str, optional): Options are: "summary" (the performance of each portfolio), "returns" (the daily
                returns after costs), "weights" (the weights set on each rebalancing date). Defaults to "summary".
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: For the summary, per portfolio the Annualized Return
            (geometric), Annualized Volatility, Sharpe Ratio (the annualized average return
            above the risk free rate over the volatility), Maximum Drawdown, Average
            Turnover per rebalancing, Annualized Costs, and the In-Sample Return and
            In-Sample Sharpe Ratio: what the weights expected when they were set (see the
            Notes). For the returns, the
            daily returns after costs of every portfolio and the benchmark. For
            the weights, the weights each optimizer set on each rebalancing date.

        Notes:
        - The returns are daily total returns (from adjusted closing prices). The
          estimates use the returns between the days on which every asset has a return
          (a closed market's day carried into the next); the portfolios earn
          the returns of every day, so a day on which one market is closed (its assets
          return 0%, the next day covers both) still counts for the others, up to the
          last day of the data. An asset whose returns end earlier (delisted or
          acquired) ends the estimates and rebalancing on its last return; the portfolios
          then hold it at 0% up to the end, and a warning says so. Each portfolio and the
          benchmark are measured over the days they have a return; the benchmark's return
          on a day none of the assets traded is carried into the next day of the
          portfolios, compounded, so none of its returns is lost.
        - Returns on every calendar day (such as those of cryptocurrencies, with returns
          on Saturdays and Sundays) are annualized with 365 days a year, returns on
          trading days with 252, for the estimates and for each portfolio and the
          benchmark on its own.
        - When an optimizer finds no weights on a rebalancing date (e.g. the maximum Sharpe
          ratio when no asset beat the risk free rate over the lookback), the portfolio
          keeps its drifted weights until the next date, and a warning says how often.
          Before its first weights it holds nothing and has no returns, so it starts
          later than the others, and with weight bounds no portfolio meets it has no
          returns at all.
        - The In-Sample Return is the average over the rebalancing dates of w · mu, the
          annualized return the weights set on a date expected from the estimates of
          their own window (with the chosen expected return and covariance estimators),
          and the In-Sample Sharpe Ratio the average of $$(w' * mu - r_f) / sqrt(w' * Sigma * w)$$.
          This is the promise an optimizer makes, on the same dates as the realised
          return next to it, so the gap between the two is the estimation error that
          DeMiguel et al. describe. The in-sample return is arithmetic, the realised
          Annualized Return geometric, which is lower by about half the variance.
        - The lookback window is the lookback trading days up to and including the rebalancing date.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "JNJ", "XOM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.portfolio.get_optimization_backtest(transaction_cost=0.001)
        ```

        Which returns:

        | Portfolio                |   Annualized Return |   Annualized Volatility |   Sharpe Ratio |   Maximum Drawdown |   Average Turnover |   Annualized Costs |   In-Sample Return |   In-Sample Sharpe Ratio |
        |:-------------------------|--------------------:|------------------------:|---------------:|-------------------:|-------------------:|-------------------:|-------------------:|-------------------------:|
        | Minimum Variance         |              0.0891 |                  0.1375 |         0.4061 |            -0.1268 |             0.0667 |             0.0008 |             0.1163 |                   0.6525 |
        | Maximum Sharpe           |              0.0828 |                  0.2124 |         0.2971 |            -0.2776 |             0.4378 |             0.0052 |             0.3317 |                   1.4328 |
        | Risk Parity              |              0.1242 |                  0.1469 |         0.6056 |            -0.1439 |             0.0428 |             0.0005 |             0.1429 |                   0.7982 |
        | Hierarchical Risk Parity |              0.1003 |                  0.1382 |         0.4784 |            -0.135  |             0.0474 |             0.0006 |             0.1176 |                   0.6484 |
        | Maximum Diversification  |              0.1225 |                  0.1426 |         0.6085 |            -0.1357 |             0.0617 |             0.0007 |             0.1468 |                   0.8404 |
        | Inverse Volatility       |              0.122  |                  0.151  |         0.5798 |            -0.1484 |             0.0415 |             0.0005 |             0.1408 |                   0.7745 |
        | Equal Weight             |              0.1407 |                  0.1624 |         0.6519 |            -0.1594 |             0.0388 |             0.0005 |             0.1582 |                   0.8381 |
        | Benchmark                |              0.1285 |                  0.1799 |         0.545  |            -0.221  |                    |                    |                    |                          |
        """
        check_option("output", output, ("summary", "returns", "weights"))
        if isinstance(methods, str):
            methods = [
                method.strip() for method in methods.split(",") if method.strip()
            ]
        methods = list(methods or DEFAULT_BACKTEST_METHODS)
        unknown = [method for method in methods if method not in BACKTEST_METHODS]
        if unknown:
            raise InvalidArgumentError(
                f"Unknown methods: {', '.join(unknown)}; choose from "
                f"{', '.join(BACKTEST_METHODS)}."
            )
        if "equal_weight" not in methods:
            methods.append("equal_weight")

        returns = self._get_returns("daily", include_benchmark=False)
        if lookback < returns.shape[1] + 2:
            raise InvalidArgumentError(
                f"A lookback of {lookback} days is too short to estimate the covariance "
                f"of {returns.shape[1]} assets; pass a lookback of at least {returns.shape[1] + 2} days."
            )
        benchmark = self._get_benchmark_returns("daily")
        if expected_returns == "capm" and benchmark is None:
            raise InvalidArgumentError(
                "The CAPM expected returns need a benchmark: set benchmark_ticker in the Toolkit or "
                "pass other expected_returns."
            )
        if covariance == "ledoit_wolf_single_factor" and benchmark is None:
            raise InvalidArgumentError(
                "The single factor covariance needs a benchmark: set benchmark_ticker in the Toolkit "
                "or pass another covariance."
            )
        periods_per_year = self._get_periods_per_year("daily", returns.index)
        # The portfolios earn every day's return up to the end of the data: a day on
        # which only some markets traded is a 0% return for the others, whose next return
        # covers both days. A day on which none of the assets traded (only the benchmark's
        # market was open) is no day of the portfolios.
        holding_returns = (
            self._historical_data["daily"]["Return"]
            .loc[returns.index[0] : self._end_date, returns.columns]
            .dropna(how="all")
        )
        # An asset whose returns stop early (delisted or acquired) ends the estimates and
        # the rebalancing on its last return, which is worth a warning once a rebalancing
        # date of the data falls after it.
        if any(
            date > returns.index[-1]
            for date in backtest_model.get_rebalancing_dates(
                holding_returns.index, rebalancing, 1
            )
        ):
            ended = [
                asset
                for asset in returns.columns
                if holding_returns[asset].last_valid_index() <= returns.index[-1]
            ]
            logger.warning(
                "%s has no returns after %s, the last day on which every asset has a "
                "return, so the portfolios set no new weights after it and hold %s at a "
                "0%% return up to %s.",
                ", ".join(ended),
                returns.index[-1],
                "them" if len(ended) > 1 else "it",
                holding_returns.index[-1],
            )
        holding_returns = holding_returns.fillna(0)
        factors = self._get_factor_returns("daily") if covariance == "factor" else None
        # The estimates of a window are the same for every method, so they are made once.
        estimates: dict = {}

        estimate = functools.partial(
            backtest_model.get_window_estimates,
            estimates=estimates,
            risk_free_rate=functools.partial(self._get_risk_free_rate, "daily"),
            periods_per_year=periods_per_year,
            covariance=covariance,
            covariance_span=covariance_span,
            expected_returns=expected_returns,
            expected_returns_span=expected_returns_span,
            benchmark=(
                self._get_benchmark_returns("daily", returns.index)
                if expected_returns == "capm"
                or covariance == "ledoit_wolf_single_factor"
                else None
            ),
            factors=factors,
        )
        strategies = {
            BACKTEST_METHODS[method]: functools.partial(
                backtest_model.get_strategy_weights,
                method=method,
                generator=np.random.default_rng(RANDOM_BACKTEST_SEED),
                estimate=estimate,
                periods_per_year=periods_per_year,
                minimum_weight=minimum_weight,
                maximum_weight=maximum_weight,
            )
            for method in methods
        }

        net_returns, weights_table, turnover = backtest_model.get_walk_forward_backtest(
            returns,
            strategies,
            backtest_model.get_rebalancing_dates(returns.index, rebalancing, lookback),
            lookback,
            transaction_cost,
            maximum_turnover,
            holding_returns,
        )

        if output == "weights":
            return self._round(weights_table, rounding)

        if benchmark is not None:
            net_returns[BENCHMARK_TICKER] = self._get_benchmark_returns(
                "daily", net_returns.index
            )
        if output == "returns":
            return self._round(net_returns, rounding)

        # A strategy can start late and the benchmark can miss days. Use each
        # column's own return dates for both the average risk free rate and the
        # number of days per year (365 calendar days or 252 trading days).
        risk_free_rates = pd.Series(
            {
                name: self._get_risk_free_rate("daily", path.dropna().index)
                for name, path in net_returns.items()
            }
        )
        summary = backtest_model.get_backtest_statistics(
            net_returns,
            turnover,
            get_observations_per_year(net_returns),
            risk_free_rates,
            transaction_cost,
        )
        # What each optimizer's weights expected from their own window, so the gap
        # between the promise and the realised return shows in one table.
        for date in weights_table.index:
            position = returns.index.get_loc(date)
            estimate(returns.iloc[position - lookback + 1 : position + 1])
        summary = summary.join(
            backtest_model.get_in_sample_expectations(weights_table, estimates)
        )
        summary.index.name = "Portfolio"
        return self._round(summary, rounding)

    @handle_errors
    def get_expected_returns_estimate(
        self,
        method: str | list[str] | None = None,
        period: str = "daily",
        span: int = 180,
        adjust: bool = True,
        ranking: list | dict | pd.Series | None = None,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Estimate the annualized expected return of every asset with every estimator the
        optimizers take, side by side.

        The expected return of an asset is the input that mean-variance weights are most sensitive to (Chopra and
        Ziemba, 1993), and it can only be estimated from a short and noisy history: the precision of an average return
        grows with the length of the history in years, not with the number of periods within them (Merton, 1980), so
        even decades of data leave it imprecise. An
        optimizer that takes such estimates at face value bets most on the assets whose averages happen to be highest
        in the sample. The estimators differ in how they deal with this: by weighting recent periods, by deriving the
        returns from a model of risk, by shrinking the averages towards a common value or by using only an ordering of
        the assets. Setting them side by side shows how much the choice moves the weights' most sensitive input.

        Read each asset across the columns: a large move from the Historical Mean to a shrunk, CAPM or centroid
        figure shows how much of that asset's estimate came from its own average. Where the estimators disagree on
        which assets lead, mean-variance weights built on them will disagree too.

        The Historical Mean is the arithmetic average return per period, scaled to a year. It is the sample estimate
        of the expected return in the mean-variance analysis of Markowitz (1952), unbiased but noisy.

        The formula for the Historical Mean is as follows:

        - mu_i = P * sum(t=1..T, r_{i,t}) / T

        Where $$r_{i,t}$$ is the return of asset i in period t of the T periods and P the number of periods in a year (252
        for daily returns). It is the expected return for a single period scaled to a year, without compounding, which
        is the input mean-variance analysis assumes; a few extreme periods move it as much as many ordinary ones.

        A higher Historical Mean means the asset's returns averaged more per period over these dates, which is an
        estimate of the expected return and not a forecast of what the asset will earn. Set it against the Geometric
        Mean of the same history: a large gap between the two comes from volatility, and the Historical Mean is the one
        that flatters volatile assets. Figures are comparable across assets only over identical dates, since a shorter
        or later history of the same asset gives a different average.

        The Geometric Mean is the compounded average return over the history: the constant yearly return that turns
        the first value into the last, also called the compound annual growth rate (CAGR).

        The formula for the Geometric Mean is as follows:

        - mu_i = prod(t=1..T, 1 + r_{i,t})^(P / T) - 1

        Where $$r_{i,t}$$ is the return of asset i in period t of the T periods and P the number of periods in a year. It
        lies below the arithmetic average by about half the variance of the returns, so volatile assets look less
        attractive than with the Historical Mean; it describes the growth of wealth that was achieved rather than the
        expected return of a single period.

        A higher Geometric Mean means the asset compounded faster over the same dates, which is the growth an investor
        holding it actually received, and a volatile asset with a high Historical Mean can show a lower figure here than
        a calm one. Do not set it beside a forward-looking figure such as the CAPM Expected Return as if both estimated
        the same quantity, because this one is a realized growth rate over a history. For the same average return, more
        dispersion between the periods gives a lower value.

        The Exponentially Weighted Mean is the average return with weights that fall geometrically with the age of a
        period, so recent periods count most and the estimate follows changes in the trend.

        The formula for the Exponentially Weighted Mean starts from the smoothing factor $$alpha$$ of the span n, the
        number of periods over which the weights spread:

        - alpha = 2 / (n + 1)

        It averages the returns $$r_{i,t}$$ of asset i over the T periods with weights $$(1 - alpha)^(T - t)$$ and scales
        the average $$m_i$$ to a year with P, the number of periods in a year:

        - m_i = sum(t=1..T, (1 - alpha)^(T - t) * r_{i,t}) / sum(t=1..T, (1 - alpha)^(T - t))
        - mu_i = P * m_i

        A short span reacts quickly to recent returns and is noisier still than the Historical Mean; recent winners
        get the highest expected returns, a bet on momentum rather than an estimate that is more precise.

        The Exponentially Weighted Geometric Mean compounds the Exponentially Weighted Mean over a year, the yearly
        growth that the recent average return per period implies.

        The formula for the Exponentially Weighted Geometric Mean starts from the smoothing factor $$alpha$$ of the span
        n, the number of periods over which the weights spread:

        - alpha = 2 / (n + 1)

        It averages the returns $$r_{i,t}$$ of asset i over the T periods with weights $$(1 - alpha)^(T - t)$$ and
        compounds the average $$m_i$$ over P, the number of periods in a year:

        - m_i = sum(t=1..T, (1 - alpha)^(T - t) * r_{i,t}) / sum(t=1..T, (1 - alpha)^(T - t))
        - mu_i = (1 + m_i)^P - 1

        It reads as a compounded annual return weighted towards the recent past, and lies above the Exponentially
        Weighted Mean for a positive average, as compounding adds the returns on returns.

        The CAPM Expected Return is the return the Capital Asset Pricing Model of Sharpe (1964) requires of an asset
        for its market risk: the risk free rate plus the asset's beta times the market risk premium, with the
        benchmark as the market. It replaces the noisy average of each asset by one average, that of the market, and a
        beta, which is estimated far more precisely.

        The formula for the CAPM Expected Return starts from the beta of asset i, the covariance of its returns $$r_i$$
        with the benchmark returns $$r_m$$ over the variance of the benchmark returns:

        - beta_i = cov(r_i, r_m) / var(r_m)

        It adds $$beta_i$$ times the annualized excess return of the benchmark to the annualized risk free rate $$r_f$$,
        with P the number of periods in a year:

        - mu_i = r_f + beta_i * (P * mean(r_m) - r_f)

        Assets with the same beta get the same expected return, whatever their own history, so the estimate is as good
        as the model: assets with a low beta have earned more, and those with a high beta less, than it predicts
        (Frazzini and Pedersen, 2014).

        The Bayes-Stein Shrinkage pulls the average returns towards the average return of the minimum variance
        portfolio, by an intensity that grows as the averages differ less compared to their estimation error. Jorion
        (1986) derived it as a Bayesian estimator with a prior centred on that common return, which removes much of
        the estimation error of the averages.

        The formula for the Bayes-Stein Shrinkage starts from the sample covariance S (with $$n - 1$$ in the denominator)
        of the T periods of the N assets, rescaled as Jorion proposed, and the average return $$mu_0$$ of the minimum
        variance portfolio of the averages m, with u a vector of ones:

        - Sigma = S * (T - 1) / (T - N - 2)
        - mu_0 = u' * Sigma^(-1) * m / (u' * Sigma^(-1) * u)

        The shrinkage intensity $$phi$$ follows from the distance d between the averages and the common return, measured
        in the units of the covariance:

        - d = m - mu_0 * u
        - phi = (N + 2) / ((N + 2) + T * d' * Sigma^(-1) * d)

        The estimate moves every average that share of the way towards $$mu_0$$, scaled to a year with P, the number of
        periods in a year:

        - mu = P * ((1 - phi) * m + phi * mu_0 * u)

        A $$phi$$ close to 1 means the history cannot tell the assets apart, and the estimate gives them almost the same
        expected return; the minimum variance portfolio then becomes the natural choice.

        The James-Stein Shrinkage pulls every average return towards their grand mean, the average of the average
        returns. James and Stein (1961) showed that for three or more means, this shrinkage lowers the total squared
        error of the estimates compared to the averages themselves, whatever the true means are.

        The formula for the James-Stein Shrinkage starts from the averages $$m_i$$ of the N assets over the T periods and
        their grand mean g:

        - g = sum(i=1..N, m_i) / N

        The intensity beta compares the noise in the averages, from the eigenvalues $$lambda_k$$ of the sample covariance
        (with $$n - 1$$ in the denominator), with their spread around the grand mean, and is kept between 0 and 1 (the
        positive-part estimator in the form of Meucci, 2005, for an unknown covariance):

        - beta = (sum(k=1..N, lambda_k) - 2 * max(lambda_k)) / (T * sum(i=1..N, (m_i - g)^2))

        The estimate moves every average that share of the way to the grand mean, scaled to a year with P, the number
        of periods in a year:

        - mu_i = P * ((1 - beta) * m_i + beta * g)

        The larger the estimation noise compared to the spread of the averages, the closer the estimates lie together;
        the ranking of the assets stays that of their averages.

        The Bodnar-Okhrin-Parolya Shrinkage combines the average returns and a target, their grand mean, with weights
        that are optimal for the quadratic loss when the number of assets grows with the number of periods (Bodnar,
        Okhrin and Parolya, 2019). Unlike the James-Stein Shrinkage, the two weights need not add up to one.

        The formula for the Bodnar-Okhrin-Parolya Shrinkage starts from the averages m of the N assets over the T
        periods, the target b, a vector that holds their grand mean, and three quadratic forms with the inverse of the
        sample covariance S (with $$n - 1$$ in the denominator):

        - Q_1 = m' * S^(-1) * m
        - Q_2 = m' * S^(-1) * b
        - Q_3 = b' * S^(-1) * b

        The weight a of the averages and c of the target follow from them:

        - a = ((Q_1 - N / (T - N)) * Q_3 - Q_2^2) / (Q_1 * Q_3 - Q_2^2)
        - c = (1 - a) * Q_2 / Q_3

        The estimate combines the two and is scaled to a year with P, the number of periods in a year:

        - mu = P * (a * m + c * b)

        A weight a well below 1 means the averages carry little information beyond their grand mean; the estimate can
        then lie further from the averages than either of them.

        The Centroid Expected Return derives the expected returns from an ordering of the assets alone, from the
        highest expected return to the lowest (Almgren and Chriss, 2006). The centroid is the centre of the set of all
        return vectors that respect the ordering, the best estimate given only that ordering, so a view, an analyst
        ranking or the scores of any metric of the Toolkit can drive the weights without a figure for every return.

        The formula for the Centroid Expected Return starts from the expected value $$c_j$$ of the j-th largest of N
        standard normal draws, with InverseNormal the inverse of the standard normal distribution function and a a
        constant of the approximation:

        - a = 0.4424 - 0.1185 * N^(-0.21)
        - c_j = InverseNormal((N + 1 - j - a) / (N - 2 * a + 1))

        The expected return of asset i, ranked j-th, scales $$c_j$$ by its annualized volatility $$sigma_i$$ (with
        $$n - 1$$ in the denominator):

        - mu_i = c_j * sigma_i

        Assets ranked together share the average $$c_j$$ of the positions they occupy. Every asset's expected return over
        its volatility is its centroid value, so the ordering sets the Sharpe ratios and the size of the past returns
        plays no part, which removes their estimation error from the weights.

        Read the Centroid Expected Return as a rank score: the top asset gets the highest value, and the values are
        fixed by the ordering and the number of assets, so the spacing between them says nothing about how much better
        one asset is expected to do than another. Each value is scaled by the asset's volatility, so two assets at the
        same rank but with different risks get different expected returns, and the riskier one looks more attractive,
        which is the trap to check when the ordering comes from a score rather than from a view.

        For more information, see the following papers:

        - Historical Mean: Markowitz, H. (1952). "Portfolio Selection." The Journal of Finance, 7(1), 77-91.
        - Historical Mean: Merton, R. C. (1980). "On Estimating the Expected Return on the Market: An Exploratory
          Investigation." Journal of Financial Economics, 8(4), 323-361.
        - Historical Mean: Chopra, V. K. and Ziemba, W. T. (1993). "The Effect of Errors in Means, Variances, and
          Covariances on Optimal Portfolio Choice." The Journal of Portfolio Management, 19(2), 6-11.
        - CAPM Expected Return: Sharpe, W. F. (1964). "Capital Asset Prices: A Theory of Market Equilibrium under
          Conditions of Risk." The Journal of Finance, 19(3), 425-442.
        - CAPM Expected Return: Frazzini, A. and Pedersen, L. H. (2014). "Betting Against Beta." Journal of Financial
          Economics, 111(1), 1-25.
        - James-Stein Shrinkage: James, W. and Stein, C. (1961). "Estimation with Quadratic Loss." Proceedings of the
          Fourth Berkeley Symposium on Mathematical Statistics and Probability, 1, 361-379.
        - James-Stein Shrinkage: Meucci, A. (2005). "Risk and Asset Allocation." Springer.
        - Bayes-Stein Shrinkage: Jorion, P. (1986). "Bayes-Stein Estimation for Portfolio Analysis." Journal of
          Financial and Quantitative Analysis, 21(3), 279-292.
        - Bodnar-Okhrin-Parolya Shrinkage: Bodnar, T., Okhrin, O. and Parolya, N. (2019). "Optimal Shrinkage Estimator
          for High-Dimensional Mean Vector." Journal of Multivariate Analysis, 170, 63-79.
        - Centroid Expected Return: Almgren, R. and Chriss, N. (2006). "Optimal Portfolios from Ordering Information."
          Journal of Risk, 9(1), 1-47.

        Also known as:
        - Historical Mean: mean historical return, arithmetic mean return, sample mean
        - Geometric Mean: geometric mean return
        - Exponentially Weighted Mean: EWMA return, exponential mean return
        - Exponentially Weighted Geometric Mean: compounded EWMA return
        - CAPM Expected Return: CAPM return, equilibrium return, beta-implied return
        - Bayes-Stein Shrinkage: Bayes-Stein mean, Jorion estimator, shrunk mu
        - James-Stein Shrinkage: James-Stein mean, shrunk $$mu$$, shrinkage expected returns
        - Bodnar-Okhrin-Parolya Shrinkage: BOP estimator, optimal shrinkage mean
        - Centroid Expected Return: centroid returns, ranking returns, returns from an ordering

        Referenced against:
        - PyPortfolioOpt, mean_historical_return (Geometric Mean): https://pyportfolioopt.readthedocs.io/en/latest/ExpectedReturns.html#pypfopt.expected_returns.mean_historical_return
        - PyPortfolioOpt, ema_historical_return (Exponentially Weighted Mean, Exponentially Weighted Geometric Mean): https://pyportfolioopt.readthedocs.io/en/latest/ExpectedReturns.html#pypfopt.expected_returns.ema_historical_return
        - PyPortfolioOpt, capm_return (CAPM Expected Return): https://pyportfolioopt.readthedocs.io/en/latest/ExpectedReturns.html#pypfopt.expected_returns.capm_return
        - Riskfolio-Lib, mean_vector (Exponentially Weighted Mean, the recursion): https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/parameters.html#ParamsEstimation.mean_vector
        - skfolio, ShrunkMu (James-Stein Shrinkage): https://skfolio.org/generated/skfolio.moments.ShrunkMu.html
        - skfolio, ShrunkMu (Bodnar-Okhrin-Parolya Shrinkage): https://skfolio.org/generated/skfolio.moments.ShrunkMu.html

        Shares similar logic:
        - skfolio, ShrunkMu (Bayes-Stein Shrinkage): https://skfolio.org/generated/skfolio.moments.ShrunkMu.html
        - Riskfolio-Lib, mean_vector (James-Stein Shrinkage): https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/parameters.html#ParamsEstimation.mean_vector
        - Riskfolio-Lib, mean_vector (Bodnar-Okhrin-Parolya Shrinkage): https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/parameters.html#ParamsEstimation.mean_vector
        - PortfolioAnalytics (R), ac.ranking (Centroid Expected Return): https://github.com/cran/PortfolioAnalytics/blob/2.1.2/R/ac_ranking.R#L31
        - PortfolioAnalytics (R), centroid.complete.mc (Centroid Expected Return): https://github.com/cran/PortfolioAnalytics/blob/2.1.2/R/ac_ranking.R#L97

        Args:
            method (str | list[str] | None, optional): The estimators. Options are: "mean" (Historical Mean, the
                arithmetic average), "geometric" (Geometric Mean, the compounded average), "exponential"
                (Exponentially Weighted Mean, recent periods weigh most), "exponential_geometric" (Exponentially
                Weighted Geometric Mean, that average compounded over a year), "capm" (CAPM Expected Return, from each
                asset's beta to the benchmark, Sharpe, 1964), "bayes_stein" (Bayes-Stein Shrinkage, towards the
                average of the minimum variance portfolio, Jorion, 1986), "james_stein" (James-Stein Shrinkage,
                towards the grand mean, James and Stein, 1961), "bodnar_okhrin_parolya" (Bodnar-Okhrin-Parolya
                Shrinkage, the averages and their grand mean combined with optimal weights, Bodnar, Okhrin and
                Parolya, 2019), "centroid" (Centroid Expected Return, from an ordering of the assets, Almgren and
                Chriss, 2006). Defaults to None, all of them (CAPM only when there is a benchmark, Centroid only
                with a ranking).
            period (str, optional): The frequency of the returns. Options are: "daily" (daily returns), "weekly"
                (weekly returns), "monthly" (monthly returns), "quarterly" (quarterly returns), "yearly" (yearly
                returns). Defaults to "daily".
            span (int, optional): The span in periods of the exponential averages.
                Defaults to 180.
            adjust (bool, optional): Whether the exponential averages normalize the weights over the whole history
                rather than follow the recursion m_t = α r_t + (1 - α) m_(t-1). Defaults to True.
            ranking (list | dict | pd.Series | None, optional): The ordering of the centroid estimator, from the
                highest expected return to the lowest: a list of every asset (["MSFT", "AAPL", ...]), whose entries
                can be lists of assets ranked together (["MSFT", ["AAPL", "JNJ"], "XOM"]), or a score per asset
                ({"AAPL": 2.1, ...} or a pd.Series, higher is better, equal scores ranked together). Defaults to
                None.
            include_benchmark (bool, optional): Whether to include the benchmark as an
                asset. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The annualized expected return per asset (rows) and estimator
            (columns), from the periods in which every asset has a return.

        Notes:
        - The geometric and exponential geometric averages are compounded annual returns; the
          others are arithmetic returns per period times P, without compounding.
        - The CAPM Expected Return takes the benchmark's arithmetic average return times P.
          PyPortfolioOpt's `capm_return` compounds the benchmark's return by default
          (`compounding=True`); the values here match its `compounding=False`.
        - James-Stein needs at least three assets to shrink (with two, its β is negative
          and clipped to 0); skfolio and Riskfolio-Lib leave β unclipped. Bayes-Stein
          uses Jorion's Σ, where skfolio's and Riskfolio-Lib's Bayes-Stein estimators use S.
        - The centroid values follow, within 0.01, the mean of sorted normal draws that
          PortfolioAnalytics' centroid.complete.mc simulates. PortfolioAnalytics takes the order
          from the lowest return up and rescales the centroid to lie between -0.05 and 0.05,
          where here it is scaled by each asset's volatility, so every asset's return over its
          volatility is its centroid value.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "JNJ", "XOM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.portfolio.get_expected_returns_estimate(
            show_columns=["Mean", "Geometric", "Bayes-Stein", "James-Stein", "Bodnar-Okhrin-Parolya"]
        )
        ```

        Which returns:

        |      |   Mean |   Geometric |   Bayes-Stein |   James-Stein |   Bodnar-Okhrin-Parolya |
        |:-----|-------:|------------:|--------------:|--------------:|------------------------:|
        | AAPL | 0.1932 |      0.1672 |        0.1673 |        0.1932 |                  0.1291 |
        | MSFT | 0.2017 |      0.1838 |        0.1695 |        0.2017 |                  0.1222 |
        | JNJ  | 0.0987 |      0.0884 |        0.1418 |        0.0987 |                  0.2051 |
        | XOM  | 0.2911 |      0.2898 |        0.1937 |        0.2911 |                  0.0503 |
        """
        returns = self._get_returns(period, include_benchmark)
        benchmark = self._get_benchmark_returns(period, returns.index)
        if method is None:
            methods = [
                name
                for name in optimization_model.EXPECTED_RETURN_METHODS
                if (name != "capm" or benchmark is not None)
                and (name != "centroid" or ranking is not None)
            ]
        else:
            methods = [method] if isinstance(method, str) else list(method)
        risk_free_rate = self._get_risk_free_rate(period, returns.index)
        table = pd.DataFrame(
            {
                EXPECTED_RETURN_NAMES.get(
                    name, name
                ): optimization_model.get_expected_returns(
                    returns,
                    self._get_periods_per_year(period, returns.index),
                    name,
                    span,
                    benchmark,
                    risk_free_rate,
                    adjust,
                    ranking,
                )
                for name in methods
            }
        )
        return self._round(table, rounding)

    @handle_errors
    def get_covariance_estimate(
        self,
        method: str = "sample",
        period: str = "daily",
        span: int = 180,
        shrinkage: float = 0.1,
        gerber_threshold: float = 0.5,
        gerber_statistic: int = 1,
        denoise_alpha: float = 0.0,
        components: int = 1,
        factor_selection: str = "ols",
        factors: pd.DataFrame | None = None,
        region: str = "United States",
        half_life: float = 40,
        seed: int | None = 0,
        correlation: bool = False,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Estimate the annualized covariance matrix of the assets, with one of the estimators the
        optimizers take.

        The covariance matrix holds the variance of every asset and the covariance of every pair, the risk input of
        the mean-variance analysis of Markowitz (1952). With N assets it holds N (N + 1) / 2 numbers to estimate, and
        when N is not small compared to the number of periods T, the sample estimate is noisy and ill-conditioned: its
        smallest eigenvalues come out too small, and an optimizer that inverts it puts large weights on the
        combinations of assets that only look safe in the sample. The estimators differ in how they deal with this: by
        shrinking towards a structured target, by cleaning the eigenvalues, by weighting recent periods, by counting
        only large moves or by resisting outliers. Every estimate is annualized with the number of periods in a year.

        The Sample Covariance is the textbook estimate: the average product of the deviations of two assets' returns
        from their means.

        The formula for the Sample Covariance is as follows:

        - S_{i,j} = sum(t=1..T, (r_{i,t} - m_i) * (r_{j,t} - m_j)) / (T - 1)

        Where $$r_{i,t}$$ is the return of asset i in period t of the T periods and $$m_i$$ its average. It is unbiased
        and suits a history with many more periods than assets; with few periods per asset it understates the risk of the
        portfolios an optimizer picks, and with fewer periods than assets it cannot be inverted at all.

        The Ledoit-Wolf Shrinkage pulls the sample covariance towards the identity matrix scaled by the average
        variance, with the shrinkage intensity that minimizes the expected squared (Frobenius) distance to the true
        covariance matrix (Ledoit and Wolf, 2004). The target has no estimation error and the sample covariance no
        bias, and the mix keeps the matrix well-conditioned.

        The formula for the Ledoit-Wolf Shrinkage starts from the sample covariance S of the demeaned returns $$y_{i,t}$$
        of the N assets over the T periods, divided by T, and the target F, the identity matrix I times the average
        variance $$nu$$:

        - S_{i,j} = sum(t=1..T, y_{i,t} * y_{j,t}) / T
        - nu = sum(i=1..N, S_{i,i}) / N
        - F = nu * I

        The intensity delta compares the variance of the entries of S, $$b^2$$, with their squared distance from the
        target, $$d^2$$:

        - b^2 = sum(t=1..T, sum(i=1..N, sum(j=1..N, (y_{i,t} * y_{j,t} - S_{i,j})^2))) / (N * T^2)
        - d^2 = sum(i=1..N, sum(j=1..N, (S_{i,j} - F_{i,j})^2)) / N
        - delta = min(b^2, d^2) / d^2

        The estimate moves S that share of the way to the target:

        - Sigma = (1 - delta) * S + delta * F

        A delta close to 0 means the sample covariance is precise enough on its own, one close to 1 that the history
        cannot tell the assets apart. The target treats every asset as equally volatile and unrelated, so it also
        pulls the correlations towards zero.

        The Ledoit-Wolf Constant Correlation Shrinkage pulls the sample covariance towards the matrix that keeps every
        sample variance and sets every correlation to the average sample correlation (Ledoit and Wolf, 2004, "Honey, I
        Shrunk the Sample Covariance Matrix"). The target keeps each asset's own variance and the general level of
        co-movement, so only the differences between the correlations, which are mostly noise, are shrunk.

        The formula for the Ledoit-Wolf Constant Correlation Shrinkage starts from the sample covariance S of the demeaned
        returns $$y_{i,t}$$ of the N assets over the T periods, divided by T, its correlations $$R_{i,j}$$ and their
        average $$r_avg$$ off the diagonal:

        - S_{i,j} = sum(t=1..T, y_{i,t} * y_{j,t}) / T
        - r_avg = (sum(i=1..N, sum(j=1..N, R_{i,j})) - N) / (N * (N - 1))

        The target F keeps the variances and gives every pair the average correlation:

        - F_{i,i} = S_{i,i}
        - F_{i,j} = r_avg * sqrt(S_{i,i} * S_{j,j}) if i != j

        The intensity follows from the variances $$pi_{i,j}$$ of the entries of S, their covariances $$theta_{i,j}$$ with
        the sample variances, the covariance rho of the target with S, and the squared distance $$gamma$$ between the
        target and S:

        - pi_{i,j} = sum(t=1..T, (y_{i,t} * y_{j,t} - S_{i,j})^2) / T
        - theta_{i,j} = sum(t=1..T, (y_{i,t}^2 - S_{i,i}) * (y_{i,t} * y_{j,t} - S_{i,j})) / T if i != j
        - theta_{i,i} = 0
        - rho = sum(i=1..N, pi_{i,i}) + r_avg * sum(i=1..N, sum(j=1..N, sqrt(S_{j,j} / S_{i,i}) * theta_{i,j}))
        - gamma = sum(i=1..N, sum(j=1..N, (F_{i,j} - S_{i,j})^2))
        - delta = max(0, min((sum(i=1..N, sum(j=1..N, pi_{i,j})) - rho) / (gamma * T), 1))

        The estimate moves S that share of the way to the target:

        - Sigma = (1 - delta) * S + delta * F

        It suits stocks, whose correlations share a common level that the identity target of the Ledoit-Wolf Shrinkage
        ignores; it keeps the variances of the sample covariance.

        The Ledoit-Wolf Single Factor Shrinkage pulls the sample covariance towards the covariance matrix that the
        market model implies, with the benchmark as the market (Ledoit and Wolf, 2003). Each return is a beta times
        the market return plus a residual unrelated to the other assets, a target with only 2N + 1 parameters that is
        estimated precisely, while the sample covariance adds what the factor leaves out.

        The formula for the Ledoit-Wolf Single Factor Shrinkage starts from the sample covariance S of the demeaned
        returns $$y_{i,t}$$ of the N assets over the T periods, divided by T, the covariances $$S_{i,m}$$ of the assets
        with the benchmark and the variance $$S_{m,m}$$ of the benchmark:

        - S_{i,j} = sum(t=1..T, y_{i,t} * y_{j,t}) / T

        The target F keeps the variances and takes the covariances the market model implies, $$beta_i * beta_j$$ times the
        variance of the market:

        - F_{i,i} = S_{i,i}
        - F_{i,j} = S_{i,m} * S_{j,m} / S_{m,m} if i != j

        The intensity follows from the variances $$pi_{i,j}$$ of the entries of S, the covariance rho of the target with S
        (the sum of the estimated covariances between the entries of F and those of S, as derived by Ledoit and Wolf,
        2003), and the squared distance $$gamma$$ between the target and S:

        - pi_{i,j} = sum(t=1..T, (y_{i,t} * y_{j,t} - S_{i,j})^2) / T
        - gamma = sum(i=1..N, sum(j=1..N, (F_{i,j} - S_{i,j})^2))
        - delta = max(0, min((sum(i=1..N, sum(j=1..N, pi_{i,j})) - rho) / (gamma * T), 1))

        The estimate moves S that share of the way to the target:

        - Sigma = (1 - delta) * S + delta * F

        It suits assets that share one dominant factor; the benchmark should be the market the assets belong to, as a
        target from an unrelated benchmark explains little of their co-movement.

        The Oracle Approximating Shrinkage (OAS) pulls the sample covariance towards the identity matrix scaled by the
        average variance, like the Ledoit-Wolf Shrinkage, with an intensity that Chen, Wiesel, Eldar and Hero (2010)
        derived for normally distributed returns by iterating towards the oracle intensity. It converges faster and
        shrinks more when there are few periods.

        The formula for the Oracle Approximating Shrinkage starts from the sample covariance S of the demeaned returns
        $$y_{i,t}$$ of the N assets over the T periods, divided by T, the average variance $$nu$$ and the average squared
        entry A:

        - S_{i,j} = sum(t=1..T, y_{i,t} * y_{j,t}) / T
        - nu = sum(i=1..N, S_{i,i}) / N
        - A = sum(i=1..N, sum(j=1..N, S_{i,j}^2)) / N^2

        The intensity delta and the estimate, with I the identity matrix, are:

        - delta = min((A + nu^2) / ((T + 1) * (A - nu^2 / N)), 1)
        - Sigma = (1 - delta) * S + delta * nu * I

        It suits short histories of returns that are close to normal; with fat tails, the assumption behind the
        intensity no longer holds.

        The Fixed Shrinkage pulls the sample covariance towards the identity matrix scaled by the average variance,
        the target of Ledoit and Wolf (2004), by an intensity that is chosen rather than estimated.

        The formula for the Fixed Shrinkage is as follows:

        - Sigma = (1 - delta) * S + delta * nu * I

        Where S is the sample covariance (with $$n - 1$$ in the denominator), $$nu$$ the average of its diagonal, the
        average variance, I the identity matrix and $$delta$$ the intensity between 0 (the sample covariance) and 1 (the
        scaled identity). It gives a predictable amount of shrinkage for every sample, where the estimated intensities
        change with it.

        The diagonal moves towards the average variance: an asset more volatile than average gets a smaller variance
        here than in the sample, and a calmer one a larger variance. Every off-diagonal covariance is cut by the same
        share, so the pairwise co-movement keeps its ordering and the estimate is the sample matrix with its extremes
        pulled in, not a new view on the assets. Because the share is chosen rather than fitted, a result that holds for
        two different shares says little about which one is right.

        The Semicovariance measures how the assets move together below a return of zero, each return above it counting
        as zero, for an investor who minds only losses (Estrada, 2008). Markowitz (1959) proposed the semivariance as
        the measure of downside risk; Estrada made it usable in mean-variance optimizers as a symmetric matrix.

        The formula for the Semicovariance is as follows:

        - Sigma_{i,j} = sum(t=1..T, min(r_{i,t}, 0) * min(r_{j,t}, 0)) / T

        Where $$r_{i,t}$$ is the return of asset i in period t of the T periods. Assets that gain when others lose have
        small semicovariances with them. The semivariance of a portfolio depends on which periods it loses in, which
        change with the weights, so the matrix is the heuristic approximation of Estrada (2008) rather than the exact
        downside risk of every portfolio.

        The Exponentially Weighted Covariance weighs the products of the deviations from the mean return by weights
        that fall geometrically with the age of a period, so recent periods count most and the matrix follows changes
        in volatility and correlation, the weighting of RiskMetrics (J.P. Morgan/Reuters, 1996).

        The formula for the Exponentially Weighted Covariance starts from the smoothing factor $$alpha$$ of the span n,
        the number of periods over which the weights spread, and the weights $$w_t$$ of the T periods:

        - alpha = 2 / (n + 1)
        - w_t = (1 - alpha)^(T - t) / sum(s=1..T, (1 - alpha)^(T - s))

        It weighs the products of the deviations of the returns $$r_{i,t}$$ of every pair of assets from their averages
        $$m_i$$:

        - Sigma_{i,j} = sum(t=1..T, w_t * (r_{i,t} - m_i) * (r_{j,t} - m_j))

        A short span reacts quickly to a change in market conditions and is noisier; RiskMetrics uses a decay factor
        $$1 - alpha$$ of 0.94 for daily returns, a span of about 32 periods.

        The Denoised Covariance replaces the eigenvalues of the correlation matrix that random returns alone could
        produce by their average (Laloux, Cizeau, Potters and Bouchaud, 2000; López de Prado, 2020). Random matrix
        theory gives the range in which the eigenvalues of the correlation matrix of T periods of N unrelated returns
        fall; the eigenvalues within it carry noise, and those above it the structure of the market.

        The formula for the Denoised Covariance starts from the eigenvalues $$lambda_k$$ and eigenvectors $$v_k$$ of the
        sample correlation matrix (with $$n - 1$$ in the denominator) and the upper edge $$lambda_plus$$ of the
        Marcenko-Pastur distribution, with $$sigma^2$$ the variance of the noise, fitted so that the Marcenko-Pastur
        density matches the eigenvalues:

        - lambda_plus = sigma^2 * (1 + sqrt(N / T))^2

        The eigenvalues below the edge are replaced by their average $$l_avg$$, which keeps the trace, the total variance:

        - l_k = l_avg if lambda_k < lambda_plus
        - l_k = lambda_k if lambda_k >= lambda_plus

        The correlation matrix G is rebuilt from them and rescaled to a unit diagonal with the sample standard
        deviations $$s_i$$:

        - G = sum(k=1..N, l_k * v_k * v_k')
        - Sigma_{i,j} = G_{i,j} * s_i * s_j / sqrt(G_{i,i} * G_{j,j})

        The signal eigenvectors and the total variance stay; what goes are the smallest eigenvalues, which make the
        inverse of the matrix, and with it optimized weights, chase estimation error.

        The Denoised Covariance keeps the sample variances on the diagonal, so what changes is how the assets co-move: a
        correlation that falls after denoising was carried by eigenvalues that random returns alone could produce. The
        denoising acts on the spectrum as a whole, so a single pair can move either way, and the difference matrix
        against the sample is what to read rather than any one entry. If most eigenvalues lie above the upper edge, few
        are replaced and the estimate stays close to the sample; if most lie below it, the denoised matrix is mostly
        their average.

        The Spectral Denoised Covariance sets the eigenvalues of the correlation matrix that random returns alone
        could produce to zero, so only the signal remains (López de Prado, 2020).

        The formula for the Spectral Denoised Covariance starts from the eigenvalues $$lambda_k$$ and eigenvectors $$v_k$$
        of the sample correlation matrix (with $$n - 1$$ in the denominator) and the upper edge $$lambda_plus$$ of the
        Marcenko-Pastur distribution, with $$sigma^2$$ the variance of the noise, fitted so that the Marcenko-Pastur
        density matches the eigenvalues:

        - lambda_plus = sigma^2 * (1 + sqrt(N / T))^2

        The eigenvalues below the edge are set to zero:

        - l_k = 0 if lambda_k < lambda_plus
        - l_k = lambda_k if lambda_k >= lambda_plus

        The correlation matrix G is rebuilt from them and rescaled to a unit diagonal with the sample standard
        deviations $$s_i$$:

        - G = sum(k=1..N, l_k * v_k * v_k')
        - Sigma_{i,j} = G_{i,j} * s_i * s_j / sqrt(G_{i,i} * G_{j,j})

        It keeps only the common factors, so the correlations of the assets come from their exposure to them; it needs
        at least one eigenvalue above the edge.

        The correlations of this matrix come only from the eigenvalues above the upper edge, so a pair's value is what
        the few common factors say about it and nothing from the noise part. The number of those eigenvalues, which the
        Random Matrix Statistics output reports as the signal count, is also the rank of the matrix: with fewer of them
        than assets, a calculation that needs the inverse of the matrix has none.

        The Targeted Shrinkage Covariance shrinks the part of the correlation matrix that random returns alone could
        produce towards its own diagonal, and leaves the signal part as it is (López de Prado, 2020).

        The formula for the Targeted Shrinkage Covariance starts from the eigenvalues $$lambda_k$$ and eigenvectors
        $$v_k$$ of the sample correlation matrix (with $$n - 1$$ in the denominator) and the upper edge $$lambda_plus$$ of
        the Marcenko-Pastur distribution, with $$sigma^2$$ the variance of the noise, fitted so that the Marcenko-Pastur
        density matches the eigenvalues:

        - lambda_plus = sigma^2 * (1 + sqrt(N / T))^2

        It splits the correlation matrix into the signal part $$C_s$$ of the K eigenvalues above the edge and the noise
        part $$C_n$$ of the rest:

        - C_s = sum(k=1..K, lambda_k * v_k * v_k')
        - C_n = sum(k=K+1..N, lambda_k * v_k * v_k')

        It keeps a share a of the noise part and replaces the rest by its diagonal, $$Diag(C_n)$$, then rescales to a unit
        diagonal with the sample standard deviations $$s_i$$:

        - G = C_s + a * C_n + (1 - a) * Diag(C_n)
        - Sigma_{i,j} = G_{i,j} * s_i * s_j / sqrt(G_{i,i} * G_{j,j})

        With $$a = 0$$ the noise keeps only its contribution to the variances, with $$a = 1$$ the estimate is the sample
        covariance itself.

        The Gerber Covariance replaces the correlation by the Gerber statistic, which counts only the periods in which
        returns move beyond a threshold (Gerber, Markowitz, Ernst, Miao, Javid and Sargen, 2022). Small moves, which
        are mostly noise, do not count, and neither does the size of large ones, so a few extreme returns do not
        dominate it.

        The formula for the Gerber Covariance starts from the indicators $$U_{t,i}$$ of an up move, a return $$r_{t,i}$$
        of at least c times the standard deviation $$s_i$$ (with $$n - 1$$ in the denominator), and $$D_{t,i}$$ of a down
        move, at most -c times it, with c the threshold, and counts per pair of assets the periods of concordant moves
        $$n_c$$, of discordant moves $$n_d$$ and of neither moving $$n_n$$:

        - n_c = sum(t=1..T, U_{t,i} * U_{t,j} + D_{t,i} * D_{t,j})
        - n_d = sum(t=1..T, U_{t,i} * D_{t,j} + D_{t,i} * U_{t,j})
        - n_n = sum(t=1..T, (1 - U_{t,i} - D_{t,i}) * (1 - U_{t,j} - D_{t,j}))

        The Gerber statistic $$g_{i,j}$$ takes the concordant minus the discordant moves over the periods in which at
        least one of the two moved (the default statistic), over those in which both moved (the original statistic),
        or, with $$H_{i,j} = n_c - n_d$$, over the square root of its diagonal (the matrix form):

        - g_{i,j} = (n_c - n_d) / (T - n_n)
        - g_{i,j} = (n_c - n_d) / (n_c + n_d)
        - g_{i,j} = H_{i,j} / sqrt(H_{i,i} * H_{j,j})

        The covariance scales it by the standard deviations:

        - Sigma_{i,j} = g_{i,j} * s_i * s_j

        Gerber et al. found that it leads to portfolios that did better out of sample than those of the sample
        covariance, as it is less affected by noise and outliers; the original statistic need not give a positive
        semidefinite matrix, which is then repaired by eigenvalue clipping.

        The Detoned Covariance removes the first principal components of the correlation matrix, the market, and
        rescales the rest to a unit diagonal (López de Prado, 2020). The market component makes all assets look alike;
        without it, the groups of assets that move together for other reasons stand out.

        The formula for the Detoned Covariance starts from the eigenvalues $$lambda_k$$ and eigenvectors $$v_k$$ of the
        sample correlation matrix C (with $$n - 1$$ in the denominator), largest first, and removes the first m of them:

        - G = C - sum(k=1..m, lambda_k * v_k * v_k')

        It rescales the result to a unit diagonal with the sample standard deviations $$s_i$$:

        - Sigma_{i,j} = G_{i,j} * s_i * s_j / sqrt(G_{i,i} * G_{j,j})

        The matrix has rank $$N - m$$, so it is singular: it suits clustering, as the detoned codependence, but an
        optimizer cannot invert it.

        The Factor Model Covariance is the covariance that a time series factor model implies: every return is a
        combination of a few factor returns plus a residual that is unrelated to the other assets (Fama and French,
        1993; Connor, 1995). A model with K factors needs far fewer numbers than the N (N + 1) / 2 of the sample
        covariance, so it is estimated more precisely when there are many assets.

        The formula for the Factor Model Covariance starts from the regression of the return $$r_{i,t}$$ of every asset on
        the factor returns $$f_{k,t}$$, with intercept $$a_i$$, loadings $$B_{i,k}$$ and residual $$e_{i,t}$$:

        - r_{i,t} = a_i + sum(k=1..K, B_{i,k} * f_{k,t}) + e_{i,t}

        The covariance combines the loadings B with the covariance matrix $$Sigma_f$$ of the factors and the diagonal
        matrix D of the residual variances, all with $$n - 1$$ in the denominator:

        - Sigma = B * Sigma_f * B' + D

        Two assets co-move only through their shared factor exposures, so the estimate is as good as the factors: a
        co-movement the factors miss, such as that of an industry, is left out.

        The Minimum Covariance Determinant (MCD) is the covariance of the half of the periods whose covariance matrix
        has the smallest determinant, the most tightly packed periods, reweighted for efficiency (Rousseeuw and Van
        Driessen, 1999). Crashes and data errors barely move it, as up to almost half the periods can be outliers.

        The formula for the Minimum Covariance Determinant starts from the number of periods h it keeps of the T
        periods of the N assets:

        - h = ceil((T + N + 1) / 2)

        The raw estimate, the average $$m_0$$ and the covariance $$Sigma_0$$ of the h periods with the smallest covariance
        determinant, made consistent at the normal distribution, gives every period its squared Mahalanobis distance,
        with $$y_t = r_t - m_0$$ the deviation of its returns:

        - d_t^2 = y_t' * Sigma_0^(-1) * y_t

        The periods with $$d_t^2$$ at most $$Q_N(0.975)$$, the 0.975 quantile of the chi-squared distribution with N
        degrees of freedom, are kept, and their covariance $$S_1$$ (divided by their number) is scaled by the consistency
        factor c of Croux and Haesbroeck (1999), with $$F_{N+2}$$ the chi-squared distribution function with $$N + 2$$
        degrees of freedom:

        - c = 0.975 / F_{N+2}(Q_N(0.975))
        - Sigma = c * S_1

        It shows the co-movement of ordinary periods; the periods it leaves out are those a stress test would look at.

        The j-LoGo Covariance is the inverse of a sparse precision matrix built on the Triangulated Maximally Filtered
        Graph (TMFG) of the correlations, a planar graph of 3 ($$N - 2$$) links that keeps the strongest co-movements
        (Massara, Di Matteo and Aste, 2017; Barfuss, Massara, Di Matteo and Aste, 2016). Every asset is linked only to
        its closest neighbours, so the matrix holds far fewer parameters than the sample covariance.

        The formula for the j-LoGo Covariance starts from the K four-asset cliques and the M three-asset separators of the
        TMFG built on the similarities $$(1 + rho_{i,j}) / 2$$ of the correlations $$rho_{i,j}$$, and adds the inverses of
        the sample covariances of the cliques and subtracts those of the separators, with $$Inv(S_c)$$ the inverse of the
        sample covariance of the assets of c placed at their rows and columns and zero elsewhere:

        - J = sum(c=1..K, Inv(S_c)) - sum(c=1..M, Inv(S_c))

        The covariance is its inverse:

        - Sigma = J^(-1)

        With four or fewer assets every pair is linked and it is the sample covariance. The precision matrix is zero
        for pairs that are not linked, so they co-move only through the assets between them.

        The precision matrix is what the estimate is built on: a zero in it, which this method forces for pairs without
        a link, means the two assets are unrelated once the rest are held fixed, while the covariance itself is
        generally dense and does not show those zeros. Because the links follow the strongest correlations, a small
        change in the sample can rewire the graph and move the pattern of zeros, so two estimates should be compared
        only when their graphs match.

        The Geodesic Shrinkage moves the sample covariance towards the identity matrix scaled by the average variance
        along the geodesic of the positive definite matrices, the shortest path between the two in their natural
        geometry, rather than along a straight line (Bhatia, 2007; Musolas, Smith and Marzouk, 2021).

        The formula for the Geodesic Shrinkage starts from the sample covariance S (with $$n - 1$$ in the denominator) of
        the N assets and the target F, the identity matrix I times the average variance $$nu$$:

        - nu = sum(i=1..N, S_{i,i}) / N
        - F = nu * I

        It takes the point at the share delta of the way along the geodesic, which keeps the eigenvectors $$v_k$$ of S and
        interpolates its eigenvalues $$lambda_k$$ geometrically:

        - Sigma = S^(1/2) * (S^(-1/2) * F * S^(-1/2))^delta * S^(1/2)
        - Sigma = sum(k=1..N, lambda_k^(1 - delta) * nu^delta * v_k * v_k')

        The smallest eigenvalues rise and the largest fall in proportion, so the matrix stays positive definite and
        better conditioned for every delta, where a straight-line shrinkage moves the eigenvalues by the same amount.

        The matrix keeps the eigenvectors of the sample covariance, so the directions of risk the history found stay in
        place and only their sizes move towards the average variance. Read a difference from the sample matrix as a
        change in those sizes rather than in the directions, and expect the variances and correlations to change as a
        consequence. The order of the directions by size is kept, so a direction that dominated the sample still
        dominates after the estimate, only less strongly.

        The Regime Adjusted Exponentially Weighted Covariance rescales an exponentially weighted covariance by a
        short-term volatility update: a multiplier that compares the risk the covariance predicted with the risk that
        followed, so the estimate catches up when volatility changes faster than the exponential average can follow
        (Paleologo, 2025).

        The formula for the Regime Adjusted Exponentially Weighted Covariance starts from the exponentially weighted
        covariance $$S_t$$ after t periods, with $$lambda$$ the decay of the half-life H in periods, the returns $$r_t$$
        taken around zero and the recursion started at zero, corrected for that start in $$P_t$$:

        - lambda = 2^(-1 / H)
        - S_t = lambda * S_{t-1} + (1 - lambda) * r_t * r_t'
        - P_t = S_t / (1 - lambda^t)

        Every period compares the absolute return of the inverse volatility portfolio $$w_t$$ with its predicted
        volatility, scaled so that it averages 1 when the risk is predicted well, with pi the circle constant:

        - z_t = abs(w_t' * r_t) / sqrt(w_t' * P_{t-1} * w_t) / sqrt(2 / pi)

        The multiplier $$phi$$, the exponential average of $$z_t$$ with half-life $$H / 2$$, kept between 0.7 and 1.6,
        scales the covariance after the last period T:

        - Sigma = phi^2 * P_T

        A $$phi$$ above 1 means recent returns were larger than predicted, and the estimate raises every variance and
        covariance by the same factor.

        The Denoised and Detoned Covariance first denoises the correlation matrix, replacing the eigenvalues that
        random returns alone could produce by their average, and then removes its first principal components, the
        market, in the order of López de Prado (2020, section 2.6).

        The formula for the Denoised and Detoned Covariance starts from the denoised correlation matrix $$C_d$$, the
        sample correlation matrix (with $$n - 1$$ in the denominator) with its eigenvalues below the Marcenko-Pastur upper
        edge averaged and rescaled to a unit diagonal, and its eigenvalues $$mu_k$$ and eigenvectors $$u_k$$, largest
        first, and removes the first m of them:

        - G = C_d - sum(k=1..m, mu_k * u_k * u_k')

        It rescales the result to a unit diagonal with the sample standard deviations $$s_i$$:

        - Sigma_{i,j} = G_{i,j} * s_i * s_j / sqrt(G_{i,i} * G_{j,j})

        It shows the structure beyond the market with the noise removed; like the Detoned Covariance, it is singular
        and suits clustering rather than optimization.

        The Nonparametric Eigenvalue-Regularized Covariance Matrix Estimator (NERCOME) takes the eigenvectors from one
        part of the periods and the variances along them from the other, so the eigenvalues are not fitted to the same
        noise as the eigenvectors (Abadir, Distaso and Žikeš, 2014; Lam, 2016). The sample covariance overstates its
        largest eigenvalues and understates its smallest because both come from the same periods.

        The formula for the Nonparametric Eigenvalue-Regularized Covariance Matrix Estimator splits the periods, in a
        random order, into a first part of m periods with sample covariance $$S_1$$ and eigenvectors $$P_1$$ and the rest
        with sample covariance $$S_2$$ (both with $$n - 1$$ in the denominator), and keeps the eigenvectors of the first
        part with the variances the second shows along them, with Diag the diagonal of a matrix:

        - Sigma_s = P_1 * Diag(P_1' * S_2 * P_1) * P_1'

        It averages that estimate over $$M = 50$$ random splits:

        - Sigma = sum(s=1..M, Sigma_s) / M

        The split m is the one of a few candidates whose estimates lie closest to the second parts' sample covariances
        (Lam, 2016). The estimate shrinks the extreme eigenvalues without a model or a target.

        A high variance along a direction means the second part of the periods moved that way, since the sizes come from
        periods that did not choose the directions, so the estimate is not inflated by the same noise that picked them.
        Compared with the sample covariance, its largest directions tend to come out smaller and its smallest larger,
        which is the correction the method is for. The output averages over many random splits of the history, so it
        reflects the whole history rather than one choice of split.

        The Constant Conditional Correlation GARCH Covariance forecasts the covariance of the next period from a
        GARCH(1, 1) volatility per asset and a constant correlation between their standardized returns (Bollerslev,
        1990). It follows the current level of volatility rather than its average over the history.

        The formula for the Constant Conditional Correlation GARCH Covariance starts from the GARCH(1, 1) forecast of the
        variance of every asset for the next period $$T + 1$$, with $$e_{i,T}$$ the last deviation of its return from its
        average and $$omega_i$$, $$alpha_i$$ and $$beta_i$$ its fitted parameters:

        - sigma_{i,T+1}^2 = omega_i + alpha_i * e_{i,T}^2 + beta_i * sigma_{i,T}^2

        The correlations $$R_{i,j}$$ are those of the standardized residuals $$z_{i,t}$$ over the history:

        - z_{i,t} = e_{i,t} / sigma_{i,t}
        - R_{i,j} = corr(z_i, z_j)

        The covariance combines the forecast volatilities with the constant correlations:

        - Sigma_{i,j} = sigma_{i,T+1} * sigma_{j,T+1} * R_{i,j}

        After a calm spell it is lower and after a turbulent one higher than the sample covariance; the correlations
        are held constant, so a change in correlation is not followed.

        The MM-Estimator is a robust covariance that stays reliable when almost half the periods are outliers while
        losing little efficiency for normal returns: an S-estimator of high breakdown followed by an M-step that
        raises its efficiency to 95% in its shape, the correlations and the ratios of the variances (Tatsuoka and
        Tyler, 2000; Salibián-Barrera, Van Aelst and Willems, 2006; Maronna, Martin, Yohai and Salibián-Barrera,
        2019).

        The formula for the MM-Estimator starts from Tukey's bisquare function rho of the Mahalanobis distance d with
        constant c, and the squared distance of every period for a location m and scatter V, with $$y_t = r_t - m$$:

        - rho(d) = 1 - (1 - (d / c)^2)^3 if d <= c
        - rho(d) = 1 if d > c
        - d_t^2 = y_t' * V^(-1) * y_t

        The S-step takes the scatter V with the smallest scale s that solves the equation below for the N assets and T
        periods, and the M-step then reweights the periods with the same function with a larger c at that scale:

        - mean(rho(d_t / sqrt(s))) = (1 - N / T) / 2

        Both steps are iteratively reweighted means and covariances, with weights that fall to zero for periods far
        from the bulk; the estimate describes the ordinary co-movement of the assets and ignores the periods that do
        not fit it.

        The Rocke S-Estimator is a robust covariance that keeps its robustness when there are many assets, where an
        S-estimator with the bisquare function of the MM-Estimator grows ever more efficient and ever less robust
        (Rocke, 1996): the translated biweight of Rocke (1996) only counts squared distances near their typical value
        (Maronna, Martin, Yohai and Salibián-Barrera, 2019).

        The formula for the Rocke S-Estimator starts from the width gamma of the translated biweight, with $$Q_N(0.995)$$
        the 0.995 quantile of the chi-squared distribution with N degrees of freedom:

        - gamma = min(Q_N(0.995) / N - 1, 1)

        The function rho weighs the squared distance x of a period, scaled so that its median matches that of the
        normal distribution, by how far it lies from 1, and is 0 below $$1 - gamma$$ and 1 above $$1 + gamma$$:

        - rho(x) = ((x - 1) / (4 * gamma)) * (3 - ((x - 1) / gamma)^2) + 1 / 2 if abs(x - 1) <= gamma

        The scatter with the smallest scale for that function is the estimate. It suits ten or more assets; with
        fewer, $$gamma$$ is 1 and many ordinary periods get low weights, so the MM-Estimator is the more efficient there.

        For more information, see the following papers:

        - Sample Covariance: Markowitz, H. (1952). "Portfolio Selection." The Journal of Finance, 7(1), 77-91.
        - Ledoit-Wolf Shrinkage, Fixed Shrinkage: Ledoit, O. and Wolf, M. (2004). "A Well-Conditioned Estimator for
          Large-Dimensional Covariance Matrices." Journal of Multivariate Analysis, 88(2), 365-411.
        - Ledoit-Wolf Constant Correlation Shrinkage: Ledoit, O. and Wolf, M. (2004). "Honey, I Shrunk the Sample
          Covariance Matrix." The Journal of Portfolio Management, 30(4), 110-119.
        - Ledoit-Wolf Single Factor Shrinkage: Ledoit, O. and Wolf, M. (2003). "Improved Estimation of the Covariance
          Matrix of Stock Returns with an Application to Portfolio Selection." Journal of Empirical Finance, 10(5),
          603-621.
        - Oracle Approximating Shrinkage: Chen, Y., Wiesel, A., Eldar, Y. C. and Hero, A. O. (2010). "Shrinkage
          Algorithms for MMSE Covariance Estimation." IEEE Transactions on Signal Processing, 58(10), 5016-5029.
        - Semicovariance: Estrada, J. (2008). "Mean-Semivariance Optimization: A Heuristic Approach." Journal of
          Applied Finance, 18(1), 57-72.
        - Semicovariance: Markowitz, H. (1959). "Portfolio Selection: Efficient Diversification of Investments." John
          Wiley & Sons, New York.
        - Exponentially Weighted Covariance: J.P. Morgan/Reuters (1996). "RiskMetrics Technical Document." 4th
          edition, New York.
        - Denoised Covariance: Laloux, L., Cizeau, P., Potters, M. and Bouchaud, J.-P. (2000). "Random Matrix Theory
          and Financial Correlations." International Journal of Theoretical and Applied Finance, 3(3), 391-397.
        - Denoised Covariance, Spectral Denoised Covariance, Targeted Shrinkage Covariance, Detoned Covariance,
          Denoised and Detoned Covariance: López de Prado, M. (2020). "Machine Learning for Asset Managers." Cambridge
          University Press, chapter 2.
        - Gerber Covariance: Gerber, S., Markowitz, H. M., Ernst, P. A., Miao, Y., Javid, B. and Sargen, P. (2022).
          "The Gerber Statistic: A Robust Co-Movement Measure for Portfolio Optimization." The Journal of Portfolio
          Management, 48(3), 87-102.
        - Factor Model Covariance: Fama, E. F. and French, K. R. (1993). "Common Risk Factors in the Returns on Stocks
          and Bonds." Journal of Financial Economics, 33(1), 3-56.
        - Factor Model Covariance: Connor, G. (1995). "The Three Types of Factor Models: A Comparison of Their
          Explanatory Power." Financial Analysts Journal, 51(3), 42-46.
        - Minimum Covariance Determinant: Rousseeuw, P. J. and Van Driessen, K. (1999). "A Fast Algorithm for the
          Minimum Covariance Determinant Estimator." Technometrics, 41(3), 212-223.
        - Minimum Covariance Determinant: Croux, C. and Haesbroeck, G. (1999). "Influence Function and Efficiency of
          the Minimum Covariance Determinant Scatter Matrix Estimator." Journal of Multivariate Analysis, 71(2),
          161-190.
        - j-LoGo Covariance: Massara, G. P., Di Matteo, T. and Aste, T. (2017). "Network Filtering for Big Data:
          Triangulated Maximally Filtered Graph." Journal of Complex Networks, 5(2), 161-178.
        - j-LoGo Covariance: Barfuss, W., Massara, G. P., Di Matteo, T. and Aste, T. (2016). "Parsimonious Modeling
          with Information Filtering Networks." Physical Review E, 94(6), 062306.
        - Geodesic Shrinkage: Bhatia, R. (2007). "Positive Definite Matrices." Princeton University Press.
        - Geodesic Shrinkage: Musolas, A., Smith, S. T. and Marzouk, Y. (2021). "Geodesically Parameterized Covariance
          Estimation." SIAM Journal on Matrix Analysis and Applications, 42(2), 528-556.
        - Regime Adjusted Exponentially Weighted Covariance: Paleologo, G. A. (2025). "The Elements of Quantitative
          Investing." Wiley Finance.
        - Nonparametric Eigenvalue-Regularized Covariance Matrix Estimator: Abadir, K. M., Distaso, W. and Žikeš, F.
          (2014). "Design-Free Estimation of Variance Matrices." Journal of Econometrics, 181(2), 165-180.
        - Nonparametric Eigenvalue-Regularized Covariance Matrix Estimator: Lam, C. (2016). "Nonparametric
          Eigenvalue-Regularized Precision or Covariance Matrix Estimator." The Annals of Statistics, 44(3), 928-953.
        - Constant Conditional Correlation GARCH Covariance: Bollerslev, T. (1990). "Modelling the Coherence in
          Short-Run Nominal Exchange Rates: A Multivariate Generalized ARCH Model." The Review of Economics and
          Statistics, 72(3), 498-505.
        - Rocke S-Estimator: Rocke, D. M. (1996). "Robustness Properties of S-Estimators of Multivariate Location and
          Shape in High Dimension." The Annals of Statistics, 24(3), 1327-1345.
        - MM-Estimator: Tatsuoka, K. S. and Tyler, D. E. (2000). "On the Uniqueness of S-Functionals and M-Functionals
          under Nonelliptical Distributions." The Annals of Statistics, 28(4), 1219-1243.
        - MM-Estimator: Salibián-Barrera, M., Van Aelst, S. and Willems, G. (2006). "Principal Components Analysis
          Based on Multivariate MM Estimators with Fast and Robust Bootstrap." Journal of the American Statistical
          Association, 101(475), 1198-1211.
        - MM-Estimator, Rocke S-Estimator: Maronna, R. A., Martin, R. D., Yohai, V. J. and Salibián-Barrera, M.
          (2019). "Robust Statistics: Theory and Methods (with R)." 2nd edition, Wiley.
        - MM-Estimator, Rocke S-Estimator: Peña, D. and Prieto, F. J. (2007). "Combining Random and Specific
          Directions for Outlier Detection and Robust Estimation in High-Dimensional Multivariate Data." Journal of
          Computational and Graphical Statistics, 16(1), 228-254.

        Also known as:
        - Sample Covariance: covariance matrix, empirical covariance, historical covariance
        - Ledoit-Wolf Shrinkage: Ledoit-Wolf covariance, shrinkage towards the identity
        - Ledoit-Wolf Constant Correlation Shrinkage: constant correlation model, Honey I Shrunk the Sample Covariance
          Matrix
        - Ledoit-Wolf Single Factor Shrinkage: single index shrinkage, market model shrinkage
        - Oracle Approximating Shrinkage: OAS, OAS covariance
        - Fixed Shrinkage: shrunk covariance, constant shrinkage
        - Semicovariance: downside covariance, semivariance matrix
        - Exponentially Weighted Covariance: EWMA covariance, RiskMetrics covariance, exponential covariance
        - Denoised Covariance: constant residual eigenvalue method, random matrix theory cleaning, RMT covariance
        - Spectral Denoised Covariance: eigenvalue clipping, spectral denoising
        - Targeted Shrinkage Covariance: targeted shrinkage denoising
        - Gerber Covariance: Gerber statistic, Gerber matrix
        - Detoned Covariance: detoned covariance matrix
        - Factor Model Covariance: factor covariance, factor risk model, Fama-French covariance
        - Minimum Covariance Determinant: MCD, FastMCD, robust covariance
        - j-LoGo Covariance: LoGo, TMFG covariance, sparse inverse covariance
        - Geodesic Shrinkage: geodesic covariance, Riemannian shrinkage
        - Regime Adjusted Exponentially Weighted Covariance: regime adjusted EWMA covariance, short-term volatility
          update, STVU
        - Denoised and Detoned Covariance: denoised detoned correlation
        - Nonparametric Eigenvalue-Regularized Covariance Matrix Estimator: NERCOME, split-sample covariance
        - Constant Conditional Correlation GARCH Covariance: CCC-GARCH, constant conditional correlation
        - MM-Estimator: MM covariance, robust MM-estimator
        - Rocke S-Estimator: Rocke estimator, translated biweight, S-estimator

        Referenced against:
        - scikit-learn, LedoitWolf (Ledoit-Wolf Shrinkage): https://scikit-learn.org/stable/modules/generated/sklearn.covariance.LedoitWolf.html
        - scikit-learn, OAS (Oracle Approximating Shrinkage): https://scikit-learn.org/stable/modules/generated/sklearn.covariance.OAS.html
        - PyPortfolioOpt, CovarianceShrinkage.shrunk_covariance (Fixed Shrinkage): https://pyportfolioopt.readthedocs.io/en/latest/RiskModels.html#pypfopt.risk_models.CovarianceShrinkage.shrunk_covariance
        - PyPortfolioOpt, semicovariance (Semicovariance): https://pyportfolioopt.readthedocs.io/en/latest/RiskModels.html#pypfopt.risk_models.semicovariance
        - PyPortfolioOpt, exp_cov (Exponentially Weighted Covariance): https://pyportfolioopt.readthedocs.io/en/latest/RiskModels.html#pypfopt.risk_models.exp_cov
        - skfolio, DenoiseCovariance (Denoised Covariance): https://skfolio.org/generated/skfolio.moments.DenoiseCovariance.html
        - Riskfolio-Lib, denoiseCov (Spectral Denoised Covariance, Targeted Shrinkage Covariance): https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/auxiliary.html#AuxFunctions.denoiseCov
        - skfolio, GerberCovariance (Gerber Covariance, statistics 1 and 2): https://skfolio.org/generated/skfolio.moments.GerberCovariance.html
        - Riskfolio-Lib, gerber_cov_stat0 (Gerber Covariance, statistic 0): https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/auxiliary.html#GerberStatistic.gerber_cov_stat0
        - skfolio, DetoneCovariance (Detoned Covariance): https://skfolio.org/generated/skfolio.moments.DetoneCovariance.html
        - Riskfolio-Lib, risk_factors (Factor Model Covariance): https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/parameters.html#ParamsEstimation.risk_factors
        - Riskfolio-Lib, loadings_matrix (Factor Model Covariance, backward selection, every factor kept): https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/parameters.html#ParamsEstimation.loadings_matrix
        - scikit-learn, MinCovDet (Minimum Covariance Determinant): https://scikit-learn.org/stable/modules/generated/sklearn.covariance.MinCovDet.html
        - Riskfolio-Lib, covar_matrix (j-LoGo Covariance): https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/parameters.html#ParamsEstimation.covar_matrix
        - skfolio, GeodesicShrinkageCovariance (Geodesic Shrinkage): https://skfolio.org/generated/skfolio.moments.GeodesicShrinkageCovariance.html
        - skfolio, RegimeAdjustedEWCovariance (Regime Adjusted Exponentially Weighted Covariance, its defaults): https://skfolio.org/generated/skfolio.moments.RegimeAdjustedEWCovariance.html

        Shares similar logic:
        - PyPortfolioOpt, CovarianceShrinkage.ledoit_wolf (Ledoit-Wolf Shrinkage, Ledoit-Wolf Constant Correlation Shrinkage, Ledoit-Wolf Single Factor Shrinkage): https://pyportfolioopt.readthedocs.io/en/latest/RiskModels.html#pypfopt.risk_models.CovarianceShrinkage.ledoit_wolf
        - PyPortfolioOpt, CovarianceShrinkage.oracle_approximating (Oracle Approximating Shrinkage): https://pyportfolioopt.readthedocs.io/en/latest/RiskModels.html#pypfopt.risk_models.CovarianceShrinkage.oracle_approximating
        - scikit-learn, ShrunkCovariance (Fixed Shrinkage): https://scikit-learn.org/stable/modules/generated/sklearn.covariance.ShrunkCovariance.html
        - skfolio, ShrunkCovariance (Fixed Shrinkage): https://skfolio.org/generated/skfolio.moments.ShrunkCovariance.html
        - Riskfolio-Lib, covar_matrix (Fixed Shrinkage): https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/parameters.html#ParamsEstimation.covar_matrix
        - RiskLabAI, denoise_cov (Denoised Covariance): https://github.com/RiskLabAI/RiskLabAI.py/blob/v3.2.0/src/RiskLabAI/data/denoise/denoising.py#L376
        - Riskfolio-Lib, gerber_cov_stat1 (Gerber Covariance, statistic 1): https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/auxiliary.html#GerberStatistic.gerber_cov_stat1
        - Riskfolio-Lib, gerber_cov_stat2 (Gerber Covariance, statistic 2): https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/auxiliary.html#GerberStatistic.gerber_cov_stat2
        - skfolio, FactorModel (Factor Model Covariance): https://skfolio.org/generated/skfolio.prior.FactorModel.html
        - RiskLabAI, nercome_denoised_covariance (Nonparametric Eigenvalue-Regularized Covariance Matrix Estimator): https://github.com/RiskLabAI/RiskLabAI.py/blob/v3.2.0/src/RiskLabAI/data/denoise/nercome.py#L54
        - PortfolioAnalytics (R), CCCgarch.MM (Constant Conditional Correlation GARCH Covariance): https://github.com/cran/PortfolioAnalytics/blob/2.1.2/R/moment.functions.R#L22
        - PortfolioAnalytics (R), custom.covRob.MM (MM-Estimator): https://github.com/cran/PortfolioAnalytics/blob/2.1.2/R/custom.covRob.R#L29
        - PortfolioAnalytics (R), custom.covRob.Rocke (Rocke S-Estimator): https://github.com/cran/PortfolioAnalytics/blob/2.1.2/R/custom.covRob.R#L57

        Args:
            method (str, optional): The estimator. Options are: "sample" (Sample Covariance, ddof=1), "ledoit_wolf"
                (Ledoit-Wolf Shrinkage, towards the scaled identity, Ledoit and Wolf, 2004),
                "ledoit_wolf_constant_correlation" (Ledoit-Wolf Constant Correlation Shrinkage, towards the average
                correlation, Ledoit and Wolf, 2004), "ledoit_wolf_single_factor" (Ledoit-Wolf Single Factor
                Shrinkage, towards the covariance that the benchmark as a single factor implies, Ledoit and Wolf,
                2003), "oas" (Oracle Approximating Shrinkage, Chen et al., 2010), "shrunk" (Fixed Shrinkage, 10%
                towards the scaled identity by default), "semicovariance" (Semicovariance, the co-movement below a
                zero return, Estrada, 2008), "exponential" (Exponentially Weighted Covariance, recent periods weigh
                most, RiskMetrics), "denoised" (Denoised Covariance, the eigenvalues of the correlation matrix that
                random returns could produce averaged, Laloux et al., 2000), "denoised_spectral" (Spectral Denoised
                Covariance, those eigenvalues set to zero), "denoised_shrink" (Targeted Shrinkage Covariance, the
                noise correlations shrunk towards their diagonal, López de Prado, 2020), "gerber" (Gerber Covariance,
                co-movements beyond half a standard deviation, Gerber et al., 2022), "detoned" (Detoned Covariance,
                the correlation without its first principal components, López de Prado, 2020), "factor" (Factor
                Model Covariance, the covariance a time series factor model implies, Connor, 1995),
                "minimum_covariance_determinant" (Minimum Covariance Determinant, the reweighted covariance of the
                half of the periods with the smallest covariance determinant, robust to outliers, Rousseeuw and Van
                Driessen, 1999), "jlogo" (j-LoGo Covariance, the sparse inverse covariance on the TMFG planar graph
                of the correlations, Barfuss et al., 2016), "geodesic" (Geodesic Shrinkage, 10% towards the scaled
                identity along the geodesic of the positive definite matrices by default, Bhatia, 2007),
                "regime_adjusted_ew" (Regime Adjusted Exponentially Weighted Covariance, a half-life of 40 periods
                by default, rescaled by the recent realized against predicted risk, Paleologo, 2025),
                "denoised_detoned" (Denoised and Detoned Covariance, the denoised correlation with its first
                principal components removed, López de Prado, 2020), "nercome" (Nonparametric Eigenvalue-Regularized
                Covariance Matrix Estimator, eigenvectors from one part of the periods and the variances along them
                from the other, Lam, 2016), "ccc_garch" (Constant Conditional Correlation GARCH Covariance, the
                next-period covariance of GARCH volatilities with constant correlations, Bollerslev, 1990), "mm"
                (MM-Estimator, robust, Maronna et al., 2019), "rocke" (Rocke S-Estimator, robust, Maronna et al.,
                2019). Defaults to "sample".
            period (str, optional): The frequency of the returns. Options are: "daily" (daily returns), "weekly"
                (weekly returns), "monthly" (monthly returns), "quarterly" (quarterly returns), "yearly" (yearly
                returns). Defaults to "daily".
            span (int, optional): The span in periods of the exponentially weighted estimate. Defaults to 180.
            shrinkage (float, optional): The fixed intensity δ of the fixed and geodesic shrinkage, between 0 and 1.
                Defaults to 0.1 (PyPortfolioOpt defaults to 0.2 for the fixed shrinkage).
            gerber_threshold (float, optional): The threshold of the Gerber estimate in standard deviations, between
                0 and 1. Defaults to 0.5.
            gerber_statistic (int, optional): The Gerber statistic. Options are: 0 (the original statistic), 1 (the
                positive semidefinite variant), 2 (the matrix form). Defaults to 1.
            denoise_alpha (float, optional): The share α of the noise correlations the targeted shrinkage keeps,
                between 0 and 1. Defaults to 0.
            components (int, optional): The number of principal components the detoned estimates remove. Defaults to
                1.
            factor_selection (str, optional): How the factor estimate takes the loadings. Options are: "ols" (every
                factor), "forward" (stepwise by the p-values, 0.05), "backward" (stepwise by the p-values, 0.05),
                "pcr" (principal components regression keeping 95% of the variance). Defaults to "ols".
            factors (pd.DataFrame | None, optional): The factor returns of the factor estimate, one column per
                factor, at the frequency of the period. Defaults to None, the Fama and French five factors of the
                region.
            region (str, optional): The region of the Fama and French factors. Options are: "United States",
                "Developed", "Developed ex US", "Europe", "Japan", "Asia Pacific ex Japan", "North America".
                Defaults to "United States".
            half_life (float, optional): The half-life in periods of the exponential weights of the regime adjusted
                estimate. Defaults to 40, skfolio's default as well.
            seed (int | None, optional): The seed of the random subsets of the Minimum Covariance Determinant, which
                also starts the MM and Rocke estimators, and of the random splits of NERCOME (numpy's default
                generator), so the same returns give the same estimate. Defaults to 0.
            correlation (bool, optional): Whether to return the correlation matrix of
                the estimate instead. Defaults to False.
            include_benchmark (bool, optional): Whether to include the benchmark as an
                asset. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The annualized covariance matrix (the covariance per period
            times the number of periods in a year), or the correlation matrix, from the
            periods in which every asset has a return.

        Notes:
        - The three Ledoit-Wolf estimators and the Oracle Approximating Shrinkage shrink the sample covariance divided by
          T, as in their papers; the fixed and geodesic shrinkage start from the one with $$n - 1$$ in the denominator.
        - The variance of the noise of the denoised estimates is the one whose Marčenko-Pastur density is closest to
          a Gaussian kernel density of the eigenvalues (bandwidth 0.01) at 1,000 points between the edges, found
          for a variance between 0.00001 and 0.99999 from 0.5 (López de Prado, 2020, section 2.4).
        - The factor estimate takes its loadings from OLS on every factor, a stepwise selection or a principal
          components regression (see `get_factor_loadings`), on the periods both the assets and the factors have.
        - The Minimum Covariance Determinant finds its periods with the C-steps of FAST-MCD from random subsets
          drawn with the seed.
        - NERCOME chooses the size of the first part from 2√T, 0.2T, 0.4T, 0.6T, 0.8T, T - 2.5√T and T - 1.5√T
          by the smallest squared Frobenius distance between the average estimate and the second parts' sample
          covariances (Lam, 2016, section 4), and draws its splits with the seed.
        - The Gerber thresholds and D use standard deviations with $$n - 1$$ in the denominator, where skfolio
          and Riskfolio-Lib divide by n; their result equals this one with the threshold
          multiplied by √(T / (T - 1)) and the covariance by T / (T - 1).
        - The fixed shrinkage shrinks the sample covariance with $$n - 1$$ in the denominator (as PyPortfolioOpt);
          skfolio, scikit-learn and Riskfolio-Lib shrink the one divided by T.
        - The Minimum Covariance Determinant divides by the number of periods kept (with n in the denominator),
          as in scikit-learn, since the consistency factors assume it. Its random subsets
          differ from scikit-learn's, so the two can end in different local minima of the
          determinant, a few percent apart on small samples. PyPortfolioOpt's
          `min_cov_determinant` returns the raw estimate (scikit-learn's `fast_mcd`), without
          the consistency factor and the reweighting.
        - The regime adjusted estimate takes the returns around zero, as skfolio does by
          default, and uses the whole history, where the exponential estimate takes a span of
          180 periods.
        - NERCOME estimates the covariance itself, as Lam (2016) does; RiskLabAI's
          `nercome_denoised_covariance` splits at 2T / 3 and estimates the correlation of the
          standardized returns, so its variances are the sample ones.
        - CCC-GARCH fits every GARCH(1, 1) by Gaussian likelihood from the arch package's
          backcast (see `get_garch`); PortfolioAnalytics' CCCgarch.MM uses fGarch and a
          constant volatility for an asset whose α is below 0.01. A GARCH fit takes a few
          seconds per asset on daily returns.
        - The MM and Rocke estimators start from the minimum covariance determinant (with the
          seed) and from the sample covariance and keep the smaller S scale; RobStatTM's
          covRobMM and covRobRocke, which PortfolioAnalytics calls, start from the
          kurtosis-based estimate of Peña and Prieto (2007), so on small samples the two can end
          in different local minima. Rocke's estimator suits ten or more assets; with fewer, γ =
          1 and its weights are low for many ordinary periods, so the MM-estimator is the more
          efficient there (Maronna et al., 2019).
        - The parameters of every estimator can be set, and the estimate can be shown as a correlation matrix.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "JNJ", "XOM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.portfolio.get_covariance_estimate(method="gerber")
        ```

        Which returns:

        |      |   AAPL |   MSFT |    JNJ |    XOM |
        |:-----|-------:|-------:|-------:|-------:|
        | AAPL | 0.0776 | 0.0288 | 0.0044 | 0.0054 |
        | MSFT | 0.0288 | 0.0661 | 0.0021 | 0.0015 |
        | JNJ  | 0.0044 | 0.0021 | 0.028  | 0.0041 |
        | XOM  | 0.0054 | 0.0015 | 0.0041 | 0.073  |
        """
        # Checked whichever method is chosen, as only the factor estimate uses it.
        check_option(
            "factor_selection", factor_selection, estimation_model.FACTOR_SELECTIONS
        )
        returns = self._get_returns(period, include_benchmark)
        if method == "detoned":
            matrix = estimation_model.get_detoned_covariance(returns, components)
        elif method == "denoised_detoned":
            matrix = estimation_model.get_detoned_covariance(
                returns,
                components,
                optimization_model.get_denoised_covariance(returns)[0],
            )
        elif method == "factor":
            returns, factor_returns = self._align_factors(
                returns, self._get_factor_returns(period, factors, region)
            )
            matrix = estimation_model.get_factor_model(
                returns,
                factor_returns,
                estimation_model.get_factor_loadings(
                    returns, factor_returns, factor_selection
                ),
            )[1]
        else:
            matrix = optimization_model.get_covariance_matrix(
                returns,
                method,
                span,
                self._get_benchmark_returns(period, returns.index),
                shrinkage,
                gerber_threshold,
                gerber_statistic,
                denoise_alpha,
                half_life=half_life,
                seed=seed,
            )
        if correlation:
            volatility = np.sqrt(np.diag(matrix.to_numpy()))
            return self._round(matrix / np.outer(volatility, volatility), rounding)
        return self._round(
            matrix * self._get_periods_per_year(period, returns.index), rounding
        )

    @handle_errors
    def get_random_matrix_statistics(
        self,
        output: str = "summary",
        period: str = "daily",
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Fit the Marčenko-Pastur distribution to the eigenvalues of the correlation matrix of the
        assets, to see how much of it random returns alone could produce.

        Random matrix theory tells how much structure a correlation matrix would show if the returns were unrelated.
        The eigenvalues of the correlation matrix of T periods of N unrelated returns fall between the lower and the
        upper edge of the Marčenko-Pastur distribution. An eigenvalue above the upper edge is signal (the market,
        sectors, styles), the ones below it are indistinguishable from noise and are what the denoised covariance
        estimators average, remove or shrink (López de Prado, 2020, chapter 2).

        The formula for the Marčenko-Pastur fit is as follows:

        - f(lambda) = q / (2 * pi * sigma^2 * lambda) * sqrt((lambda_plus - lambda) * (lambda - lambda_minus))
        - lambda_plus = sigma^2 * (1 + sqrt(1 / q))^2
        - lambda_minus = sigma^2 * (1 - sqrt(1 / q))^2
        - Fit Error = sum(j=1..1000, (f(x_j) - k(x_j))^2)

        Where $$q = T / N$$, $$x_j$$ are the 1,000 points between $$lambda_minus$$ and $$lambda_plus$$ and k is a Gaussian
        kernel density of the eigenvalues. The density holds between the edges $$lambda_minus$$ and $$lambda_plus$$. The
        noise variance $$sigma^2$$ minimizes the Fit Error (López de Prado, 2020, section 2.4), and the signal eigenvalues
        are those above $$lambda_plus$$.

        Read the Upper Edge as the largest eigenvalue that unrelated returns would reach for this number of periods and
        assets, and count the Signal Eigenvalues as the factors that stand clearly above it. The Signal Share is the
        part of the total variance those factors carry, so a high share with few signal eigenvalues means a handful of
        common factors drives the correlation. The fit is a rough guide with a handful of assets, where too few
        eigenvalues pin the density down, so the count only means much for a larger universe.

        For more information, see the following sources:

        - Marčenko, V. A. and Pastur, L. A. (1967). "Distribution of Eigenvalues for Some
          Sets of Random Matrices." Mathematics of the USSR-Sbornik, 1(4), 457-483.
        - Laloux, L., Cizeau, P., Potters, M. and Bouchaud, J.-P. (2000). "Random Matrix
          Theory and Financial Correlations." International Journal of Theoretical and
          Applied Finance, 3(3), 391-397.
        - López de Prado, M. (2020). "Machine Learning for Asset Managers." Cambridge
          University Press, chapter 2.

        Also known as: Marchenko-Pastur fit, Marcenko-Pastur fit.

        Shares similar logic:
        - RiskLabAI, find_max_eval: https://github.com/RiskLabAI/RiskLabAI.py/blob/v3.2.0/src/RiskLabAI/data/denoise/denoising.py#L138
        - RiskLabAI, marcenko_pastur_pdf: https://github.com/RiskLabAI/RiskLabAI.py/blob/v3.2.0/src/RiskLabAI/data/denoise/denoising.py#L26

        Args:
            output (str, optional): Options are: "summary" (one row: the Periods, Assets, Noise Variance σ², Lower
                Edge λ-, Upper Edge λ+, Largest Eigenvalue, the number of Signal Eigenvalues and their Signal Share
                of the trace N), "eigenvalues" (every eigenvalue from the largest, its Explained Variance λ / N and
                whether it is Signal). Defaults to "summary".
            period (str, optional): The frequency of the returns. Options are: "daily" (daily returns), "weekly"
                (weekly returns), "monthly" (monthly returns), "quarterly" (quarterly returns), "yearly" (yearly
                returns). Defaults to "daily".
            include_benchmark (bool, optional): Whether to include the benchmark as an
                asset. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The summary of the fit or the table of eigenvalues, from the
            periods in which every asset has a return.

        Notes:
        - The fit is the one the denoised covariance estimators use. RiskLabAI's `find_max_eval`
          fits the same density with scikit-learn's KernelDensity at as many points as there are
          eigenvalues rather than the book's 1,000, which moves σ² by a few percent for 30
          assets. With few assets the eigenvalues are too few to pin the density down, so σ² is
          a rough guide there; the distribution describes many assets.
        - The kernel density uses a bandwidth of 0.01, and the noise variance is searched from 0.5 between 0.00001
          and 0.99999.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "JNJ", "XOM", "JPM", "PG", "KO", "NVDA"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.portfolio.get_random_matrix_statistics(output="eigenvalues")
        ```

        Which returns:

        |              |   Eigenvalue |   Explained Variance | Signal   |
        |:-------------|-------------:|---------------------:|:---------|
        | Eigenvalue 1 |       2.8514 |               0.3564 | True     |
        | Eigenvalue 2 |       1.7917 |               0.224  | True     |
        | Eigenvalue 3 |       1.0929 |               0.1366 | False    |
        | Eigenvalue 4 |       0.6159 |               0.077  | False    |
        | Eigenvalue 5 |       0.5604 |               0.0701 | False    |
        | Eigenvalue 6 |       0.4081 |               0.051  | False    |
        | Eigenvalue 7 |       0.3617 |               0.0452 | False    |
        | Eigenvalue 8 |       0.3178 |               0.0397 | False    |
        """
        outputs = ("summary", "eigenvalues")
        check_option("output", output, outputs)
        returns = self._get_returns(period, include_benchmark)
        periods, assets = returns.shape
        eigenvalues = np.linalg.eigvalsh(returns.corr().to_numpy())[::-1]
        variance, lower, upper = optimization_model.get_marcenko_pastur_fit(
            eigenvalues, periods / assets
        )
        signal = eigenvalues > upper
        if output == "eigenvalues":
            table = pd.DataFrame(
                {
                    "Eigenvalue": eigenvalues,
                    "Explained Variance": eigenvalues / assets,
                    "Signal": signal,
                },
                index=[f"Eigenvalue {number}" for number in range(1, assets + 1)],
            )
        else:
            table = pd.DataFrame(
                {
                    "Periods": periods,
                    "Assets": assets,
                    "Noise Variance": variance,
                    "Lower Edge": lower,
                    "Upper Edge": upper,
                    "Largest Eigenvalue": eigenvalues[0],
                    "Signal Eigenvalues": int(signal.sum()),
                    "Signal Share": float(eigenvalues[signal].sum() / assets),
                },
                index=["Marčenko-Pastur"],
            )
        return self._round(table, rounding)

    @handle_errors
    def get_codependence_matrix(
        self,
        method: Literal[
            "pearson",
            "spearman",
            "kendall",
            "gerber",
            "detoned",
            "distance",
            "mutual_information",
            "lower_tail",
            "absolute_angular",
            "squared_angular",
            "gnpr",
        ] = "pearson",
        period: str = "daily",
        covariance: str = "sample",
        distance: bool = False,
        gerber_threshold: float = 0.5,
        gerber_statistic: int = 1,
        components: int = 1,
        bins: str | int = "freedman",
        alpha: float = 0.05,
        gnpr_theta: float = 0.5,
        gnpr_bandwidth: float = 0.01,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate how much every pair of assets moves together.

        Codependence measures how much two assets move together. Hierarchical portfolio construction (HRP, HERC, NCO)
        groups the assets by their codependence and spreads the capital across the groups, so the codependence decides
        which assets end up together. The Pearson correlation captures only linear co-movement on average; the other
        codependences capture co-movement in ranks, in large moves only, in any form of dependence or in crashes. Each
        comes with a distance, zero for assets that move as one, that the clustering works on (Mantegna, 1999).

        The Pearson Correlation is the linear correlation of two assets from the covariance estimate, so a shrinkage
        or denoised covariance estimator also shapes the clusters.

        The formula for the Pearson Correlation and its distance $$d_{i,j}$$ (Mantegna, 1999) is as follows:

        - rho_{i,j} = Sigma_{i,j} / sqrt(Sigma_{i,i} * Sigma_{j,j})
        - d_{i,j} = sqrt((1 - rho_{i,j}) / 2)

        Where Sigma is the covariance estimate. The distance runs from 0 for perfectly correlated assets to 1 for
        perfectly opposite ones and is a metric, so it suits hierarchical clustering. A few extreme periods can drive
        it, and it misses co-movement that is not linear.

        The Spearman Rank Correlation is the Pearson correlation of the ranks of the returns (Spearman, 1904): it
        captures any co-movement in which one asset rises when the other does, linear or not, and the size of an
        extreme return does not matter beyond its rank.

        The formula for the Spearman Rank Correlation is the correlation of the ranks $$R_{i,t}$$ of the returns of the
        two assets over the T periods, which without ties equals the form with the differences of the ranks; the
        distance $$d_{i,j}$$ is the correlation distance:

        - rho_{i,j} = corr(R_i, R_j)
        - rho_{i,j} = 1 - 6 * sum(t=1..T, (R_{i,t} - R_{j,t})^2) / (T * (T^2 - 1))
        - d_{i,j} = sqrt((1 - rho_{i,j}) / 2)

        It lies between -1 and 1 like the Pearson Correlation, and the two differ most when a few large returns
        dominate the latter.

        The Kendall Rank Correlation counts the pairs of periods in which two assets move in the same order
        (concordant) against those in which they move in opposite orders (discordant), the tau-b of Kendall (1938),
        corrected for ties.

        The formula for the Kendall Rank Correlation starts from the number $$n_0$$ of pairs of the T periods, with
        $$n_c$$ the concordant and $$n_d$$ the discordant pairs and $$n_1$$ and $$n_2$$ the pairs tied in the first and
        second asset; the distance $$d_{i,j}$$ is the correlation distance:

        - n_0 = T * (T - 1) / 2
        - tau_{i,j} = (n_c - n_d) / sqrt((n_0 - n_1) * (n_0 - n_2))
        - d_{i,j} = sqrt((1 - tau_{i,j}) / 2)

        It reads as the probability of concordance minus that of discordance, so it tends to lie closer to zero than
        the Spearman Rank Correlation for the same returns, and an outlier changes it less than it changes the Pearson
        Correlation.

        The Gerber Statistic counts only the periods in which returns move beyond a threshold, as concordant when both
        move in the same direction and discordant when they move in opposite ones (Gerber, Markowitz, Ernst, Miao,
        Javid and Sargen, 2022). Small moves, which are mostly noise, do not count, and neither does the size of large
        ones.

        The formula for the Gerber Statistic starts from the indicators $$U_{t,i}$$ of an up move, a return of at least c
        times the standard deviation $$s_i$$ of asset i (with $$n - 1$$ in the denominator), and $$D_{t,i}$$ of a down
        move, at most -c times it, with c the threshold, and counts per pair the concordant moves $$n_c$$, the discordant
        moves $$n_d$$ and the periods $$n_n$$ in which neither moved:

        - n_c = sum(t=1..T, U_{t,i} * U_{t,j} + D_{t,i} * D_{t,j})
        - n_d = sum(t=1..T, U_{t,i} * D_{t,j} + D_{t,i} * U_{t,j})
        - n_n = sum(t=1..T, (1 - U_{t,i} - D_{t,i}) * (1 - U_{t,j} - D_{t,j}))

        The statistic $$g_{i,j}$$ takes the concordant minus the discordant moves over the periods in which at least one
        of the two moved (the default statistic), over those in which both moved (the original statistic), or, with
        $$H_{i,j} = n_c - n_d$$, over the square root of its diagonal (the matrix form); the distance $$d_{i,j}$$ is the
        correlation distance:

        - g_{i,j} = (n_c - n_d) / (T - n_n)
        - g_{i,j} = (n_c - n_d) / (n_c + n_d)
        - g_{i,j} = H_{i,j} / sqrt(H_{i,i} * H_{j,j})
        - d_{i,j} = sqrt((1 - g_{i,j}) / 2)

        A high statistic means the assets make their large moves together; it is robust to outliers and ignores the
        noise of quiet periods.

        The Detoned Correlation is the correlation matrix without its first principal components, the market, rescaled
        to a unit diagonal (López de Prado, 2020). The market component makes all assets look alike; without it, the
        clusters of assets that move together for other reasons stand out.

        The formula for the Detoned Correlation starts from the eigenvalues $$lambda_k$$ and eigenvectors $$v_k$$ of the
        sample correlation matrix C (with $$n - 1$$ in the denominator), largest first, removes the first m of them and
        rescales the result G to a unit diagonal; the distance $$d_{i,j}$$ is the correlation distance:

        - G = C - sum(k=1..m, lambda_k * v_k * v_k')
        - rho_{i,j} = G_{i,j} / sqrt(G_{i,i} * G_{j,j})
        - d_{i,j} = sqrt((1 - rho_{i,j}) / 2)

        Assets with a high detoned correlation share something beyond the market, such as an industry or a style; many
        detoned correlations are negative, as the market no longer lifts them all.

        The Distance Correlation measures how much two assets depend on each other, linearly or not: it is zero only
        when their returns are independent (Székely, Rizzo and Bakirov, 2007), so it also captures the co-movement the
        Pearson Correlation misses.

        The formula for the Distance Correlation starts from the doubly centred distances $$A_{s,t}$$ between the returns
        of one asset in the periods s and t, the distances $$a_{s,t} = abs(x_s - x_t)$$ minus their row and column
        averages plus their overall average, and $$B_{s,t}$$ for the other asset:

        - V_{x,y} = sum(s=1..T, sum(t=1..T, A_{s,t} * B_{s,t})) / T^2

        The distance correlation $$R_{x,y}$$ scales the squared distance covariance $$V_{x,y}$$ by those of each asset
        with itself, and the distance $$d_{x,y}$$ follows from it:

        - R_{x,y} = sqrt(V_{x,y} / sqrt(V_{x,x} * V_{y,y}))
        - d_{x,y} = sqrt(1 - R_{x,y})

        It lies between 0 and 1 and does not show the direction of the dependence: assets that move against each other
        also count as dependent.

        The Mutual Information measures how much knowing the return of one asset tells about the return of the other,
        from histograms of their returns, linear or not; its distance is the variation of information, the information
        the two do not share (Meilă, 2007; López de Prado, 2020).

        The formula for the Mutual Information starts from the entropy H of each asset and the mutual information I of
        a pair, with $$p_{a,b}$$ the share of the periods in bin a of X and bin b of Y of the joint histogram of A by B
        bins and $$p_a$$, $$p_b$$ its margins:

        - H(X) = -sum(a=1..A, p_a * ln(p_a))
        - I(X, Y) = sum(a=1..A, sum(b=1..B, p_{a,b} * ln(p_{a,b} / (p_a * p_b))))

        The codependence normalizes the mutual information by the smaller entropy, and the distance d is the variation
        of information over the joint entropy $$H(X, Y)$$:

        - Normalized I(X, Y) = I(X, Y) / min(H(X), H(Y))
        - H(X, Y) = H(X) + H(Y) - I(X, Y)
        - d = (H(X) + H(Y) - 2 * I(X, Y)) / H(X, Y)

        The normalized mutual information lies between 0 (independent) and 1, and the distance between 0 (identical)
        and 1 (independent). It depends on the number of bins, and with few periods per bin it overstates the
        dependence.

        The Lower Tail Dependence measures how often two assets fall into their lowest returns together: the share of
        the periods in which one asset fell into its lowest $$alpha$$ share of returns in which the other did too
        (Embrechts, McNeil and Straumann, 2002). It shows whether assets crash together, which the correlation, an
        average over all periods, does not.

        The formula for the Lower Tail Dependence starts from the indicators $$L_{i,t}$$ of a return of asset i at or
        below its alpha quantile in period t, with $$alpha$$ the tail probability, and takes the share of the tail periods
        of asset i in which asset j is in its tail too, with the distance $$d_{i,j}$$ its negative logarithm:

        - lambda_{i,j} = sum(t=1..T, L_{i,t} * L_{j,t}) / sum(t=1..T, L_{i,t})
        - d_{i,j} = -ln(lambda_{i,j})

        A value of 1 means the two always crash together, 0 that they never share a tail period; with a tail of a few
        periods the estimate moves in large steps.

        The Absolute Angular Codependence treats a negative correlation as just as close as a positive one of the same
        size: the absolute value of the Pearson correlation of the covariance estimate (López de Prado, 2020, chapter 3).

        The formula for the Absolute Angular Codependence and its distance $$d_{i,j}$$ is as follows:

        - c_{i,j} = abs(rho_{i,j})
        - d_{i,j} = sqrt(1 - abs(rho_{i,j}))

        Where $$rho_{i,j}$$ is the Pearson correlation of the covariance estimate. Assets that move strongly against each
        other end up close together, as hedges of one another, so a cluster can hold both sides of a hedge.

        A pair that is close in this distance but far apart in the Pearson Correlation is a pair that moves against each
        other, since the distance ignores the sign. The distance is zero only where the absolute correlation is one, so
        it measures how strongly two assets are linked regardless of direction and does not say which way they move.

        The Squared Angular Codependence is the squared Pearson correlation of the covariance estimate, the share of
        the variance of one asset that the other explains, the same construction as the Absolute Angular Codependence
        on the squared correlation (López de Prado, 2020, chapter 3).

        The formula for the Squared Angular Codependence and its distance $$d_{i,j}$$ is as follows:

        - c_{i,j} = rho_{i,j}^2
        - d_{i,j} = sqrt(1 - rho_{i,j}^2)

        Where $$rho_{i,j}$$ is the Pearson correlation of the covariance estimate. Like the Absolute Angular Codependence
        it puts strongly negatively correlated assets close together, and it pushes weakly correlated assets further
        apart.

        A higher Squared Angular Codependence means one asset explains more of the other's variance, so the pair
        sits closer together. The sign is lost, so a hedge and a near copy look alike; compare with the Pearson
        Correlation to tell which it is.

        The Generic Non-Parametric Representation Codependence (GNPR) combines how two assets move together, from the
        ranks of their returns, with how much their return distributions differ (Marti, Andler, Nielsen and Donnat,
        2016). Two assets are close when they move together and their returns are distributed alike.

        The formula for the Generic Non-Parametric Representation Codependence starts from the rank distance $$d_1^2$$ of
        the ranks $$R_{i,t}$$ of the returns over the T periods, equal to $$(1 - rho_S) / 2$$ with $$rho_S$$ the Spearman
        correlation when there are no ties, and the squared Hellinger distance $$d_0^2$$ between the histograms
        $$g_{i,b}$$ of the returns of the two assets over their bins b:

        - d_1^2 = 3 * sum(t=1..T, (R_{i,t} - R_{j,t})^2) / (T * (T^2 - 1))
        - d_0^2 = sum(b=1..B, (sqrt(g_{i,b}) - sqrt(g_{j,b}))^2) / 2

        The squared distance $$d^2$$ weighs the two with $$theta$$, and the codependence $$c_{i,j}$$ is one minus it:

        - d^2 = theta * d_1^2 + (1 - theta) * d_0^2
        - c_{i,j} = 1 - d^2

        A theta of 1 compares only how the assets move together, 0 only how their returns are distributed. Two assets
        with the same ranks but a different volatility are close at $$theta = 1$$ and apart at $$theta = 0$$.

        A pair with a moderate correlation gets a smaller codependence here than under the absolute version, because
        squaring a number between zero and one makes it smaller, so this matrix keeps only the strong relations close.
        Read the distance together with the Pearson Correlation to see the sign this measure drops: a close pair here
        with a strongly negative Pearson Correlation is a hedge.

        For more information, see the following papers:

        - Pearson Correlation: Mantegna, R. N. (1999). "Hierarchical Structure in Financial Markets." The European
          Physical Journal B, 11(1), 193-197.
        - Spearman Rank Correlation: Spearman, C. (1904). "The Proof and Measurement of Association between Two
          Things." The American Journal of Psychology, 15(1), 72-101.
        - Kendall Rank Correlation: Kendall, M. G. (1938). "A New Measure of Rank Correlation." Biometrika, 30(1-2),
          81-93.
        - Gerber Statistic: Gerber, S., Markowitz, H. M., Ernst, P. A., Miao, Y., Javid, B. and Sargen, P. (2022).
          "The Gerber Statistic: A Robust Co-Movement Measure for Portfolio Optimization." The Journal of Portfolio
          Management, 48(3), 87-102.
        - Distance Correlation: Székely, G. J., Rizzo, M. L. and Bakirov, N. K. (2007). "Measuring and Testing
          Dependence by Correlation of Distances." The Annals of Statistics, 35(6), 2769-2794.
        - Mutual Information: Meilă, M. (2007). "Comparing Clusterings - An Information Based Distance." Journal of
          Multivariate Analysis, 98(5), 873-895.
        - Mutual Information: Hacine-Gharbi, A. and Ravier, P. (2018). "A Binning Formula of Bi-histogram for Joint
          Entropy Estimation Using Mean Square Error Minimization." Pattern Recognition Letters, 101, 21-28.
        - Lower Tail Dependence: Embrechts, P., McNeil, A. and Straumann, D. (2002). "Correlation and Dependence in
          Risk Management: Properties and Pitfalls." In Risk Management: Value at Risk and Beyond, Cambridge
          University Press, 176-223.
        - Generic Non-Parametric Representation Codependence: Marti, G., Andler, S., Nielsen, F. and Donnat, P.
          (2016). "Clustering Financial Time Series: How Long Is Enough?" Proceedings of the Twenty-Fifth
          International Joint Conference on Artificial Intelligence (IJCAI-16), 2583-2589.
        - Detoned Correlation, Mutual Information, Absolute Angular Codependence, Squared Angular Codependence: López
          de Prado, M. (2020). "Machine Learning for Asset Managers." Cambridge University Press, chapters 2 and 3.

        Also known as:
        - Pearson Correlation: Pearson's r, linear correlation
        - Spearman Rank Correlation: Spearman's rho, rank correlation
        - Kendall Rank Correlation: Kendall's tau, tau-b
        - Gerber Statistic: Gerber correlation, Gerber co-movement
        - Detoned Correlation: market-removed correlation
        - Distance Correlation: dCor, Brownian correlation
        - Mutual Information: normalized mutual information
        - Lower Tail Dependence: tail dependence matrix, lower tail dependence coefficient
        - Absolute Angular Codependence: absolute angular distance
        - Squared Angular Codependence: squared angular distance
        - Generic Non-Parametric Representation Codependence: GNPR, copula distance

        Referenced against:
        - skfolio, DistanceCorrelation (Distance Correlation): https://skfolio.org/generated/skfolio.distance.DistanceCorrelation.html
        - skfolio, MutualInformation (Mutual Information): https://skfolio.org/generated/skfolio.distance.MutualInformation.html
        - Riskfolio-Lib, mutual_info_matrix (Mutual Information, Hacine-Gharbi bins): https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/auxiliary.html#AuxFunctions.mutual_info_matrix
        - Riskfolio-Lib, ltdi_matrix (Lower Tail Dependence): https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/auxiliary.html#AuxFunctions.ltdi_matrix

        Shares similar logic:
        - Riskfolio-Lib, codep_dist: https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/auxiliary.html#AuxFunctions.codep_dist
        - skfolio, CovarianceDistance (Pearson Correlation): https://skfolio.org/generated/skfolio.distance.CovarianceDistance.html
        - skfolio, DistanceCorrelation (Distance Correlation): https://skfolio.org/generated/skfolio.distance.DistanceCorrelation.html
        - skfolio, MutualInformation (Mutual Information): https://skfolio.org/generated/skfolio.distance.MutualInformation.html
        - Riskfolio-Lib, dcorr_matrix (Distance Correlation): https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/auxiliary.html#AuxFunctions.dcorr_matrix
        - Riskfolio-Lib, var_info_matrix (Mutual Information): https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/auxiliary.html#AuxFunctions.var_info_matrix

        Args:
            method (str, optional): The codependence. Options are: "pearson" (Pearson Correlation), "spearman"
                (Spearman Rank Correlation), "kendall" (Kendall Rank Correlation), "gerber" (Gerber Statistic),
                "detoned" (Detoned Correlation), "distance" (Distance Correlation), "mutual_information" (Mutual
                Information), "lower_tail" (Lower Tail Dependence), "absolute_angular" (Absolute Angular
                Codependence), "squared_angular" (Squared Angular Codependence), "gnpr" (Generic Non-Parametric
                Representation Codependence). Defaults to "pearson".
            period (str, optional): The frequency of the returns. Options are: "daily" (daily returns), "weekly"
                (weekly returns), "monthly" (monthly returns), "quarterly" (quarterly returns), "yearly" (yearly
                returns). Defaults to "daily".
            covariance (str, optional): The covariance estimator whose correlation the Pearson codependence is (see
                get_covariance_estimate). Options are: "sample" (sample covariance), "ledoit_wolf" (Ledoit-Wolf),
                "ledoit_wolf_constant_correlation" (Ledoit-Wolf constant correlation), "ledoit_wolf_single_factor"
                (Ledoit-Wolf single factor), "oas" (Oracle Approximating Shrinkage), "shrunk" (fixed shrinkage),
                "semicovariance" (semicovariance), "exponential" (exponentially weighted), "denoised" (denoised,
                constant residual eigenvalue), "denoised_spectral" (denoised, spectral), "denoised_shrink"
                (denoised, targeted shrinkage), "gerber" (Gerber), "factor" (factor model),
                "minimum_covariance_determinant" (Minimum Covariance Determinant), "jlogo" (j-LoGo), "geodesic"
                (geodesic shrinkage), "regime_adjusted_ew" (regime adjusted exponentially weighted), "nercome"
                (NERCOME), "ccc_garch" (CCC-GARCH), "mm" (MM-estimator), "rocke" (Rocke's S-estimator). Defaults to
                "sample".
            distance (bool, optional): Whether to return the distance matrix the
                clustering works on instead. Defaults to False.
            gerber_threshold (float, optional): The threshold of the Gerber statistic in standard deviations.
                Defaults to 0.5.
            gerber_statistic (int, optional): The Gerber statistic. Options are: 0 (the original statistic), 1 (the
                positive semidefinite variant), 2 (the matrix form). Defaults to 1.
            components (int, optional): The number of principal components the detoned correlation removes. Defaults
                to 1.
            bins (str | int, optional): The number of histogram bins of the mutual information, or the rule per
                pair. Options are: "freedman" (Freedman and Diaconis, skfolio's default), "hacine_gharbi"
                (Hacine-Gharbi, López de Prado's choice), or an integer. Defaults to "freedman".
            alpha (float, optional): The share of the lowest returns that forms the tail of the lower tail
                dependence. Defaults to 0.05.
            gnpr_theta (float, optional): The weight θ of the co-movement in the GNPR distance, between 0 and 1.
                Defaults to 0.5.
            gnpr_bandwidth (float, optional): The width of the histogram bins of the GNPR distance, in returns per
                period. Defaults to 0.01.
            include_benchmark (bool, optional): Whether to include the benchmark as an
                asset. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The codependence (or distance) matrix of the assets, from the
            periods in which every asset has a return.

        Notes:
        - The distance correlation builds a matrix of T × T distances per asset, so it
          takes longer on many daily periods.
        - Riskfolio-Lib's mutual information defaults to Knuth's bins, skfolio's to
          Freedman-Diaconis; with the same bins, both equal this one.
        - The absolute and squared angular distances take the whole of 1 - |ρ| and 1 - ρ²;
          half of them, as the correlation distance takes of 1 - ρ, gives a distance √2 times
          smaller with the same clusters.
        - The codependence is the one the hierarchical optimizers and `get_asset_clusters` take, or the distance they
          cluster on.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "JNJ", "XOM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.portfolio.get_codependence_matrix(method="distance")
        ```

        Which returns:

        |      |   AAPL |   MSFT |    JNJ |    XOM |
        |:-----|-------:|-------:|-------:|-------:|
        | AAPL | 1      | 0.5974 | 0.1659 | 0.1473 |
        | MSFT | 0.5974 | 1      | 0.1173 | 0.0876 |
        | JNJ  | 0.1659 | 0.1173 | 1      | 0.1513 |
        | XOM  | 0.1473 | 0.0876 | 0.1513 | 1      |
        """
        # Checked whichever method is chosen, as only some of them use them.
        validate_alpha(alpha)
        if isinstance(bins, str):
            check_option("bins", bins, estimation_model.BIN_METHODS)
        returns = self._get_returns(period, include_benchmark)
        covariance_matrix = optimization_model.get_covariance_matrix(
            returns,
            covariance,
            benchmark_returns=self._get_benchmark_returns(period, returns.index),
            factors=(
                self._get_factor_returns(period) if covariance == "factor" else None
            ),
        )
        function = (
            optimization_model.get_codependence_distance
            if distance
            else optimization_model.get_codependence
        )
        matrix = function(
            returns,
            covariance_matrix,
            method,
            gerber_threshold,
            gerber_statistic,
            components,
            bins,
            alpha,
            gnpr_theta,
            gnpr_bandwidth,
        )
        return self._round(matrix, rounding)

    @handle_errors
    def get_asset_clusters(
        self,
        method: str = "hierarchical",
        period: str = "daily",
        codependence: str = "pearson",
        covariance: str = "sample",
        linkage_method: str = "ward",
        clusters: int | None = None,
        cluster_criterion: str = "two_difference_gap",
        threshold: float = 0.5,
        seed: int | None = 0,
        include_benchmark: bool = False,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Group the assets into clusters of assets that move together, the clusters that
        HERC and NCO allocate across.

        Clustering groups the assets by how much they move together, on the distance of a codependence, so that a
        portfolio, such as one of Hierarchical Equal Risk Contribution (HERC) or Nested Clustered Optimization (NCO), can
        spread its risk across groups rather than across individual assets that partly duplicate each other. The methods
        differ in whether they need a number of clusters and in the shape of the groups they find.

        The Hierarchical Clustering method builds a tree of the assets by merging, step by step, the two closest groups
        under the chosen linkage, and cuts it into a number of clusters. Without a number, the cut is at the sharpest bend
        of the within-cluster dispersion, the two-order difference of the gap statistic (Yue, Wang and Wei, 2008), or at
        the highest standardized silhouette (López de Prado, 2020).

        The formula for the Hierarchical Clustering choice of the number of clusters starts from the pooled within-cluster
        dispersion $$W_k$$ of the cut into k clusters (Tibshirani, Walther and Hastie, 2001), with $$D_r$$ the sum of the
        squared distances between the $$n_r$$ assets of cluster r:

        - W_k = sum(r=1..k, D_r / (2 * n_r))

        The number of clusters K is the one after the sharpest bend of W:

        - K = argmax(W_{k+2} + W_k - 2 * W_{k+1}) + 1

        The tree shows at which distance groups merge, so a cluster that only joins the others high up is a distinct
        source of risk. Different linkages give different trees: Ward's method (Ward, 1963) favours compact groups of
        similar size, single linkage long chains.

        The Fast Threshold Clustering Algorithm (FTCA) of Varadi (2013) is a greedy clustering on a codependence
        threshold that needs no number of clusters. Among the assets not yet clustered it takes the one with the
        highest average codependence H and the one with the lowest L. If H and L are codependent above the threshold,
        they form a cluster with every remaining asset whose average codependence with them is above it; otherwise H
        forms a cluster with the remaining assets above the threshold with H, and then L with those above it with L.
        This repeats until every asset belongs to a cluster.

        The formula for the Fast Threshold Clustering Algorithm starts from the average codependence $$A_i$$ of every
        asset i with the n assets not yet clustered, with $$C_{i,j}$$ the codependence:

        - A_i = sum(j=1..n, C_{i,j}) / n

        When H and L are codependent above the threshold c, an asset a joins their cluster when its average
        codependence with the two exceeds c:

        - $$(C_{a,H} + C_{a,L}) / 2 > c$$

        A high threshold gives many small clusters, a low one a few large ones. It is fast and transparent, but
        greedy: an asset can end up in the cluster of the first anchor it passes rather than the one it fits best.

        The Optimal Number of Clusters (ONC) algorithm of López de Prado and Lewis (2019) finds the number of clusters
        itself. Every asset is the point given by its row of the distance matrix; for every number of clusters from 2
        to $$N - 1$$, k-means runs ten times from k-means++ starts, and the clustering with the highest quality is kept.
        The clusters of below-average quality are then clustered again on their own, and their new clusters kept when
        they raise the average quality (López de Prado, 2020, snippets 4.1 and 4.2).

        The formula for the Optimal Number of Clusters starts from the silhouette $$S_i$$ of every asset, with $$a_i$$ its
        average distance to the assets of its own cluster and $$b_i$$ that to the assets of the nearest other cluster:

        - S_i = (b_i - a_i) / max(a_i, b_i)

        The quality q of a clustering is the mean of the silhouettes over their standard deviation:

        - q = mean(S) / std(S)

        A silhouette close to 1 means an asset sits well inside its cluster, one below 0 that it lies closer to
        another cluster. It needs no tree and suits groups of uneven size.

        For more information, see the following papers:

        - Hierarchical Clustering: Ward, J. H. (1963). "Hierarchical Grouping to Optimize an Objective Function."
          Journal of the American Statistical Association, 58(301), 236-244.
        - Hierarchical Clustering: Yue, S., Wang, X. and Wei, M. (2008). "Application of Two-Order Difference to Gap
          Statistic." Transactions of Tianjin University, 14(3), 217-221.
        - Hierarchical Clustering: Tibshirani, R., Walther, G. and Hastie, T. (2001). "Estimating the Number of
          Clusters in a Data Set via the Gap Statistic." Journal of the Royal Statistical Society B, 63(2), 411-423.
        - Fast Threshold Clustering Algorithm: Varadi, D. (2013). "The Fast Threshold Clustering Algorithm (FTCA)."
          CSS Analytics.
        - Optimal Number of Clusters: López de Prado, M. and Lewis, M. J. (2019). "Detection of False Investment
          Strategies Using Unsupervised Learning Methods." Quantitative Finance, 19(9), 1555-1565.
        - Hierarchical Clustering, Optimal Number of Clusters: López de Prado, M. (2020). "Machine Learning for Asset
          Managers." Cambridge University Press.

        Also known as:
        - Hierarchical Clustering: agglomerative clustering, correlation clusters, dendrogram
        - Fast Threshold Clustering Algorithm: FTCA, threshold clustering
        - Optimal Number of Clusters: ONC

        Referenced against:
        - skfolio, HierarchicalClustering (Hierarchical Clustering): https://skfolio.org/generated/skfolio.cluster.HierarchicalClustering.html
        - ffn, calc_ftca (Fast Threshold Clustering Algorithm): https://github.com/pmorissette/ffn/blob/v1.4.1/ffn/core.py#L2297

        Shares similar logic:
        - RiskLabAI, cluster_k_means_top (Optimal Number of Clusters, López de Prado, Machine Learning for Asset Managers, snippet 4.2): https://github.com/RiskLabAI/RiskLabAI.py/blob/v3.2.0/src/RiskLabAI/cluster/clustering.py#L194

        Args:
            method (str, optional): The clustering. Options are: "hierarchical" (Hierarchical Clustering), "ftca"
                (Fast Threshold Clustering Algorithm), "onc" (Optimal Number of Clusters). Defaults to "hierarchical".
            period (str, optional): The frequency of the returns. Options are: "daily" (daily returns), "weekly"
                (weekly returns), "monthly" (monthly returns), "quarterly" (quarterly returns), "yearly" (yearly
                returns). Defaults to "daily".
            codependence (str, optional): The codependence the assets are clustered on (see
                get_codependence_matrix). Options are: "pearson" (the linear correlation of the
                covariance matrix), "spearman" (the rank correlation of the returns, Spearman, 1904), "kendall" (the
                rank correlation τ_b of the returns, Kendall, 1938), "gerber" (co-movements beyond half a standard
                deviation, Gerber et al., 2022), "detoned" (the correlation without the market component, López de
                Prado, 2020), "distance" (the distance correlation, Székely et al., 2007, through √(1 - dCor)),
                "mutual_information" (through the variation of information, Meilă, 2007), "lower_tail" (how often
                two assets fall into their lowest 5% of returns together, through -ln λ), "absolute_angular" (|ρ|
                through √(1 - |ρ|), López de Prado, 2020), "squared_angular" (ρ² through √(1 - ρ²), López de Prado,
                2020), "gnpr" (the rank co-movement and the difference between the return distributions, θ = 0.5,
                Marti et al., 2016). Defaults to "pearson".
            covariance (str, optional): The covariance estimator whose correlation the Pearson codependence is.
                Options are: "sample" (sample covariance), "ledoit_wolf" (Ledoit-Wolf),
                "ledoit_wolf_constant_correlation" (Ledoit-Wolf constant correlation), "ledoit_wolf_single_factor"
                (Ledoit-Wolf single factor), "oas" (Oracle Approximating Shrinkage), "shrunk" (fixed shrinkage),
                "semicovariance" (semicovariance), "exponential" (exponentially weighted), "denoised" (denoised,
                constant residual eigenvalue), "denoised_spectral" (denoised, spectral), "denoised_shrink"
                (denoised, targeted shrinkage), "gerber" (Gerber), "factor" (factor model),
                "minimum_covariance_determinant" (Minimum Covariance Determinant), "jlogo" (j-LoGo), "geodesic"
                (geodesic shrinkage), "regime_adjusted_ew" (regime adjusted exponentially weighted), "nercome"
                (NERCOME), "ccc_garch" (CCC-GARCH), "mm" (MM-estimator), "rocke" (Rocke's S-estimator). Defaults to
                "sample".
            linkage_method (str, optional): The linkage of the hierarchical clustering. Options are: "single"
                (single linkage), "complete" (complete linkage), "average" (average linkage), "ward" (Ward's
                method), "dbht" (the Directed Bubble Hierarchical Tree of Song, Di Matteo and Aste, 2012, which
                finds the number of clusters itself in the TMFG planar graph of the codependence). Defaults to
                "ward".
            clusters (int | None, optional): The number of clusters of the hierarchical clustering, or the most
                clusters ONC tries. Defaults to None, chosen by the two-order difference of the gap statistic (by
                the DBHT itself for its linkage; up to N - 1 for ONC).
            cluster_criterion (str, optional): How the hierarchical clustering chooses the number of clusters when
                it is not given. Options are: "two_difference_gap" (the two-order difference of the gap statistic),
                "standardized_silhouette" (the highest mean over standard deviation of the silhouette coefficients).
                Defaults to "two_difference_gap".
            threshold (float, optional): The codependence above which FTCA puts assets in one cluster. Defaults to
                0.5.
            seed (int | None, optional): The seed of the k-means starts of ONC (numpy's default generator), so the
                same returns give the same clusters. Defaults to 0.
            include_benchmark (bool, optional): Whether to include the benchmark as an
                asset. Defaults to False.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The Cluster of every asset, numbered from 1 (for FTCA in the
            order the clusters are formed, for ONC in the order of their first asset).

        Notes:
        - ONC follows the comparisons of López de Prado (2020, snippet 4.2): it clusters
          again when at least two clusters are below the average quality and keeps the new
          clusters when their quality is the higher one. A cluster whose silhouettes are
          all equal (one asset alone) has no quality and is left as it is. Across seeds the
          clusters of well-separated groups agree; where groups overlap, a k-means start can
          settle elsewhere, which the seed fixes.
        - The codependence and its distance are those of `get_codependence_matrix`.
        - skfolio's HierarchicalClustering picks the number of clusters from the sum of the average distances within
          the clusters, so its default cut can differ from the Hierarchical Clustering here; with the same number of
          clusters the clusters match.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "JNJ", "XOM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.portfolio.get_asset_clusters(method="ftca")
        ```

        Which returns:

        |      |   Cluster |
        |:-----|----------:|
        | AAPL |         1 |
        | MSFT |         1 |
        | JNJ  |         2 |
        | XOM  |         3 |
        """
        check_option("method", method, ("hierarchical", "ftca", "onc"))
        returns = self._get_returns(period, include_benchmark)
        covariance_matrix = optimization_model.get_covariance_matrix(
            returns,
            covariance,
            benchmark_returns=self._get_benchmark_returns(period, returns.index),
            factors=(
                self._get_factor_returns(period) if covariance == "factor" else None
            ),
        )
        if method == "onc":
            labels = estimation_model.get_optimal_number_of_clusters(
                optimization_model.get_codependence_distance(
                    returns, covariance_matrix, codependence
                ),
                clusters,
                seed=seed,
            )
        elif method == "ftca":
            labels = estimation_model.get_fast_threshold_clusters(
                optimization_model.get_codependence(
                    returns, covariance_matrix, codependence
                ),
                threshold,
            )
        else:
            _, labels = optimization_model.get_hierarchical_clusters(
                covariance_matrix,
                linkage_method,
                clusters,
                distance=optimization_model.get_codependence_distance(
                    returns, covariance_matrix, codependence
                ),
                cluster_criterion=cluster_criterion,
                similarity=(
                    optimization_model.get_codependence_similarity(
                        returns, covariance_matrix, codependence
                    )
                    if linkage_method == "dbht"
                    else None
                ),
            )
        return pd.DataFrame({"Cluster": labels + 1}, index=covariance_matrix.index)

    @handle_errors
    def get_coskewness_matrix(
        self,
        method: str = "sample",
        period: str = "daily",
        span: int = 180,
        standardized_moments: bool = True,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the coskewness matrix M3 of the assets, the third co-moments of their returns:
        how the return of one asset moves with the joint variation of two others.

        Coskewness extends skewness to several assets: it measures how the return of one asset moves with the joint
        variation of two others, for example whether an asset tends to fall when the others swing widely. The third
        moment of a portfolio follows from the matrix and the portfolio weights alone, so the matrix is the input of
        mean-variance-skewness optimizations and of the modified (Cornish-Fisher) VaR of a portfolio.

        The formula for the coskewness matrix is as follows:

        - m_{i,j,k} = sum(t=1..T, w_t * (r_{t,i} - mu_i) * (r_{t,j} - mu_j) * (r_{t,k} - mu_k))
        - Standardized m_{i,j,k} = m_{i,j,k} / (sigma_i * sigma_j * sigma_k)
        - sigma_i = sqrt(sum(t=1..T, w_t * (r_{t,i} - mu_i)^2))
        - w_t = 1 / T
        - w_t = lambda^(T - t) / sum(s=1..T, lambda^(T - s))
        - lambda = 1 - 2 / (`span` + 1)

        Where $$r_{t,i}$$ is the return of asset i in each of the T periods, $$mu_i$$ its average return, $$w_t$$ the
        weight of period t and span the span of the exponential weights. The first weights are those of the sample, semi
        and CCC-GARCH estimators and the second those of the exponential one. The semi estimator counts only the
        deviations below the average and sets the others to zero. The CCC-GARCH estimator uses as returns the standardized
        residuals of the CCC-GARCH(1, 1) model, rescaled to unit variance and multiplied by each asset's volatility for
        the next period (Bollerslev, 1990), which gives the coskewness the model expects for the next period.

        A positive entry means the products of the three deviations from the average are positive on balance, which
        happens in a period when none or two of the three assets are below their averages, and a negative entry means
        they are negative on balance. Each entry is a sum of such products, so a single large move can set the sign of
        an entry, which is why coskewness from a short history is unstable.

        For more information, see the following papers:

        - Jondeau, E. and Rockinger, M. (2006). "Optimal Portfolio Allocation under Higher
          Moments." European Financial Management, 12(1), 29-55.
        - Martellini, L. and Ziemann, V. (2010). "Improved Estimates of Higher-Order
          Comoments and Implications for Portfolio Selection." The Review of Financial
          Studies, 23(4), 1467-1502.

        Also known as: third co-moment matrix, M3.

        Shares similar logic:
        - PerformanceAnalytics (R), M3.MM (sample): https://github.com/cran/PerformanceAnalytics/blob/2.1.0/R/MultivariateMoments.R#L34
        - PerformanceAnalytics (R), M3.ewma (exponential): https://github.com/cran/PerformanceAnalytics/blob/2.1.0/R/MultivariateMoments.R#L1486
        - PortfolioAnalytics (R), CCCgarch.MM (CCC-GARCH): https://github.com/cran/PortfolioAnalytics/blob/2.1.2/R/moment.functions.R#L22

        Args:
            method (str, optional): The estimator of the co-moments. Options are: "sample" (equal weights),
                "exponential" (exponentially weighted), "semi" (lower semi co-moment), "ccc_garch" (CCC-GARCH
                scenarios). Defaults to "sample".
            period (str, optional): The frequency of the returns. Options are: "daily" (daily returns), "weekly"
                (weekly returns), "monthly" (monthly returns), "quarterly" (quarterly returns), "yearly" (yearly
                returns). Defaults to "daily".
            span (int, optional): The span in periods of the exponential weights. Defaults to 180.
            standardized_moments (bool, optional): Whether to divide by the product of the
                standard deviations, so the diagonal m_iii is the skewness of each asset
                and the entries are comparable across frequencies. Defaults to True.
            include_benchmark (bool, optional): Whether to include the benchmark as an
                asset. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: One row per asset i and one column per pair of assets (j, k), from
            the periods in which every asset has a return, per period (not annualized).

        Notes:
        - The unstandardized sample matrix follows the same formula as PerformanceAnalytics'
          M3.MM. Its M3.ewma (default λ = 0.97, a span of about 65.7) assumes returns with a
          zero mean; the exponential estimate takes the deviations from the average return and
          follows the same formula as M3.ewma on the demeaned returns.
        - Unstandardized co-moments of daily returns are of the order of 1e-6, below the
          default rounding of 4 decimals; a higher rounding shows them.
        - The CCC-GARCH residuals are those of the CCC-GARCH covariance estimator of `get_covariance_estimate`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "JNJ"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        # The coskewness of each pair of assets with AAPL
        toolkit.portfolio.get_coskewness_matrix().loc[:, "AAPL"]
        ```

        Which returns:

        |      |   AAPL |    MSFT |     JNJ |
        |:-----|-------:|--------:|--------:|
        | AAPL | 0.4539 |  0.3026 |  0.0257 |
        | MSFT | 0.3026 |  0.198  | -0.0169 |
        | JNJ  | 0.0257 | -0.0169 | -0.168  |
        """
        matrix = estimation_model.get_coskewness_matrix(
            self._get_returns(period, include_benchmark),
            method,
            span,
            standardized_moments,
        )
        return self._round(matrix, rounding)

    @handle_errors
    def get_cokurtosis_matrix(
        self,
        method: str = "sample",
        period: str = "daily",
        span: int = 180,
        standardized_moments: bool = True,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the cokurtosis matrix M4 of the assets, the fourth co-moments of their
        returns: how often assets have extreme returns at the same time.

        Cokurtosis extends kurtosis to several assets: it measures how often assets have extreme returns at the same
        time, the joint fat tails that a covariance matrix does not show. The kurtosis of a portfolio with weights w
        is w'M4(w ⊗ w ⊗ w) / σ_p⁴, the input of kurtosis-aware optimizations and the modified (Cornish-Fisher) VaR of
        a portfolio.

        The formula for the cokurtosis matrix is as follows:

        - m_{i,j,k,l} = sum(t=1..T, w_t * (r_{t,i} - mu_i) * (r_{t,j} - mu_j) * (r_{t,k} - mu_k) * (r_{t,l} - mu_l))
        - Standardized m_{i,j,k,l} = m_{i,j,k,l} / (sigma_i * sigma_j * sigma_k * sigma_l)
        - sigma_i = sqrt(sum(t=1..T, w_t * (r_{t,i} - mu_i)^2))
        - w_t = 1 / T
        - w_t = lambda^(T - t) / sum(s=1..T, lambda^(T - s))
        - lambda = 1 - 2 / (`span` + 1)

        Where $$r_{t,i}$$ is the return of asset i in each of the T periods, $$mu_i$$ its average return, $$w_t$$ the
        weight of period t and span the span of the exponential weights. The first weights are those of the sample, semi
        and CCC-GARCH estimators and the second those of the exponential one. The semi estimator puts
        $$min(r_{t,i} - mu_i, 0)$$ in place of every deviation, the lower semi cokurtosis. The CCC-GARCH estimator takes
        the standardized
        residuals of the CCC-GARCH(1, 1) model at the next-period volatilities as the returns, the next-period cokurtosis
        of the model.

        With the default standardized moments, a diagonal entry is the kurtosis of one asset, which is 3 for a normal
        distribution, so a diagonal above 3 marks heavier tails than normal, and an off-diagonal entry is large when two
        assets have their extreme returns in the same periods. The fourth power gives the largest deviations most of the
        weight, so one extreme period can set an entry, and a short history is a poor guide to joint tails.

        For more information, see the following papers:

        - Jondeau, E. and Rockinger, M. (2006). "Optimal Portfolio Allocation under Higher
          Moments." European Financial Management, 12(1), 29-55.
        - Cajas, D. (2022). "Convex Optimization of Portfolio Kurtosis." SSRN 4202967.

        Also known as: fourth co-moment matrix, M4.

        Shares similar logic:
        - PerformanceAnalytics (R), M4.MM (sample): https://github.com/cran/PerformanceAnalytics/blob/2.1.0/R/MultivariateMoments.R#L72
        - PerformanceAnalytics (R), M4.ewma (exponential): https://github.com/cran/PerformanceAnalytics/blob/2.1.0/R/MultivariateMoments.R#L1543
        - Riskfolio-Lib, cokurt_matrix (sample and semi, as N² × N²): https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/parameters.html#ParamsEstimation.cokurt_matrix
        - PortfolioAnalytics (R), CCCgarch.MM (CCC-GARCH): https://github.com/cran/PortfolioAnalytics/blob/2.1.2/R/moment.functions.R#L22

        Args:
            method (str, optional): The estimator of the co-moments. Options are: "sample" (equal weights),
                "exponential" (exponentially weighted), "semi" (lower semi co-moment), "ccc_garch" (CCC-GARCH
                scenarios). Defaults to "sample".
            period (str, optional): The frequency of the returns. Options are: "daily" (daily returns), "weekly"
                (weekly returns), "monthly" (monthly returns), "quarterly" (quarterly returns), "yearly" (yearly
                returns). Defaults to "daily".
            span (int, optional): The span in periods of the exponential weights. Defaults to 180.
            standardized_moments (bool, optional): Whether to divide by the product of the
                standard deviations, so the diagonal m_iiii is the kurtosis of each asset
                (3 for a normal distribution, not the excess). Defaults to True.
            include_benchmark (bool, optional): Whether to include the benchmark as an
                asset. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: One row per asset i and one column per triple of assets
            (j, k, l), N × N³, from the periods in which every asset has a return, per
            period (not annualized).

        Notes:
        - The unstandardized sample matrix follows the same formula as PerformanceAnalytics'
          M4.MM; Riskfolio-Lib's `cokurt_matrix` holds the sample and semi cokurtosis as an
          N² × N² matrix. The exponential estimate follows the same formula as M4.ewma on the
          demeaned returns.
        - The CCC-GARCH residuals are those of the coskewness matrix and the CCC-GARCH covariance estimator.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        # The cokurtosis of each pair of assets with AAPL twice
        toolkit.portfolio.get_cokurtosis_matrix().loc[:, ("AAPL", "AAPL")]
        ```

        Which returns:

        |      |   AAPL |   MSFT |
        |:-----|-------:|-------:|
        | AAPL | 9.5182 | 6.0896 |
        | MSFT | 6.0896 | 4.8517 |
        """
        matrix = estimation_model.get_cokurtosis_matrix(
            self._get_returns(period, include_benchmark),
            method,
            span,
            standardized_moments,
        )
        return self._round(matrix, rounding)

    @handle_errors
    def get_estimation_uncertainty(
        self,
        method: str = "stationary",
        period: str = "daily",
        n_bootstrap: int = 1000,
        block_size: int = 3,
        confidence_level: float = 0.95,
        seed: int | None = 0,
        output: str = "expected_returns",
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate how uncertain the estimates of the expected returns and the covariance matrix
        are.

        Expected returns and covariances are estimated from one short history, so they carry estimation error that an
        optimizer does not see. Estimating them again on many simulated histories of the same length shows how large
        that error is: the spread of those estimates gives a confidence interval for every expected return and
        covariance and a standard error for every expected return. These are the box uncertainty sets of robust
        (worst-case) mean-variance optimization.

        The simulated histories come from one of the following:

        - The stationary bootstrap of Politis and Romano (1994), blocks of a random length with
          a geometric distribution of the chosen mean block length, wrapping from the last period to the
          first.
        - The circular block bootstrap: blocks of a fixed length that wrap around.
        - The moving block bootstrap: blocks of a fixed length that start where a whole
          block fits (Künsch, 1989).
        - The normal distribution: histories drawn from a multivariate normal distribution with
          the average returns and the sample covariance.

        Block bootstraps keep the dependence between consecutive returns, such as
        volatility clustering, that drawing single periods would break.

        A wide interval says the single history cannot pin the number down; it does not show that the estimate is
        biased, and a narrow one is no guarantee, because the spread only reflects variation inside this history. A
        regime change that the history does not contain is therefore invisible to the intervals, however precise they
        look.

        For more information, see the following papers:

        - Politis, D. N. and Romano, J. P. (1994). "The Stationary Bootstrap." Journal of
          the American Statistical Association, 89(428), 1303-1313.
        - Künsch, H. R. (1989). "The Jackknife and the Bootstrap for General Stationary
          Observations." The Annals of Statistics, 17(3), 1217-1241.
        - Tütüncü, R. H. and Koenig, M. (2004). "Robust Asset Allocation." Annals of
          Operations Research, 132, 157-187.

        Also known as: bootstrapped uncertainty set.

        Shares similar logic:
        - Riskfolio-Lib, bootstrapping: https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/parameters.html#ParamsEstimation.bootstrapping
        - Riskfolio-Lib, normal_simulation (normal distribution): https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/parameters.html#ParamsEstimation.normal_simulation
        - skfolio, BootstrapMuUncertaintySet: https://skfolio.org/generated/skfolio.uncertainty_set.BootstrapMuUncertaintySet.html

        Args:
            method (str, optional): How the histories are simulated. Options are: "stationary" (stationary
                bootstrap), "circular" (circular block bootstrap), "moving" (moving block bootstrap), "normal"
                (multivariate normal draws). Defaults to "stationary".
            period (str, optional): The frequency of the returns. Options are: "daily" (daily returns), "weekly"
                (weekly returns), "monthly" (monthly returns), "quarterly" (quarterly returns), "yearly" (yearly
                returns). Defaults to "daily".
            n_bootstrap (int, optional): The number of simulated histories. Defaults to
                1000 (as skfolio; Riskfolio-Lib draws 6000).
            block_size (int, optional): The (average) number of periods in a block.
                Defaults to 3 (as Riskfolio-Lib's window).
            confidence_level (float, optional): The confidence level of the bounds, the
                (1 - c) / 2 and (1 + c) / 2 percentiles of the estimates. Defaults to 0.95.
            seed (int | None, optional): The seed of the random draws, so the result repeats; None draws a new one
                every time. Defaults to 0.
            output (str, optional): Options are: "expected_returns" (the Expected Return, Lower, Upper and Standard
                Error per asset), "covariance" (the Lower and Upper bound of every covariance). Defaults to
                "expected_returns".
            include_benchmark (bool, optional): Whether to include the benchmark as an
                asset. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The annualized estimates and their bounds (the averages per
            period, their bounds and standard errors and the covariances times the number
            of periods in a year, without compounding).

        Notes:
        - The bounds of the covariances hold per entry and are not adjusted to form
          positive semidefinite matrices. Riskfolio-Lib draws with the arch package, so
          its bounds agree with these in distribution, not draw for draw.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "JNJ", "XOM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.portfolio.get_estimation_uncertainty()
        ```

        Which returns:

        |      |   Expected Return |   Lower |   Upper |   Standard Error |
        |:-----|------------------:|--------:|--------:|-----------------:|
        | AAPL |            0.1932 | -0.0568 |  0.4194 |           0.1207 |
        | MSFT |            0.2017 | -0.0032 |  0.3985 |           0.1045 |
        | JNJ  |            0.0987 | -0.0518 |  0.2328 |           0.0756 |
        | XOM  |            0.2911 |  0.063  |  0.5191 |           0.1179 |
        """
        check_option("output", output, ("expected_returns", "covariance"))
        returns = self._get_returns(period, include_benchmark)
        table, lower, upper = estimation_model.get_bootstrap_estimates(
            returns,
            method,
            n_bootstrap,
            block_size,
            confidence_level,
            seed,
        )
        if output == "covariance":
            table = pd.concat({"Lower": lower, "Upper": upper}, axis=1)
        return self._round(
            table * self._get_periods_per_year(period, returns.index), rounding
        )

    @handle_errors
    def get_factor_loadings(
        self,
        selection: str = "ols",
        criterion: str = "pvalue",
        threshold: float = 0.05,
        components: float = 0.95,
        factors: pd.DataFrame | None = None,
        region: str = "United States",
        period: str = "daily",
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Estimate the loadings of a time series factor model.

        A time series factor model explains the returns of every asset by its exposure to a few common factors, by
        default the five factors of Fama and French (market, size, value, profitability and investment):
        $$r_{i,t} = alpha_i + sum(f=1..K, beta_{i,f} * F_{f,t}) + epsilon_{i,t}$$, with K the number of factors. The
        loadings $$beta$$ are what the factor covariance, the factor risk contributions, the
        factor attribution and the augmented and Bayesian Black-Litterman models build on.

        The loadings can be estimated in the following ways:

        - Ordinary least squares on every factor.
        - Forward selection: starting without factors, add the factor with the lowest p-value as
          long as every p-value stays at or below the threshold (or, with another criterion, as
          long as it improves); the factors left out load zero.
        - Backward selection: starting with every factor, drop the one with the highest p-value
          until all are at or below the threshold (or as long as dropping one improves the
          criterion). Both stepwise selections keep at least the single best factor on the
          p-value.
        - Principal components regression: the standardized factors' first principal components
          that explain the given share of their variance as regressors, mapped back to loadings
          on the factors, which removes the instability that correlated factors give OLS
          (Jolliffe, 1982).

        The Alpha is the annualized intercept, α times the number of periods in a year.
        The R Squared is the share of an asset's variance the factors explain and the
        Residual Volatility (with $$n - 1$$ in the denominator, annualized) what they leave, the idiosyncratic risk
        the factor covariance keeps on the diagonal.

        A loading is the change in an asset's return for a unit change in a factor, measured with the other factors in
        the model, so a loading of zero means the factor explains none of the asset's return in this sample, not that
        the asset is unrelated to it. Read the R Squared with the loadings: a low value leaves most of the asset's
        variance to its own risk, which the residual volatility shows, while the Alpha is only the part the factors do
        not explain and carries its own sampling error.

        For more information, see the following sources:

        - Fama, E. F. and French, K. R. (1993). "Common Risk Factors in the Returns on
          Stocks and Bonds." Journal of Financial Economics, 33(1), 3-56.
        - Fama, E. F. and French, K. R. (2015). "A Five-Factor Asset Pricing Model."
          Journal of Financial Economics, 116(1), 1-22.
        - Connor, G. (1995). "The Three Types of Factor Models: A Comparison of Their
          Explanatory Power." Financial Analysts Journal, 51(3), 42-46.
        - Jolliffe, I. T. (1982). "A Note on the Use of Principal Components in
          Regression." Journal of the Royal Statistical Society, Series C, 31(3), 300-303.

        Also known as: factor exposures, factor betas.

        Referenced against:
        - Riskfolio-Lib, loadings_matrix (backward selection, every factor kept): https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/parameters.html#ParamsEstimation.loadings_matrix
        - Riskfolio-Lib, PCR: https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/parameters.html#ParamsEstimation.PCR

        Shares similar logic:
        - Riskfolio-Lib, forward_regression: https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/parameters.html#ParamsEstimation.forward_regression
        - Riskfolio-Lib, backward_regression: https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/parameters.html#ParamsEstimation.backward_regression

        Args:
            selection (str, optional): Options are: "ols" (every factor), "forward" (forward selection), "backward"
                (backward selection), "pcr" (principal components regression). Defaults to "ols".
            criterion (str, optional): What the stepwise selections compare. Options are: "pvalue" (p-value), "aic"
                (Akaike information criterion), "bic" (Schwarz information criterion), "r_squared" (R squared),
                "adjusted_r_squared" (adjusted R squared). Defaults to "pvalue".
            threshold (float, optional): The highest p-value a selected factor may have.
                Defaults to 0.05.
            components (float, optional): The principal components the principal components regression keeps: a
                number of 1 or more, or between 0 and 1 the share of the variance of the standardized factors to
                explain. Defaults to 0.95.
            factors (pd.DataFrame | None, optional): The factor returns, one column per
                factor, at the frequency of the period. Defaults to None, the Fama and
                French five factors of the region.
            region (str, optional): The region of the Fama and French factors. Options are: "United States",
                "Developed", "Developed ex US", "Europe", "Japan", "Asia Pacific ex Japan", "North America".
                Defaults to "United States".
            period (str, optional): The frequency of the returns. Options are: "daily" (daily returns), "weekly"
                (weekly returns), "monthly" (monthly returns), "quarterly" (quarterly returns), "yearly" (yearly
                returns). Defaults to "daily".
            include_benchmark (bool, optional): Whether to include the benchmark as an
                asset. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per asset the Alpha (annualized), the loading on every factor,
            the R Squared and the Residual Volatility (annualized), from the periods in
            which every asset and every factor has a return.

        Notes:
        - The Fama and French factors are excess returns while the asset returns are
          total returns, so the Alpha holds the risk free rate. Ken French publishes the
          factors with a delay, so the latest weeks are left out.
        - OLS gives the loadings of Riskfolio-Lib's `loadings_matrix` as a backward selection at a
          threshold of 1; the AIC and BIC are defined as statsmodels defines them
          (Riskfolio-Lib's AIC and SIC).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "JNJ", "XOM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.portfolio.get_factor_loadings(selection="forward")
        ```

        Which returns:

        |      |   Alpha |   Mkt-RF |     SMB |     HML |     RMW |     CMA |   R Squared |   Residual Volatility |
        |:-----|--------:|---------:|--------:|--------:|--------:|--------:|------------:|----------------------:|
        | AAPL |  0.0726 |   1.1791 | -0.2683 | -0.3519 |  0      |  0.3824 |      0.6004 |                0.1761 |
        | MSFT |  0.0851 |   1.0449 | -0.321  | -0.3811 |  0.3329 | -0.2635 |      0.6806 |                0.1453 |
        | JNJ  |  0.0387 |   0.2901 | -0.1045 |  0.1992 |  0.1657 |  0      |      0.0868 |                0.1599 |
        | XOM  |  0.1409 |   0.7905 | -0.2442 |  1.0268 | -0.4884 |  0.2562 |      0.3934 |                0.2105 |
        """
        returns, factor_returns = self._align_factors(
            self._get_returns(period, include_benchmark),
            self._get_factor_returns(period, factors, region),
        )
        loadings = estimation_model.get_factor_loadings(
            returns, factor_returns, selection, criterion, threshold, components
        )
        _, _, residual_variance = estimation_model.get_factor_model(
            returns, factor_returns, loadings
        )
        periods_per_year = self._get_periods_per_year(period, returns.index)
        table = pd.concat(
            [
                (loadings["Intercept"] * periods_per_year).rename("Alpha"),
                loadings.drop(columns="Intercept"),
                (1 - residual_variance / returns.var()).rename("R Squared"),
                np.sqrt(residual_variance * periods_per_year).rename(
                    "Residual Volatility"
                ),
            ],
            axis=1,
        )
        return self._round(table, rounding)

    def _get_risk_contribution_table(
        self,
        weights: pd.Series,
        returns: pd.DataFrame,
        covariance_matrix: pd.DataFrame,
        risk_measure: str,
        alpha: float,
    ) -> pd.DataFrame:
        """The risk contributions of the assets to one of the risk measures."""
        if risk_measure == "volatility":
            return optimization_model.get_risk_contributions(weights, covariance_matrix)
        if risk_measure == "cvar":
            return optimization_model.get_expected_shortfall_contributions(
                weights, returns, alpha
            )
        if risk_measure in optimization_model.FINITE_DIFFERENCE_RISK_MEASURES:
            return optimization_model.get_finite_difference_risk_contributions(
                weights, returns, risk_measure, alpha
            )
        if risk_measure in optimization_model.HISTORICAL_RISK_MEASURES:
            return optimization_model.get_historical_risk_contributions(
                weights, returns, risk_measure, alpha
            )
        measures = (
            "volatility",
            "cvar",
            *optimization_model.HISTORICAL_RISK_MEASURES,
            *optimization_model.FINITE_DIFFERENCE_RISK_MEASURES,
        )
        raise InvalidArgumentError(
            f"The risk measure must be one of {', '.join(measures)}, not "
            f"'{risk_measure}'."
        )

    @handle_errors
    def get_factor_risk_contributions(
        self,
        weights: dict[str, float] | None = None,
        risk_measure: str = "volatility",
        alpha: float = 0.05,
        selection: str = "ols",
        factors: pd.DataFrame | None = None,
        region: str = "United States",
        period: str = "daily",
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate how much each factor, by default the five factors of Fama and French,
        contributes to the risk of a portfolio, rather than each asset.

        Factor risk contributions split the risk of a portfolio among the factors it is exposed to rather than among
        its assets, so they show whether the risk comes from the market, from a style such as value or size, or from
        the assets themselves. The portfolio's exposure to the factors is y = B'w, with B the loadings of the assets
        on the factors, and the marginal risk of the factors follows from that of the assets m = ∂ρ/∂w through the
        pseudo-inverse of B': ∂ρ/∂y = pinv(B')'m. A factor contributes its exposure times its marginal risk, and the
        part of the weights the factors cannot span forms an Other factor, so the contributions add up to the risk
        measure (Meucci, 2009; Roncalli and Weisang, 2016). With fewer assets than factors the factors span every
        portfolio and Other is zero.

        The risk measure is any of the asset risk contributions: the volatility (annualized), the expected shortfall,
        the drawdowns or the other measures of the Risk module (per period).

        Read each factor's contribution as its share of the portfolio's risk, so the contributions add up to the total
        and a negative one means that factor reduces the risk. A large Other row says the portfolio's risk comes from
        asset-specific risk the factors cannot span, and a factor can carry a large share with a small exposure when the
        portfolio's risk moves most with it.

        For more information, see the following sources:

        - Meucci, A. (2009). "Managing Diversification." Risk, 22(5), 74-79.
        - Roncalli, T. and Weisang, G. (2016). "Risk Parity Portfolios with Risk
          Factors." Quantitative Finance, 16(3), 377-388.
        - Fama, E. F. and French, K. R. (2015). "A Five-Factor Asset Pricing Model."
          Journal of Financial Economics, 116(1), 1-22.

        Also known as: factor risk decomposition, factor risk budget, risk factor
        contributions.

        Referenced against:
        - Riskfolio-Lib, Factors_Risk_Contribution: https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/risk.html#RiskFunctions.Factors_Risk_Contribution

        Args:
            weights (dict[str, float] | None, optional): The weight per asset; weights that sum to less than one hold the rest, 1 - Σw, as cash at the risk
                free rate, and weights above one borrow the difference at it
                (cash has no risk and contributes nothing). Defaults to None, which uses the
                latest weights of the Portfolio the Toolkit came from, or equal weights.
            risk_measure (str, optional): A risk measure of get_risk_contributions. Options are: "volatility" (of
                the covariance estimate), "cvar" (the expected shortfall), "semideviation" (below a return of zero),
                "mad" (the mean absolute deviation), "cdar" (the Conditional Drawdown at Risk), "var" (historical
                Value at Risk), "evar" (Entropic Value at Risk), "worst_realization" (the largest loss),
                "gini_mean_difference" (Gini mean difference), "tail_gini" (Tail Gini), "lower_partial_moment"
                (first lower partial moment below zero), "kurtosis" (square root of the fourth central moment),
                "maximum_drawdown" (maximum drawdown), "average_drawdown" (average drawdown), "drawdown_at_risk"
                (Drawdown at Risk), "entropic_drawdown_at_risk" (Entropic Drawdown at Risk), "ulcer_index" (Ulcer
                Index). Defaults to "volatility".
            alpha (float, optional): The tail probability of the tail measures, e.g.
                0.05 for the worst 5% of periods. Defaults to 0.05.
            selection (str, optional): How the loadings are estimated (see get_factor_loadings). Options are: "ols"
                (every factor), "forward" (forward selection), "backward" (backward selection), "pcr" (principal
                components regression). Defaults to "ols".
            factors (pd.DataFrame | None, optional): The factor returns, one column per
                factor, at the frequency of the period. Defaults to None, the Fama and
                French five factors of the region.
            region (str, optional): The region of the Fama and French factors. Options are: "United States",
                "Developed", "Developed ex US", "Europe", "Japan", "Asia Pacific ex Japan", "North America".
                Defaults to "United States".
            period (str, optional): The frequency of the returns. Options are: "daily" (daily returns), "weekly"
                (weekly returns), "monthly" (monthly returns), "quarterly" (quarterly returns), "yearly" (yearly
                returns). Defaults to "daily".
            include_benchmark (bool, optional): Whether to include the benchmark as an
                asset. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per factor, Other and in total, the Exposure, Marginal
            Contribution, Risk Contribution and Percentage Contribution, on the periods in
            which the assets held and the factors all have a return.

        Notes:
        - Riskfolio-Lib's `Factors_Risk_Contribution` uses the same inputs with OLS loadings: the
          volatility uses the sample covariance (with $$n - 1$$ in the denominator) of the asset returns, annualized,
          and the other measures their historical returns.
        - The loadings come from `get_factor_loadings` and the marginal risk of the assets from
          `get_risk_contributions`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "JNJ", "XOM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.portfolio.get_factor_risk_contributions(
            weights={"AAPL": 0.4, "MSFT": 0.3, "JNJ": 0.2, "XOM": 0.1}
        )
        ```

        Which returns:

        | Factor   |   Exposure |   Marginal Contribution |   Risk Contribution |   Percentage Contribution |
        |:---------|-----------:|------------------------:|--------------------:|--------------------------:|
        | Mkt-RF   |     0.9376 |                  0.1727 |              0.1619 |                    0.873  |
        | SMB      |    -0.1694 |                 -0.0254 |              0.0043 |                    0.0232 |
        | HML      |    -0.1765 |                 -0.0437 |              0.0077 |                    0.0415 |
        | RMW      |     0.2806 |                  0.0337 |              0.0095 |                    0.051  |
        | CMA      |     0.1144 |                  0.0184 |              0.0021 |                    0.0113 |
        | Other    |            |                         |              0      |                    0      |
        | Total    |            |                         |              0.1855 |                    1      |
        """
        validate_alpha(alpha)
        resolved = self._get_held_weights(weights, period, include_benchmark)
        returns, factor_returns = self._align_factors(
            self._get_returns(period, include_benchmark, resolved.index.tolist()),
            self._get_factor_returns(period, factors, region),
        )
        assets = self._get_risk_contribution_table(
            resolved,
            returns,
            returns.cov() * self._get_periods_per_year(period, returns.index),
            risk_measure,
            alpha,
        )
        # A measure homogeneous of a higher order splits its Euler sum by that order, so
        # the factor contributions add up to the measure itself.
        marginal = assets["Marginal Contribution"] / (
            optimization_model.FINITE_DIFFERENCE_RISK_MEASURES.get(risk_measure, 1)
        )
        loadings = estimation_model.get_factor_loadings(
            returns, factor_returns, selection
        ).drop(columns="Intercept")
        table = optimization_model.get_factor_risk_contributions(
            resolved, loadings, marginal
        )
        table.index.name = "Factor"
        table.loc["Total"] = [
            np.nan,
            np.nan,
            table["Risk Contribution"].sum(),
            table["Percentage Contribution"].sum(),
        ]
        return self._round(table, rounding)

    @handle_errors
    def get_entropy_pooling(
        self,
        views: dict[str, float | tuple[str, float]] | None = None,
        volatility_views: dict[str, float | tuple[str, float]] | None = None,
        correlation_views: dict[str, float | tuple[str, float]] | None = None,
        ranking: list[str] | None = None,
        opinions: list[dict] | None = None,
        opinion_weights: list[float] | None = None,
        pooling: str = "linear",
        divergence_penalty: float = 0.0,
        output: str = "moments",
        period: str = "daily",
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Reweight the historical periods so that they agree with views on the assets, by Entropy
        Pooling (Meucci, 2008).

        Entropy Pooling turns views on the assets into a new set of probabilities for the historical periods. The
        probabilities are those closest to equal probabilities in relative entropy under which the views hold. The
        returns themselves stay as they were, so the posterior keeps the fat tails and co-movements of the history; only
        how much each period counts changes. The posterior expected returns and covariance matrix follow from the
        probabilities.

        Views are annualized, like those of the Black-Litterman model, and can be set on the expected return of an
        asset (an arithmetic return a year) or on the difference between the expected returns of two, on the
        volatility of an asset, on the correlation of two assets, and as a ranking of the expected returns from the
        highest to the lowest. A ranking view (Meucci, 2008) states only the order, not by how much: every asset's
        expected return under the new probabilities is at most that of the asset ranked above it. Each view is an
        equality or an inequality. The views on volatilities hold the expected returns found with the views on them,
        and the views on correlations hold both the expected returns and the volatilities, the sequential treatment of
        Meucci, Ardia and Keel (2011).

        The views of several experts can be pooled. Every expert's views give their own probabilities, which are
        combined with the weights of the experts, any weight left to sum to one going to the equal prior probabilities:
        linearly, as their weighted average (Stone, 1961), or logarithmically, as their weighted geometric average
        scaled to sum to one (Genest and Zidek, 1986). Optionally, an expert far from the consensus weighs less, by a
        penalty on the relative entropy of their probabilities to those of the consensus.

        Read the posterior probabilities against the equal prior, or the prior moments against the posterior ones: a
        view the history already supports changes them little, while a view it contradicts pushes the probability onto
        the periods that point the view's way. The posterior moments then rest on those periods, so a large change in an
        expected return or volatility after a view far from the history says more about the view than about the asset.

        For more information, see the following sources:

        - Meucci, A. (2008). "Fully Flexible Views: Theory and Practice." Risk, 21(10),
          97-102.
        - Meucci, A., Ardia, D. and Keel, S. (2011). "Fully Flexible Extreme Views." The
          Journal of Risk, 14(2), 39-49.
        - Stone, M. (1961). "The Opinion Pool." The Annals of Mathematical Statistics,
          32(4), 1339-1342.
        - Genest, C. and Zidek, J. V. (1986). "Combining Probability Distributions: A
          Critique and an Annotated Bibliography." Statistical Science, 1(1), 114-135.

        Also known as: fully flexible views, fully flexible probabilities.

        Referenced against:
        - skfolio, EntropyPooling: https://skfolio.org/generated/skfolio.prior.EntropyPooling.html
        - skfolio, OpinionPooling: https://skfolio.org/generated/skfolio.prior.OpinionPooling.html

        Args:
            views (dict[str, float | tuple[str, float]] | None, optional): The annualized expected return
                views, per asset or pair of assets: a number, or a pair such as (">=", 0.10) for an
                inequality, such as {"AAPL": 0.10} or {"AAPL-MSFT": 0.02} for the difference between two.
                Defaults to None.
            volatility_views (dict[str, float | tuple[str, float]] | None, optional): The annualized
                volatility views, per asset: a number, or a pair such as ("<=", 0.25). Defaults to None.
            correlation_views (dict[str, float | tuple[str, float]] | None, optional): The correlation
                views, per pair of assets: a number, or a pair such as (">=", 0.5). Defaults to None.
            ranking (list[str] | None, optional): Assets from the highest expected return
                to the lowest, at least two, such as ["XOM", "MSFT", "AAPL"]. Defaults to None.
            opinions (list[dict] | None, optional): The views of several experts to pool,
                instead of views, volatility_views, correlation_views and ranking: a list with a
                dictionary per expert with the keys "views", "volatility_views", "correlation_views"
                and "ranking". Defaults to None.
            opinion_weights (list[float] | None, optional): The weight of every opinion,
                summing to at most one. Defaults to None, equal weights.
            pooling (str, optional): How the opinions are pooled. Options are: "linear" (arithmetic mixture),
                "logarithmic" (geometric mixture). Defaults to "linear".
            divergence_penalty (float, optional): The penalty α on an opinion's relative
                entropy to the consensus. Defaults to 0.
            output (str, optional): Options are: "moments" (the prior and posterior expected return and volatility
                per asset), "covariance" (the posterior covariance matrix), "probabilities" (the prior and posterior
                probability of every period), "summary" (the relative entropy and the effective number of periods).
                Defaults to "moments".
            period (str, optional): The frequency of the returns. Options are: "daily" (daily returns), "weekly"
                (weekly returns), "monthly" (monthly returns), "quarterly" (quarterly returns), "yearly" (yearly
                returns). Defaults to "daily".
            include_benchmark (bool, optional): Whether to include the benchmark as an
                asset. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The output chosen: the expected returns (arithmetic averages
            times the number of periods in a year) and volatilities (annualized), the
            annualized covariance matrix, the probabilities, or the Relative Entropy,
            Effective Number of Scenarios (exp of the entropy of the probabilities, T for
            equal ones) and the number of Scenarios.

        Notes:
        - The posterior covariance is the probability-weighted covariance, the sum over the periods of $$p_t$$ times the
          outer product of $$r_t - mu$$ with itself, with $$mu = sum(t=1..T, p_t * r_t)$$, without a small-sample
          correction, the basis on which the views are imposed, so a volatility view comes back exactly. skfolio
          applies numpy's correction for weights, $$1 / (1 - sum(t=1..T, p_t^2))$$, on top, which raises
          the variance by about $$1 / T$$ (0.1% for daily data, 3% for 36 monthly returns).
        - The prior volatility is the sample standard deviation of the returns (with $$n - 1$$ in the denominator),
          as elsewhere in the Finance Toolkit. With equal probabilities the posterior's
          basis gives a volatility √((T - 1) / T) times the prior's, so without views
          the two columns differ by that factor.
        - With mean and volatility views the probabilities agree with skfolio's EntropyPooling
          to 1e-9; with correlation views the views are met here more tightly and the posterior
          lies at least as close to the prior (a lower relative entropy).
        - A ranking is the set of relative views ("MSFT-XOM": ("<=", 0)) that
          PortfolioAnalytics' meucci.ranking imposes, which takes the order from the lowest
          expected return to the highest. A ranking the history already follows leaves the
          probabilities equal.
        - The views take the same form as those of `get_black_litterman_weights`. They are applied in the order
          skfolio's EntropyPooling takes them, and the problem is solved through its dual with SciPy's L-BFGS-B.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "JNJ", "XOM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.portfolio.get_entropy_pooling(
            views={"AAPL": 0.05, "XOM-JNJ": (">=", 0.02)},
            volatility_views={"MSFT": 0.30},
        )
        ```

        Which returns:

        |      |   Prior Return |   Posterior Return |   Prior Volatility |   Posterior Volatility |
        |:-----|---------------:|-------------------:|-------------------:|-----------------------:|
        | AAPL |         0.1932 |             0.05   |             0.2786 |                 0.3151 |
        | MSFT |         0.2017 |             0.118  |             0.2571 |                 0.3    |
        | JNJ  |         0.0987 |             0.0698 |             0.1673 |                 0.1696 |
        | XOM  |         0.2911 |             0.264  |             0.2702 |                 0.2762 |
        """
        outputs = ("moments", "covariance", "probabilities", "summary")
        check_option("output", output, outputs)
        # Checked also for a single opinion, which is not pooled.
        check_option("pooling", pooling, estimation_model.POOLING_METHODS)
        returns = self._get_returns(period, include_benchmark)
        periods_per_year = self._get_periods_per_year(period, returns.index)

        if opinions:
            if views or volatility_views or correlation_views or ranking:
                raise InvalidArgumentError(
                    "Pass the views either directly or as opinions, not both."
                )
            probabilities = estimation_model.get_opinion_pooling(
                pd.concat(
                    [
                        estimation_model.get_opinion_entropy_pooling(
                            returns, opinion, periods_per_year
                        )
                        for opinion in opinions
                    ],
                    axis=1,
                ),
                opinion_weights,
                pooling,
                divergence_penalty,
            )
        else:
            probabilities = estimation_model.get_opinion_entropy_pooling(
                returns,
                {
                    "views": views,
                    "volatility_views": volatility_views,
                    "correlation_views": correlation_views,
                    "ranking": ranking,
                },
                periods_per_year,
            )

        weights = probabilities.to_numpy()
        prior = np.full(len(weights), 1 / len(weights))
        if output == "probabilities":
            table = pd.DataFrame(
                {"Prior Probability": prior, "Posterior Probability": weights},
                index=returns.index,
            )
        elif output == "summary":
            positive = weights[weights > 0]
            table = pd.DataFrame(
                {
                    "Relative Entropy": float(
                        np.sum(positive * np.log(positive * len(weights)))
                    ),
                    "Effective Number of Scenarios": float(
                        np.exp(-np.sum(positive * np.log(positive)))
                    ),
                    "Scenarios": len(weights),
                },
                index=["Entropy Pooling"],
            )
        else:
            covariance = pd.DataFrame(
                np.cov(returns.to_numpy(), rowvar=False, aweights=weights, bias=True),
                index=returns.columns,
                columns=returns.columns,
            )
            if output == "covariance":
                table = covariance * periods_per_year
            else:
                table = pd.DataFrame(
                    {
                        "Prior Return": returns.mean() * periods_per_year,
                        "Posterior Return": pd.Series(
                            weights @ returns.to_numpy(), index=returns.columns
                        )
                        * periods_per_year,
                        "Prior Volatility": returns.std() * np.sqrt(periods_per_year),
                        "Posterior Volatility": np.sqrt(
                            np.diag(covariance) * periods_per_year
                        ),
                    }
                )
        return self._round(table, rounding)

    @handle_errors
    @transform_result
    def get_return_contributions(
        self,
        weights: dict[str, float] | None = None,
        period: str = "monthly",
        include_benchmark: bool = False,
        rounding: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate how much each asset added to the portfolio's return in every period.

        Return contribution splits the portfolio's return into the part each asset added, so it shows which holdings
        drove the result of a week, month, quarter or year, and whether a good period came from one asset or from many.
        A strong return on a small weight adds little, which the returns of the assets alone hide.

        The formula for the return contributions is as follows:

        - c_{i,t} = w_{i,t-1} * r_{i,t}
        - R_t = sum(i=1..N, c_{i,t})
        - C_i = sum(t=1..T, c_{i,t} * prod(s=1..t-1, 1 + R_s))

        Where $$w_{i,t-1}$$ is the weight of asset i at the start of day t, $$r_{i,t}$$ its daily return, $$R_t$$ the
        portfolio's daily return, N the number of assets and T the number of days in the period. Over a longer period the
        daily contributions are carried by the growth of the portfolio since the period began, so $$C_i$$ is the
        contribution in money divided by the value at the start of the period, and the contributions add up to the
        compounded return of the portfolio (Bacon, 2008), the Portfolio column. Weights that sum to less than one hold the
        rest as cash at the risk free rate, and weights above one borrow the difference at it, which shows as a Cash
        column. With fixed weights (those given, or equal weights) the sample starts on the first day every asset held has
        a return; without weights, the weights of the Portfolio the Toolkit came from move from day to day as they did.

        A large positive contribution marks an asset that drove the period's return, through its weight, its return or
        both, and a negative one an asset that held it back. Summing an asset's contributions over the periods does not
        give its contribution over the whole range, as each period starts from the portfolio's value at that time; take
        a longer period instead. Compare the contributions with the risk contributions of the same weights: an asset
        that carries much of the risk but little of the return is a candidate to cut.

        Contribution is not attribution: it says what each asset added, not whether holding it was a good decision
        against a benchmark, which the allocation and selection effects of a Brinson attribution do. With fixed weights
        the portfolio is rebalanced to those weights every day, which a real portfolio is not, so the contributions
        differ from those of a buy-and-hold portfolio whose weights drift with the prices. The returns are those of the
        price data, in the currency of each listing.

        For more information, see the following sources:

        - Bacon, C. R. (2008). "Practical Portfolio Performance Measurement and Attribution." 2nd edition, Wiley,
          chapter 5.

        Also known as: contribution to return, return attribution by asset, performance
        contribution.

        Shares similar logic:
        - PerformanceAnalytics (R), to.period.contributions: https://github.com/cran/PerformanceAnalytics/blob/2.1.0/R/to.period.contributions.R#L45

        Args:
            weights (dict[str, float] | None, optional): The weight per asset; weights that sum to less than one hold the rest, 1 - Σw, as cash at the risk
                free rate, and weights above one borrow the difference at it
                (a Cash column). Defaults to None, which uses the weights of the Portfolio the
                Toolkit came from over time, or equal weights.
            period (str, optional): The period to add the contributions up over. Options are: "daily" (daily
                returns), "weekly" (weekly returns), "monthly" (monthly returns), "quarterly" (quarterly returns),
                "yearly" (yearly returns). Defaults to "monthly".
            include_benchmark (bool, optional): Whether to include the benchmark as an
                asset. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            transform (str | list[str] | None, optional): Time series steps applied to the result in order,
                such as "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), along the dates of each series. A window needs that many
                periods of the result, so its first periods are empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per period the contribution of every asset held and the
            Portfolio return, compounded within the period.

        Notes:
        - The contributions follow PerformanceAnalytics' to.period.contributions of the daily
          contributions; with given weights these are rebalanced every day, not left to drift.
        - With fixed weights (given, or equal ones) the periods start on the first day on
          which every asset held has a return, so an asset that was not listed yet does not
          count as a return of 0, as in `get_portfolio_risk_metrics`. Within the sample a day
          on which an asset has no return (it did not trade) is a contribution of 0.
        - The weights are the latest weights of the Portfolio the Toolkit came from, as they moved from day to day,
          or, when weights are given (or there is no Portfolio), those weights restored every day.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "JNJ", "XOM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.portfolio.get_return_contributions(
            weights={"AAPL": 0.4, "MSFT": 0.3, "JNJ": 0.2, "XOM": 0.1}, period="yearly"
        )
        ```

        Which returns:

        | Date   |    AAPL |    MSFT |     JNJ |     XOM |   Portfolio |
        |:-------|--------:|--------:|--------:|--------:|------------:|
        | 2021   |  0.1698 |  0.1574 |  0.0289 |  0.0514 |      0.4074 |
        | 2022   | -0.1049 | -0.0914 |  0.0105 |  0.0655 |     -0.1204 |
        | 2023   |  0.1833 |  0.1649 | -0.0136 | -0.0046 |      0.3301 |
        | 2024   |  0.1263 |  0.0396 | -0.0087 |  0.0116 |      0.1689 |
        | 2025   |  0.0598 |  0.04   |  0.0889 |  0.0187 |      0.2074 |
        """
        check_period(period, PERIODS_PER_YEAR)
        resolved = self._get_held_weights(weights, "daily", include_benchmark)
        assets = resolved.index.tolist()
        fixed_weights = not (weights is None and self._portfolio_weights)
        if not fixed_weights:
            assets = self._get_loaded_assets("daily", include_benchmark)
        # The first day of the data has no return, as there is no close before it.
        returns = (
            self._historical_data["daily"]["Return"]
            .iloc[1:]
            .loc[self._start_date : self._end_date, assets]
            .dropna(how="all")
        )
        if fixed_weights:
            # Fixed weights hold every asset from the first day, which an asset that is not
            # listed yet cannot be; as in get_portfolio_risk_metrics, the sample starts on the
            # first day every asset held has a return, rather than counting the days before
            # its listing as returns of 0. Days without a trade later on stay a return of 0.
            complete = returns.notna().all(axis=1)
            if not complete.any():
                raise ValueError("No day has a return for every asset held.")
            returns = returns.loc[complete.idxmax() :]
        held = self._get_weights_over_time(weights, "daily", assets, returns.index)
        daily = (held * returns.fillna(0)).loc[:, (held != 0).any()]
        cash = 1 - float(resolved.sum())
        if fixed_weights and abs(cash) > WEIGHT_SUM_TOLERANCE:
            # The rest of the weights earns the risk free rate, or costs it when borrowed.
            daily["Cash"] = (
                cash
                * self._get_risk_free_rate("daily", returns.index)
                / self._get_periods_per_year("daily", returns.index)
            )
        table = attribution_model.get_period_contributions(
            daily, self._historical_data[period]["Return"].index.freq
        )
        table.index.name = "Date"
        return self._round(table, rounding)
