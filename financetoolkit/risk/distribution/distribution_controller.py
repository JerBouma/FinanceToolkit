"""Distribution Risk Module"""

__docformat__ = "google"

from typing import Literal

import numpy as np
import pandas as pd

from financetoolkit.helpers import calculate_per_window, handle_portfolio
from financetoolkit.risk import risk_model
from financetoolkit.risk.distribution import dispersion_model, fractal_model
from financetoolkit.risk.helpers import check_rolling
from financetoolkit.utilities.dataframe_model import filter_shown_columns
from financetoolkit.utilities.error_model import (
    InvalidArgumentError,
    check_option,
    check_period,
    handle_errors,
    validate_alpha,
)
from financetoolkit.utilities.sources_model import track_sources
from financetoolkit.utilities.statistics_model import (
    apply_rounding,
    finalize_dataset,
    whole_range_period,
)

# ruff: noqa: E501


@filter_shown_columns
@track_sources
@whole_range_period
class DistributionRisk:
    """
    The shape of the return distribution: variance, skewness, kurtosis, central and partial moments, L-moments, the Gini mean difference, the tail Gini, range measures, the worst realization, the Hill estimator, the tail ratio, the mean absolute deviation, the coefficient of variation, autocorrelation, the significance of a move, and memory, fractal and chaos measures: the Hurst exponent (generalized, rescaled range, detrended fluctuation), the fractal dimension (Higuchi, Katz, Petrosian), the correlation dimension and the Lyapunov exponent.
    """

    @handle_portfolio
    @handle_errors
    def get_tail_ratio(
        self,
        period: str | None = None,
        alpha: float = 0.05,
        within_period: bool = False,
        rolling: int | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Tail Ratio: how large the best returns of an investment portfolio or asset are
        compared with its worst returns.

        The Tail Ratio compares the right (gain) tail of the return distribution with the left (loss) tail: how large
        the best returns are compared with the worst returns at the same distance from the centre. It answers whether
        the good days of an asset are bigger than its bad days, a question the volatility cannot answer, as it treats
        both tails alike.

        The formula for the Tail Ratio is as follows:

        - Tail Ratio = abs(Quantile(Returns, 1 - alpha)) / abs(Quantile(Returns, alpha))

        Where $$alpha$$ is the share of returns in each tail, 0.05 by default, so Quantile(Returns, $$1 - alpha$$) is the
        return that the best $$alpha$$ share of the returns lies above (the 95th percentile) and
        $$Quantile(Returns, alpha)$$ the one that the worst $$alpha$$ share lies below (the 5th percentile). The quantiles
        interpolate linearly between the two nearest returns. By default the ratio runs over all daily returns in the date
        range; it can also be taken within each period or over a rolling window of the chosen period's returns.

        A Tail Ratio above 1 indicates that best-case gains outsize worst-case losses, below 1 that the losses in the
        tail are the larger. Cont (2001) lists a gain/loss asymmetry among the stylized facts of stock prices and
        indices, large drawdowns but not equally large upward movements, which pulls the ratio below 1. A strategy that
        buys options tends to score above 1 and one that sells them below 1. Compare it with the skewness, which weighs
        every return, and with the Rachev ratio, which compares the averages beyond the two quantiles rather than the
        quantiles themselves.

        The ratio measures where the tails start, not how far they reach: the 5th percentile is the same whether the
        worst day beyond it was a loss of 5% or of 20%, so a crash barely moves it, which the Conditional Value at Risk
        and the worst realization pick up. Taking absolute values makes the ratio meaningless when both quantiles have
        the same sign, as for an asset whose returns are almost all positive, where the 5th percentile is a small gain.
        A drift in the returns shifts both quantiles: a strong positive mean raises the ratio even with symmetric swings
        around it. It depends on the frequency and on alpha, so compare ratios at the same settings over the same dates.
        The ratio is defined in the performance libraries (empyrical, quantstats) rather than in a paper.

        For more information, see the following paper:

        - Cont, R. (2001). "Empirical Properties of Asset Returns: Stylized Facts and Statistical Issues." Quantitative
          Finance, 1(2), 223-236.
          https://doi.org/10.1080/713665670

        Shares similar logic:
        - empyrical, tail_ratio: https://github.com/quantopian/empyrical/blob/0.5.5/empyrical/stats.py#L1501
        - quantstats, tail_ratio: https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L2192

        Args:
            period (str, optional): The data frequency for returns. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "daily".
            alpha (float, optional): The percentile used to define each tail (e.g., 0.05 uses the 5th and
            95th percentile). Defaults to 0.05.
            within_period (bool, optional): Whether to calculate the Tail Ratio within the specified period or
            for the entire period. Thus whether to look at the Tail Ratio within a specific year (if period =
            'yearly') or look at the entirety of all years. Defaults to False.
            Note that this requires intraday data when period = 'daily', since a
            single day only nests observations when intraday data was fetched.
            rolling (int, optional): The rolling window size to use for the calculation. If set, the Tail
            Ratio is calculated over a rolling window of this many periods across the full return history
            instead of per `period`. At least 2. Defaults to None.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the Tail Ratio values over time.
            Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.Series: Tail Ratio values with time as the index.

        Notes:
        - The quantiles interpolate linearly, and a left-tail quantile of 0 gives NaN.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["QQQ", "TLT", "GLD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.risk.get_tail_ratio(period="yearly", within_period=True)
        ```

        Which returns:

        |      |    QQQ |    TLT |    GLD |   Benchmark |
        |:-----|-------:|-------:|-------:|------------:|
        | 2021 | 0.9646 | 1.0836 | 0.7734 |      1.1304 |
        | 2022 | 0.9109 | 0.8904 | 1.0385 |      0.9524 |
        | 2023 | 1.2227 | 1.1695 | 1.1281 |      1.0466 |
        | 2024 | 0.9029 | 0.8128 | 1.072  |      0.9091 |
        | 2025 | 0.8622 | 1.104  | 1.2495 |      0.93   |
        """
        validate_alpha(alpha)
        period = period if period else "daily"

        check_period(
            period, ["daily", "weekly", "monthly", "quarterly", "yearly", "all"]
        )
        check_rolling(rolling, self._historical_data, period)
        if (
            period == "daily"
            and within_period
            and self._historical_data["intraday"].empty
        ):
            raise InvalidArgumentError(
                "Intraday data is required for within-period daily calculations. Either set "
                "within_period=False or initialise the Toolkit with an intraday_period."
            )
        if growth and not within_period and not rolling:
            raise InvalidArgumentError(
                "Growth calculations need one value per period, while "
                "within_period=False produces a single value for the entire period. "
                "Set within_period=True to calculate growth."
            )

        if rolling:
            returns = self._historical_data[period]["Return"]
            tail_ratio = risk_model.get_tail_ratio(returns, alpha, window=rolling)
        else:
            returns = self._get_returns(period, within_period)

            tail_ratio = risk_model.get_tail_ratio(returns, alpha)

        if rolling or within_period:
            tail_ratio = tail_ratio.loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=tail_ratio,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            apply_slice=False,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_skewness(
        self,
        period: str | None = None,
        within_period: bool = False,
        rolling: int | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the skewness: how asymmetric the returns of an investment portfolio or asset are,
        negative when the large deviations from the mean are losses.

        Skewness measures the asymmetry of the distribution of returns: whether the returns are skewed towards the
        positive or the negative side of the mean. A negative skewness means that the large deviations from the mean are
        losses, a positive one that they are gains. It shows the part of the risk that the volatility leaves out, the
        shape of the tails and the potential outliers, and so answers whether an asset tends to surprise on the downside
        or on the upside.

        The formula for the skewness is as follows:

        - Skewness = n / ((n - 1) * (n - 2)) * sum(t=1..n, ((Return_t - Mean) / Std)^3)

        Where n is the number of returns, Mean their average and Std the sample standard deviation (with $$n - 1$$ in the
        denominator). This is the bias-adjusted sample skewness (G1), one of the three
        estimators Joanes and Gill (1998) compare. By default it runs over all daily returns in the date range; it can
        also be taken within each period or over a rolling window of the chosen period's returns (at least 3).

        A normal distribution has a skewness of 0. Cont (2001) lists negatively skewed returns of stock indices among
        the stylized facts of asset returns, the gain/loss asymmetry of crashes without equally large rallies, while an
        option buyer or a trend follower tends to show positive skewness. Investors care about it: Kraus and
        Litzenberger (1976) and Harvey and Siddique (2000) find that assets which make a portfolio more negatively
        skewed have to offer a higher expected return, so skewness is priced. Two assets with the same mean and
        volatility are not equally risky if one has a strongly negative skewness.

        The skewness rests on the cube of the deviations, so a single extreme return can set its sign: one crash day
        turns a year of otherwise symmetric returns strongly negative, and the estimate from a year of daily returns has
        a wide margin of error. The skewness of daily returns can differ in size and even sign from that of monthly
        returns of the same asset, so compare it at the same frequency. It does not say how large the tail losses are in
        return terms, which the Conditional Value at Risk does. The kurtosis, the Skewness-Kurtosis ratio, the
        Cornish-Fisher Value at Risk and the Adjusted Sharpe ratio build on it, and the idiosyncratic skewness takes the
        skewness of the part of the returns the market does not explain.

        For more information, see the following sources:

        - Joanes, D.N. and Gill, C.A. (1998). "Comparing Measures of Sample Skewness and Kurtosis." Journal of the Royal
          Statistical Society: Series D (The Statistician), 47(1), 183-189.
          https://doi.org/10.1111/1467-9884.00122
        - Kraus, A. and Litzenberger, R.H. (1976). "Skewness Preference and the Valuation of Risk Assets." The Journal
          of Finance, 31(4), 1085-1100.
          https://doi.org/10.1111/j.1540-6261.1976.tb01961.x
        - Harvey, C.R. and Siddique, A. (2000). "Conditional Skewness in Asset Pricing Tests." The Journal of Finance,
          55(3), 1263-1295.
          https://doi.org/10.1111/0022-1082.00247
        - Cont, R. (2001). "Empirical Properties of Asset Returns: Stylized Facts and Statistical Issues." Quantitative
          Finance, 1(2), 223-236.
          https://doi.org/10.1080/713665670

        Also known as: third standardized moment.

        Shares similar logic:
        - scipy, skew: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.skew.html

        Args:
            period (str, optional): The data frequency for returns. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "daily".
            within_period (bool, optional): Whether to calculate the skewness within the specified period or for the
            entire period. Thus whether to look at the skewness within a specific year (if period = 'yearly') or look
            at the entirety of all years. Defaults to False.
            Note that this requires intraday data when period = 'daily', since a
            single day only nests observations when intraday data was fetched.
            rolling (int, optional): The rolling window size to use for the calculation. If set, skewness is
            calculated over a rolling window of this many periods across the full return history instead of
            per `period`. At least 3. Defaults to None.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the skewness values over time.
            Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.Series: Skewness values with time as the index.

        Notes:
        - Returns that do not vary (a constant price, such as a suspended stock) have no skewness and give NaN.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["NFLX", "DIS", "WBD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.risk.get_skewness(period="yearly", within_period=True)
        ```

        Which returns:

        |      |    NFLX |     DIS |     WBD |   Benchmark |
        |:-----|--------:|--------:|--------:|------------:|
        | 2021 |  1.8966 |  0.2848 | -2.1536 |     -0.3334 |
        | 2022 | -2.1029 | -0.5086 | -0.0126 |      0.0454 |
        | 2023 |  1.5636 | -0.2155 | -0.42   |     -0.0206 |
        | 2024 |  0.872  |  0.7012 |  0.6324 |     -0.5242 |
        | 2025 | -0.2855 |  0.6672 |  1.9711 |      1.5069 |
        """
        period = period if period else "daily"

        check_period(
            period, ["daily", "weekly", "monthly", "quarterly", "yearly", "all"]
        )
        check_rolling(rolling, self._historical_data, period, 3)
        if (
            period == "daily"
            and within_period
            and self._historical_data["intraday"].empty
        ):
            raise InvalidArgumentError(
                "Intraday data is required for within-period daily calculations. Either set "
                "within_period=False or initialise the Toolkit with an intraday_period."
            )
        if growth and not within_period and not rolling:
            raise InvalidArgumentError(
                "Growth calculations need one value per period, while "
                "within_period=False produces a single value for the entire period. "
                "Set within_period=True to calculate growth."
            )

        if rolling:
            returns = self._historical_data[period]["Return"]
            skewness = risk_model.get_skewness(returns, window=rolling)
        else:
            returns = self._get_returns(period, within_period)

            skewness = risk_model.get_skewness(returns)

        if rolling or within_period:
            skewness = skewness.loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=skewness,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            apply_slice=False,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_kurtosis(
        self,
        period: str | None = None,
        within_period: bool = False,
        fisher: bool = False,
        rolling: int | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the kurtosis: how heavy the tails of the returns of an investment portfolio or asset
        are, how likely extreme returns are compared with a normal distribution.

        Kurtosis measures the tailedness of the distribution of returns: whether the returns have fatter or thinner
        tails than a normal distribution. A high kurtosis reveals extreme outliers or heavy tails in the returns, the
        potential for rare but significant events that the volatility alone does not show.

        Pearson's kurtosis is 3 for a normal distribution. Fisher's definition subtracts the 3 and gives the excess
        kurtosis, which is 0 for a normal distribution.

        The formula for the kurtosis is as follows:

        - Kurtosis = Excess Kurtosis + 3
        - Excess Kurtosis = n * (n + 1) / ((n - 1) * (n - 2) * (n - 3)) * sum(t=1..n, z_t^4) - 3 * (n - 1)^2 / ((n - 2)
          * (n - 3))
        - z_t = (Return_t - Mean) / Std

        Where n is the number of returns, Mean their average and Std the sample standard deviation (with $$n - 1$$ in the
        denominator). This is the bias-adjusted sample excess kurtosis (G2).

        Within a single year one exceptional day (an earnings shock, a market-wide gap) can push the kurtosis of daily
        returns far up, so a high value can reflect one event rather than a persistently fat-tailed distribution.

        Also known as: excess kurtosis.

        Shares similar logic:
        - scipy, kurtosis: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.kurtosis.html

        Args:
            period (str, optional): The data frequency for returns. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "daily".
            within_period (bool, optional): Whether to calculate the kurtosis within the specified period or for the
            entire period. Thus whether to look at the kurtosis within a specific year (if period = 'yearly') or look
            at the entirety of all years. Defaults to False.
            Note that this requires intraday data when period = 'daily', since a
            single day only nests observations when intraday data was fetched.
            fisher (bool, optional): Whether to use Fisher's definition of kurtosis (kurtosis = 0.0
            for a normal distribution). Defaults to False.
            rolling (int, optional): The rolling window size to use for the calculation. If set, kurtosis is
            calculated over a rolling window of this many periods across the full return history instead of
            per `period`. At least 4. Defaults to None.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the kurtosis values over time.
            Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.Series: Kurtosis values with time as the index.

        Notes:
        - Returns that do not vary (a constant price, such as a suspended stock) have no kurtosis and give NaN.
        - By default the result is Pearson's kurtosis; Fisher's definition returns the Excess Kurtosis.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["BTCUSD", "ETHUSD", "SOLUSD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.risk.get_kurtosis(period="yearly", within_period=True, fisher=True)
        ```

        Which returns:

        |      |   BTCUSD |   ETHUSD |   SOLUSD |   Benchmark |
        |:-----|---------:|---------:|---------:|------------:|
        | 2021 |   1.6215 |   3.5555 |   2.46   |      2.5374 |
        | 2022 |   4.0666 |   2.545  |   6.8965 |      2.359  |
        | 2023 |   3.2756 |   2.4865 |   5.3817 |      1.416  |
        | 2024 |   1.9522 |   4.0366 |   0.2918 |      3.8134 |
        | 2025 |   2.3709 |   4.0428 |   4.1957 |     45.0722 |
        """
        period = period if period else "daily"

        check_period(
            period, ["daily", "weekly", "monthly", "quarterly", "yearly", "all"]
        )
        check_rolling(rolling, self._historical_data, period, 4)
        if (
            period == "daily"
            and within_period
            and self._historical_data["intraday"].empty
        ):
            raise InvalidArgumentError(
                "Intraday data is required for within-period daily calculations. Either set "
                "within_period=False or initialise the Toolkit with an intraday_period."
            )
        if growth and not within_period and not rolling:
            raise InvalidArgumentError(
                "Growth calculations need one value per period, while "
                "within_period=False produces a single value for the entire period. "
                "Set within_period=True to calculate growth."
            )

        if rolling:
            returns = self._historical_data[period]["Return"]
            kurtosis = risk_model.get_kurtosis(returns, fisher=fisher, window=rolling)
        else:
            returns = self._get_returns(period, within_period)

            kurtosis = risk_model.get_kurtosis(returns, fisher=fisher)

        if rolling or within_period:
            kurtosis = kurtosis.loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=kurtosis,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            apply_slice=False,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_hill_estimator(
        self,
        period: str | None = None,
        within_period: bool = False,
        k: int | float = 0.1,
        tail: str = "left",
        method: Literal["hill", "pickands", "moment"] = "hill",
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the Hill Estimator of the tail index of returns: how heavy the tail of each asset's
        return distribution is, smaller for a heavier tail.

        Hill's estimator measures how heavy the tail of a return distribution is through the tail index, and the
        Pickands and Moment Estimators do the same in other ways. The tail index is how fast the probability of an
        extreme return falls as the return gets more extreme. Financial returns have fat tails: crashes and spikes occur
        far more often than the normal distribution allows, and the sample skewness and kurtosis say little about how
        fat, as a handful of observations dominate them and the population values need not even exist. Extreme value
        theory describes the tail with a power law instead, in which the probability of a loss larger than x falls as x
        to the power minus alpha, the tail index. Its reciprocal $$xi = 1 / alpha$$ is the shape of the tail, the
        extreme value index: a positive shape is a heavy, power-law tail (as in the Student-t distribution), a shape of
        0 a thin tail that falls exponentially (as in the normal distribution) and a negative shape a tail with an end
        point. The estimators use only the k largest losses, the order statistics of the tail, so they describe the tail
        without assuming a distribution for the rest of the returns.

        The smaller the tail index, the heavier the tail: every moment of an order at or above the tail index is
        infinite, so with a tail index below 4 the kurtosis does not exist and below 2 not even the variance. For
        daily stock returns the tail index typically lies between about 2 and 5 (Cont, 2001), while the normal
        distribution has an infinite tail index. Every estimate depends on k: a small k is noisy and a large k pulls
        in returns from the centre of the distribution, so the estimate is plotted against a range of k (a Hill plot)
        and read where it is stable.

        The Hill Estimator, introduced by Bruce Hill in 1975, is the maximum likelihood estimator of the shape of a
        power-law tail: the average log distance of the k largest losses from the threshold where the tail starts. For a
        heavy tail it is more precise than the Pickands and Moment Estimators, but it assumes a positive shape and changes
        when all returns are shifted by a constant.

        The formula for the Hill Estimator starts from the shape of the tail, the average log ratio of the k largest
        losses $$X_1$$ to $$X_k$$, from the largest down, to the threshold $$X_{k+1}$$, the next largest loss:

        - Hill Shape = sum(i=1..k, ln(X_i) - ln(X_{k+1})) / k

        The tail index is the reciprocal of the shape, and its large-sample standard error falls with the square root
        of the number of losses k:

        - Hill Tail Index = 1 / Hill Shape
        - Standard Error = Hill Tail Index / sqrt(k)

        Where $$X_i$$ is the i-th largest strictly positive loss (the negated return, or the return itself for the right
        tail). A lower Hill Tail Index than that of another asset means more frequent extreme losses for the same k.
        For a tail that is not a power law (a shape of 0 or below) the Hill Estimator still reports a positive shape,
        which the Moment Estimator avoids.

        The Pickands Estimator, introduced by James Pickands in 1975, estimates the shape of the tail from three order
        statistics only, the k-th, 2k-th and 4k-th largest losses, by how fast the gaps between them shrink. It holds
        for every type of tail, also for a thin tail and a tail with an end point, and it does not change when the
        losses are shifted or rescaled.

        The formula for the Pickands Estimator compares the gap between the k-th and the 2k-th largest loss with the
        gap between the 2k-th and the 4k-th largest, with $$X_i$$ the i-th largest strictly positive loss (the negated
        return, or the return itself for the right tail):

        - Pickands Shape = ln((X_k - X_{2k}) / (X_{2k} - X_{4k})) / ln(2)

        For a positive shape $$xi$$ the tail index is its reciprocal, and the large-sample standard error of the shape
        falls with the square root of k:

        - Tail Index = 1 / xi if xi > 0
        - Pickands Standard Error = abs(xi) * sqrt(2^(2 * xi + 1) + 1) / (2 * abs(2^xi - 1) * ln(2) * sqrt(k))

        It needs at least 4k losses and rests on three of them, so it is much noisier than the Hill Estimator; it is
        mostly of use to check the type of tail, a heavy tail for a positive shape and a thin or bounded one for a
        shape of 0 or below.

        The Moment Estimator of Dekkers, Einmahl and de Haan (1989) extends the Hill Estimator with the second moment
        of the same log ratios, which corrects it for tails that are not heavy: it holds for every sign of the shape
        while keeping much of the precision of the Hill Estimator.

        The formula for the Moment Estimator starts from the first two moments $$M_j$$ ($$j = 1$$, 2) of the log ratios of
        the k largest losses $$X_1$$ to $$X_k$$, from the largest down, to the threshold $$X_{k+1}$$, the next largest
        loss, with the losses
        the strictly positive negated returns (or the returns themselves for the right tail):

        - M_j = sum(i=1..k, (ln(X_i) - ln(X_{k+1}))^j) / k

        The first moment $$M_1$$ is the Hill shape, and the second term corrects it with the ratio of the squared first
        moment to the second:

        - Moment Shape = M_1 + 1 - 0.5 / (1 - M_1^2 / M_2)

        For a positive shape $$xi$$ the tail index is its reciprocal, and the large-sample standard error of the shape
        falls with the square root of k:

        - Tail Index = 1 / xi if xi > 0
        - Moment Standard Error = sqrt(1 + xi^2) / sqrt(k) if xi > 0

        For a heavy tail it lies close to the Hill Estimator; a shape around 0 or below, where the Hill Estimator
        still reports a positive one, points to a tail that is not a power law.

        For more information, see the following sources:

        - Hill Estimator: Hill, B.M. (1975). "A Simple General Approach to Inference About the Tail of a
        Distribution." The Annals of Statistics, 3(5), 1163-1174.
        - Pickands Estimator: Pickands, J. (1975). "Statistical Inference Using Extreme Order Statistics." The Annals
        of Statistics, 3(1), 119-131.
        - Moment Estimator: Dekkers, A.L.M., Einmahl, J.H.J. and de Haan, L. (1989). "A Moment Estimator for the Index
        of an Extreme-Value Distribution." The Annals of Statistics, 17(4), 1833-1855.
        - Pickands Estimator, Moment Estimator: de Haan, L. and Ferreira, A. (2006). "Extreme Value Theory: An
        Introduction." Springer, chapter 3.
        - Hill Estimator: Cont, R. (2001). "Empirical Properties of Asset Returns: Stylized Facts and Statistical
        Issues." Quantitative Finance, 1(2), 223-236.

        Also known as:
        - Hill Estimator: Hill tail index estimator, Hill's estimator
        - Pickands Estimator: Pickands' estimator, Pickands tail estimator
        - Moment Estimator: Dekkers-Einmahl-de Haan estimator, DEdH estimator, moment tail estimator

        Args:
            period (str, optional): The data frequency for returns. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "daily".
            within_period (bool, optional): Whether to calculate the estimator within the specified period
            or for the entire period. Defaults to False.
            Note that this requires intraday data when period = 'daily', since a
            single day only nests observations when intraday data was fetched.
            k (int | float, optional): The number of upper order statistics to use. If a float in (0, 1)
            it is interpreted as the fraction of the strictly positive observations to use. A period
            without such observations reports NaN with 0 observations used. Defaults to 0.1 (the top 10%).
            tail (str, optional): Which tail to estimate. Options are: "left" (the loss tail), "right" (the
            gain tail). Defaults to "left".
            method (str, optional): The estimator. Options are: "hill" (Hill Estimator), "pickands" (Pickands
            Estimator), "moment" (Moment Estimator, of Dekkers, Einmahl and de Haan). Defaults to "hill".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to
            None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The tail index, the shape parameter, the Standard Error and the number of
            order statistics used, per asset, with the rows named after the estimator.

        Notes:
        - The losses X are the negated returns for tail="left" and the returns for tail="right", and only the
        strictly positive ones count, so for the left tail only days with a loss contribute. The number of order
        statistics k is `k` when it is an integer, or that fraction of the strictly positive values, rounded down
        with a minimum of 1.
        - The Standard Error is that of the tail index for the Hill Estimator and that of the shape for the
        Pickands and Moment Estimators. The tail index is NaN for a shape of 0 or below, and the Pickands
        Estimator is NaN with fewer than 4k strictly positive values.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["BTCUSD", "^GSPC", "GCUSD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.risk.get_hill_estimator(k=60)
        ```

        Which returns:

        |                       |   BTCUSD |   ^GSPC |   GCUSD |   Benchmark |
        |:----------------------|---------:|--------:|--------:|------------:|
        | Hill Tail Index       |   3.4392 |  2.9068 |  3.0565 |      2.7613 |
        | Hill Shape (xi)       |   0.2908 |  0.344  |  0.3272 |      0.3621 |
        | Standard Error        |   0.444  |  0.3753 |  0.3946 |      0.3565 |
        | Observations Used (k) |  60      | 60      | 60      |     60      |
        """
        period = period if period else "daily"

        check_period(
            period, ["daily", "weekly", "monthly", "quarterly", "yearly", "all"]
        )
        if (
            period == "daily"
            and within_period
            and self._historical_data["intraday"].empty
        ):
            raise InvalidArgumentError(
                "Intraday data is required for within-period daily calculations. Either set "
                "within_period=False or initialise the Toolkit with an intraday_period."
            )

        returns = self._get_returns(period, within_period)

        result = risk_model.get_hill_estimator(returns, k=k, tail=tail, method=method)

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    @handle_portfolio
    @handle_errors
    def get_return_distribution(
        self,
        period: str | None = None,
        bin_width: float = 0.01,
        relative: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the Return Distribution: how many of each asset's returns fall in each bin of
        equal width, the table behind a histogram of the returns.

        The return distribution counts how many of an asset's returns fall in each bin of equal width, the table behind
        a histogram of the returns. It shows the shape that the summary statistics (Volatility, Skewness, Kurtosis)
        condense into single numbers: whether the returns cluster around zero, lean to one side or have a few far out in
        the tails. Mandelbrot (1963) and Fama (1965) first showed with such frequency distributions that price changes
        have far more mass in the centre and in the tails than a normal distribution allows.

        The bins are centred on multiples of the width, so with a width of 0.02 (two percentage points) they are centred
        on ..., -0.02, 0, 0.02, ..., each running from half a width below its centre to half a width above it. Every bin
        between the lowest and the highest return is listed, also when it is empty, so the table plots directly as a
        histogram.

        The formula for the Return Distribution is as follows:

        - Bin = floor(Return / Bin Width + 0.5)
        - Bin Center = Bin * Bin Width
        - Relative Count = Count / n

        Where Bin is the bin of a return, Bin Width the width of a bin (0.01 by default), Count the number of returns in
        the bin and n the asset's number of returns. The counts run over all returns of the chosen frequency (daily by
        default) in the date range, and the relative counts are each bin's share of the asset's returns, which compares
        assets with histories of different length.

        Read the table from the centre out: a tall, narrow centre with long tails on both sides is the fat-tailed,
        peaked shape Cont (2001) describes as a stylized fact of asset returns, and more mass in the far left bins than
        in the far right ones is negative skewness. For assets with different volatility, the relative counts at the
        same width compare their spread directly: a calm bond fund puts almost all its returns in the bins around zero,
        a volatile stock spreads them wide.

        The bin width shapes what the table shows: too wide and the tails merge with the centre, too narrow and a year
        of daily returns leaves most bins nearly empty and the shape becomes noise. A single crash day shows as one
        isolated count far out, easy to miss in a table but the most important row for risk. The table pools all
        returns, so it hides when they happened: two assets can have the same distribution while one had its losses
        spread out and the other all in one month. The skewness, kurtosis, Value at Risk and normality tests summarize
        the same distribution.

        For more information, see the following papers:

        - Mandelbrot, B. (1963). "The Variation of Certain Speculative Prices." The Journal of Business, 36(4), 394-419.
          https://doi.org/10.1086/294632
        - Fama, E.F. (1965). "The Behavior of Stock-Market Prices." The Journal of Business, 38(1), 34-105.
          https://doi.org/10.1086/294743
        - Cont, R. (2001). "Empirical Properties of Asset Returns: Stylized Facts and Statistical Issues." Quantitative
          Finance, 1(2), 223-236.
          https://doi.org/10.1080/713665670

        Also known as: return histogram, frequency distribution of returns.

        Referenced against:
        - scipy, binned_statistic (statistic="count"): https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binned_statistic.html

        Args:
            period (str, optional): The data frequency for returns. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly". Defaults to "daily".
            bin_width (float, optional): The width of each bin as a return, e.g. 0.02 for two percentage
                points. Defaults to 0.01.
            relative (bool, optional): Whether to give each bin's share of the asset's returns instead of the
                count. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None,
                which uses the rounding of the Toolkit (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The count (or share) of returns per bin centre (rows) and asset (columns),
            from the bin of the lowest return to that of the highest, empty bins between them included.

        Notes:
        - With relative, the result is the Relative Count.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["VTI", "BND"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.risk.get_return_distribution(period="weekly", bin_width=0.02)
        ```

        Which returns:

        |   Bin Center |   VTI |   BND |   Benchmark |
        |-------------:|------:|------:|------------:|
        |        -0.1  |     1 |     0 |           1 |
        |        -0.08 |     0 |     0 |           0 |
        |        -0.06 |     4 |     0 |           3 |
        |        -0.04 |    11 |     0 |          13 |
        |        -0.02 |    59 |    27 |          53 |
        |         0    |    90 |   210 |          93 |
        |         0.02 |    70 |    23 |          76 |
        |         0.04 |    16 |     0 |          14 |
        |         0.06 |     9 |     0 |           7 |
        """
        period = period if period else "daily"

        check_period(period, ["daily", "weekly", "monthly", "quarterly", "yearly"])

        return apply_rounding(
            dispersion_model.get_return_histogram(
                self._get_returns(period, within_period=False), bin_width, relative
            ),
            rounding if rounding is not None else self._rounding,
        )

    @handle_portfolio
    @handle_errors
    def get_variance(
        self,
        period: str | None = None,
        rolling: int | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the variance: how widely the daily returns of an investment portfolio or asset spread
        around their mean in each period.

        Variance measures the spread or dispersion of returns around their mean, the average squared deviation. It is
        the risk measure of Markowitz's portfolio theory (1952): the variance of a portfolio follows from the variances
        of its holdings and their covariances, which is what makes diversification something that can be calculated.

        The formula for the variance is as follows:

        - Variance = var(Daily Return) * Trading Days per Period

        Where var is the sample variance (with $$n - 1$$ in the denominator) of the daily returns within the period,
        scaled to the length of the period by the number of trading days per period. So the yearly variance is the
        variance of the daily returns within the year times the number of trading days in it. With a rolling window it is
        the variance of the last returns of the chosen period instead, such as the last twelve monthly returns, without
        scaling.

        A higher variance indicates more variability in the returns, a lower variance returns closer to the mean. The
        square root of the variance is the volatility, which is in the same unit as the returns and easier to read: a
        yearly variance of 0.04 is a volatility of 0.2, or 20%. The variance is the one that adds up: the variances of
        independent returns sum, which is why scaling to a longer period multiplies the variance by the number of days,
        and why portfolio variance is a weighted sum of variances and covariances.

        Scaling the daily variance with the number of days assumes independent returns with a constant variance.
        Volatility clusters, so a period with a turbulent month has a higher variance than its calm days suggest, and
        serially correlated returns make the scaled figure too low (positive correlation) or too high (negative
        correlation). Squaring the deviations makes the variance very sensitive to a few large returns, and it treats
        gains above the mean as risk just like losses, which the downside deviation and the semi-variance of the risk
        module avoid. The covariance matrix of the performance module holds the variances of all assets on its diagonal,
        and the mean absolute deviation measures the spread without squaring.

        For more information, see the following paper:

        - Markowitz, H. (1952). "Portfolio Selection." The Journal of Finance, 7(1), 77-91.

        Args:
            period (str, optional): The data frequency for returns. Options are: "weekly", "monthly", "quarterly",
                "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit is
                initialised with quarterly=True, otherwise "yearly".
            rolling (int, optional): The rolling window size to use for the calculation. If set,
            Variance is calculated over a rolling window of this many periods (e.g. period='monthly'
            and rolling=6 gives the rolling 6-month variance) instead of one value per `period`.
            At least 2. Defaults to None.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the variance values over time. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.Series: Variance values with time as the index.

        Notes:
        - The method retrieves the daily historical return data and calculates the variance for
        the specified `period` for each asset in the Toolkit instance.
        - The trading days per period are 252 / 52 (weekly), 252 / 12 (monthly), 252 / 4 (quarterly) or 252 (yearly). A
        ticker with returns on weekends, such as a cryptocurrency, has a return on every calendar day and uses 365 days
        a year instead (365 / 52 weekly).
        - With rolling, the result is the sample variance of the last rolling returns of the chosen period itself,
        without scaling.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["WMT", "TGT", "COST"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.risk.get_variance(period="yearly")
        ```

        Which returns:

        | Date   |    WMT |    TGT |   COST |   Benchmark |
        |:-------|-------:|-------:|-------:|------------:|
        | 2021   | 0.0278 | 0.0559 | 0.0359 |      0.0167 |
        | 2022   | 0.0714 | 0.2131 | 0.0984 |      0.0588 |
        | 2023   | 0.0245 | 0.0965 | 0.0365 |      0.0171 |
        | 2024   | 0.0313 | 0.1377 | 0.0355 |      0.0158 |
        | 2025   | 0.063  | 0.1166 | 0.0467 |      0.038  |
        """
        period = period if period else "quarterly" if self._quarterly else "yearly"

        check_period(period, ["weekly", "monthly", "quarterly", "yearly", "all"])
        check_rolling(rolling, self._historical_data, period)

        if rolling:
            period_returns = self._historical_data[period]["Return"]
            variance = risk_model.get_variance(period_returns, period, window=rolling)
        else:
            returns = self._historical_data["daily"]["Return"]
            variance = risk_model.get_variance(returns, period)

        variance = variance.loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=variance,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            apply_slice=False,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_mean_absolute_deviation(
        self,
        period: str | None = None,
        rolling: int | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Mean Absolute Deviation (MAD): how far the daily returns of an investment
        portfolio or asset lie from their mean on average in each period.

        The Mean Absolute Deviation (MAD) is the average absolute distance of the returns from their mean. Unlike the
        variance and volatility, it does not square the deviations, which makes it less sensitive to outliers. Konno and
        Yamazaki (1991) use it in place of the variance in their portfolio optimization model, which turns the quadratic
        program of Markowitz into a linear one that can be solved for many assets without a covariance matrix.

        The formula for the Mean Absolute Deviation is as follows:

        - Mean Absolute Deviation = sum(t=1..n, abs(Return_t - Mean)) / n

        Where $$Return_t$$ are the n daily returns within the period (each year or quarter, or each week or month) and
        Mean their average. The figure is per daily return and not scaled to the length of the period, unlike the variance
        and the volatility of the same module. With a rolling window it runs over the last returns of the chosen period
        instead, such as the last twelve monthly returns.

        A higher MAD means returns that lie further from their average, a riskier asset in the same sense as a higher
        volatility. For normally distributed returns the MAD is about 0.8 times the standard deviation (the square root
        of 2 divided by pi), so a ratio of the MAD to the volatility (both per daily return) well below that points to
        fat tails: a few large deviations that the standard deviation squares and the MAD does not. Konno and Yamazaki
        show that for normally distributed returns minimizing the MAD is equivalent to minimizing the variance, which is
        why it can stand in for the variance.

        Because it weighs every deviation linearly, the MAD understates the risk of an asset whose danger lies in rare
        large losses: a crash day counts as one large deviation rather than a squared one. It is symmetric, so it counts
        gains above the mean as risk just like losses, which the downside deviation and the semi-deviation do not. It
        does not scale with the square root of time the way the volatility does under independent returns, so daily
        figures do not convert to yearly ones by a simple factor. The Gini mean difference, the average absolute
        difference between every pair of returns, is a close relative that does not depend on the mean.

        For more information, see the following paper:

        - Konno, H. and Yamazaki, H. (1991). "Mean-Absolute Deviation Portfolio Optimization Model and Its Applications
          to Tokyo Stock Market." Management Science, 37(5), 519-531.

        Referenced against:
        - Riskfolio-Lib, MAD: https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/risk.html#RiskFunctions.MAD

        Shares similar logic:
        - PerformanceAnalytics (R), MeanAbsoluteDeviation: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/MeanAbsoluteDeviation.R#L29
        - skfolio, mean_absolute_deviation: https://skfolio.org/generated/skfolio.measures.mean_absolute_deviation.html

        Args:
            period (str, optional): The data frequency for returns. Options are: "weekly", "monthly", "quarterly",
                "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit is
                initialised with quarterly=True, otherwise "yearly".
            rolling (int | None, optional): The rolling window size to use for the calculation. If set, the
                Mean Absolute Deviation is calculated over a rolling window of this many periods across the
                full return history instead of per `period`. At least 2. Defaults to None.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the MAD values over time. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.Series: Mean Absolute Deviation values with time as the index.

        Notes:
        - The method retrieves the daily historical return data and calculates the MAD for
        the specified `period` for each asset in the Toolkit instance.
        - The returns are the daily returns within each period, without scaling to the period length.
        - With rolling, period sets the frequency of the returns themselves and the measure is computed over a
        rolling window of that many such returns, rather than from the daily returns within each period.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["KO", "PEP", "MDLZ"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.risk.get_mean_absolute_deviation(period="yearly")
        ```

        Which returns:

        | Date   |     KO |    PEP |   MDLZ |   Benchmark |
        |:-------|-------:|-------:|-------:|------------:|
        | 2021   | 0.007  | 0.0069 | 0.0073 |      0.0061 |
        | 2022   | 0.0091 | 0.009  | 0.0098 |      0.0119 |
        | 2023   | 0.0063 | 0.007  | 0.008  |      0.0064 |
        | 2024   | 0.0061 | 0.0076 | 0.0082 |      0.0058 |
        | 2025   | 0.0083 | 0.0104 | 0.0104 |      0.0074 |
        """
        period = period if period else "quarterly" if self._quarterly else "yearly"

        check_period(
            period,
            (
                ["daily", "weekly", "monthly", "quarterly", "yearly"]
                if rolling
                else ["weekly", "monthly", "quarterly", "yearly", "all"]
            ),
        )
        check_rolling(rolling, self._historical_data, period)
        returns = self._historical_data[period if rolling else "daily"]["Return"]
        mean_absolute_deviation = risk_model.get_mean_absolute_deviation(
            returns, period, window_size=rolling
        )

        mean_absolute_deviation = mean_absolute_deviation.loc[
            self._start_date : self._end_date
        ]
        mean_absolute_deviation = mean_absolute_deviation.dropna(how="all", axis=0)

        return finalize_dataset(
            dataset=mean_absolute_deviation,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            apply_slice=False,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_coefficient_of_variation(
        self,
        period: str | None = None,
        rolling: int | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Coefficient of Variation (CV): how large the spread of the daily returns of an
        investment portfolio or asset is relative to their mean in each period.

        The Coefficient of Variation (CV) is the ratio of the standard deviation to the mean of the returns, which
        normalizes the dispersion relative to the average return. This makes it useful for comparing the relative
        volatility of assets with different average returns, which a raw standard deviation cannot do.

        The formula for the Coefficient of Variation is as follows:

        - Coefficient of Variation = Std(Daily Returns) / Mean(Daily Returns)

        Where Std is the sample standard deviation (with $$n - 1$$ in the denominator) and Mean the average, both of the
        daily returns within each period.

        The Coefficient of Variation is only meaningful when the mean return is clearly positive. In a period with an
        average daily return close to zero it explodes, and in a down period it turns negative, so for returns it is best
        read over periods with a positive mean, or replaced by a Sharpe ratio, which is its inverse with the risk-free
        rate subtracted.

        Also known as: relative standard deviation.

        For more information, see the following paper:

        - Pearson, K. (1896). "Mathematical Contributions to the Theory of Evolution. III. Regression,
          Heredity, and Panmixia." Philosophical Transactions of the Royal Society of London. Series A,
          187, 253-318.

        Referenced against:
        - scipy, variation (ddof=1): https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.variation.html

        Args:
            period (str, optional): The data frequency for returns. Options are: "weekly", "monthly", "quarterly",
                "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit is
                initialised with quarterly=True, otherwise "yearly".
            rolling (int | None, optional): The rolling window size to use for the calculation. If set, the
                Coefficient of Variation is calculated over a rolling window of this many periods across the
                full return history instead of per `period`. At least 2. Defaults to None.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the CV values over time. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.Series: Coefficient of Variation values with time as the index.

        Notes:
        - The method retrieves the daily historical return data and calculates the CV for
        the specified `period` for each asset in the Toolkit instance.
        - The returns are the daily returns within each period, without scaling to the period length.
        - With rolling, period sets the frequency of the returns themselves and the measure is computed over a
        rolling window of that many such returns, rather than from the daily returns within each period.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["MSFT", "ORCL", "IBM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2023-01-01",
            end_date="2025-12-31",
        )

        toolkit.risk.get_coefficient_of_variation(period="yearly")
        ```

        Which returns:

        | Date   |    MSFT |    ORCL |     IBM |   Benchmark |
        |:-------|--------:|--------:|--------:|------------:|
        | 2023   |  8.0237 | 16.2298 | 12.0942 |      8.3745 |
        | 2024   | 22.4294 |  9.8256 | 10.3503 |      8.6564 |
        | 2025   | 21.9925 | 28.2432 | 12.934  |     16.8499 |
        """
        period = period if period else "quarterly" if self._quarterly else "yearly"

        check_period(
            period,
            (
                ["daily", "weekly", "monthly", "quarterly", "yearly"]
                if rolling
                else ["weekly", "monthly", "quarterly", "yearly", "all"]
            ),
        )
        check_rolling(rolling, self._historical_data, period)
        returns = self._historical_data[period if rolling else "daily"]["Return"]
        coefficient_of_variation = risk_model.get_coefficient_of_variation(
            returns, period, window_size=rolling
        )

        coefficient_of_variation = coefficient_of_variation.loc[
            self._start_date : self._end_date
        ]
        coefficient_of_variation = coefficient_of_variation.dropna(how="all", axis=0)

        return finalize_dataset(
            dataset=coefficient_of_variation,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            apply_slice=False,
            transform=transform,
        )

    @handle_errors
    def get_autocorrelation(
        self,
        lags: int = 10,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Autocorrelation Function (ACF) of each asset's daily returns: how strongly a
        return is related to the returns before it, for a range of lags.

        The Autocorrelation Function (ACF) measures the correlation between a return series and a lagged version of
        itself, for a range of lags. A significant autocorrelation at a given lag indicates that returns are not fully
        independent over time, which is relevant for assessing return predictability, for the scaling of risk over time
        and for the choice of a time series model.

        The formula for the Autocorrelation Function is as follows:

        - ACF(k) = sum(t=1..n-k, (r_t - Mean) * (r(t+k) - Mean)) / sum(t=1..n, (r_t - Mean)^2)

        Where $$r_t$$ are the n daily returns over the date range, Mean their average and k the lag, from 1 up to the
        number of lags (10 by default). The numerator runs over $$t = 1$$, ..., $$n - k$$ and the denominator over all n
        returns, the estimator of Box and Jenkins (1970), which keeps the values between -1 and 1 and shrinks the higher
        lags slightly towards zero.

        An autocorrelation near zero at every lag is what a random walk implies. Under that hypothesis the
        autocorrelations of n returns are approximately normal with a standard error of one over the square root of n,
        so with 2,500 daily returns (about ten years) a value beyond about 0.04 in either direction stands out at the
        95% level. Cont (2001) lists the absence of autocorrelation in returns, except at very short intraday horizons,
        among the stylized facts of asset returns, while the autocorrelation of absolute or squared returns stays
        positive for many lags: volatility clusters. Lo and MacKinlay (1988) found positive autocorrelation in weekly
        returns of portfolios of small stocks, which reject the random walk.

        A positive autocorrelation means a return tends to be followed by one of the same sign (momentum or stale
        prices), a negative one by one of the opposite sign (mean reversion or bid-ask bounce). Prices of illiquid
        assets are often stale, which shows as positive autocorrelation and makes the volatility of daily returns
        understate the risk over longer horizons; the smart Sharpe ratio and the Lo annualized Sharpe ratio correct for
        it. Looking at ten lags at once means one of them will cross the 95% band by chance in about two cases out of
        five, so a joint test such as the Ljung-Box test of the econometrics module is the better check. The ACF is
        linear: it misses dependence in the size of the returns, which it shows only when applied to squared returns.

        For more information, see the following sources:

        - Box, G.E.P. and Jenkins, G.M. (1970). "Time Series Analysis: Forecasting and Control." Holden-Day.
        - Lo, A.W. and MacKinlay, A.C. (1988). "Stock Market Prices Do Not Follow Random Walks: Evidence from a Simple
          Specification Test." Review of Financial Studies, 1(1), 41-66.
          https://doi.org/10.1093/rfs/1.1.41
        - Cont, R. (2001). "Empirical Properties of Asset Returns: Stylized Facts and Statistical Issues." Quantitative
          Finance, 1(2), 223-236.
          https://doi.org/10.1080/713665670

        Referenced against:
        - statsmodels, acf: https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.acf.html

        Args:
            lags (int, optional): The number of lags to calculate the ACF for. Defaults to 10.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The ACF value for each lag (rows) and each asset (columns).

        Notes:
        - Missing returns are dropped, the number of lags is 10 by default, and a lag of n or more has no pairs of
        returns and is NaN.
        - The ACF serves to assess the risk in the returns rather than as a trading signal, which is why it is part
        of the risk measures rather than the technical indicators.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["SPY", "QQQ", "IWM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
            benchmark_ticker=None,
        )

        toolkit.risk.get_autocorrelation()
        ```

        Which returns:

        |   Lag |     SPY |     QQQ |     IWM |
        |------:|--------:|--------:|--------:|
        |     1 | -0.031  | -0.0387 | -0.0092 |
        |     2 | -0.0069 | -0.001  | -0.0254 |
        |     3 | -0.0626 | -0.0629 | -0.0055 |
        |     4 | -0.0344 | -0.0216 | -0.0437 |
        |     5 | -0.0075 | -0.0071 | -0.016  |
        |     6 | -0.0104 |  0      | -0.0112 |
        |     7 | -0.0109 |  0.0031 | -0.013  |
        |     8 | -0.0063 | -0.0118 | -0.0168 |
        |     9 |  0.0399 |  0.0505 |  0.0285 |
        |    10 | -0.0111 | -0.0214 | -0.0059 |
        """
        returns = self._historical_data["daily"]["Return"]

        autocorrelation = returns.apply(
            lambda column: risk_model.get_autocorrelation(column, lags=lags)
        )
        autocorrelation.index.name = "Lag"

        return apply_rounding(
            autocorrelation, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_hurst_exponent(
        self,
        max_lag: int = 20,
        method: Literal[
            "generalized", "rescaled_range", "detrended_fluctuation"
        ] = "generalized",
        period: str | None = None,
        rolling: int | None = None,
        q: float | list[float] = 2.0,
        window_sizes: list[int] | None = None,
        corrected: bool = True,
        order: int = 1,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Hurst Exponent of each asset: its long-term memory, which shows whether the price
        is mean-reverting, trending, or a random walk.

        The Hurst Exponent (H) measures the long-term memory of a series: whether a move tends to be followed by a move in
        the same direction or by a reversal. Hurst (1951) found it in the yearly floods of the Nile, whose wet and dry
        years cluster more than independent years would, and Peters (1994) applied it to prices. The Hurst Exponent is
        interpreted as follows:

        - H < 0.5: the series is mean-reverting (anti-persistent).
        - H = 0.5: the series is a random walk (no memory).
        - H > 0.5: the series is trending (persistent).

        From daily data over short horizons it describes short-term behaviour only. Lo (1991) found little evidence of
        long memory in stock returns once short-term dependence is allowed for, and a value slightly away from 0.5
        over a few years can be estimation noise rather than evidence of a tradable pattern, so the exponent is mostly of
        use to compare assets with each other or a rolling estimate over time.

        The Generalized Hurst Exponent of Di Matteo, Aste and Dacorogna (2005) measures how the q-th moment of the price
        changes grows with the horizon over which they are measured. With $$q = 2$$ it is the scaling of the standard
        deviation of the changes, the classic Hurst exponent; other orders show whether small and large moves scale alike.
        It uses every overlapping change, so it needs less data than a method that splits the returns into windows.

        The formula for the Generalized Hurst Exponent starts from the change $$d_t$$ of the log prices $$X = ln(P)$$ over
        $$tau$$ periods, taken at every period t:

        - d_t = X(t+tau) - X_t

        The q-th absolute moment of these changes around their mean measures how far the price typically travels in
        $$tau$$ periods:

        - K_q(tau) = mean(abs(d_t - mean(d_t))^q)

        The exponent $$H(q)$$ is the rate at which that moment grows with the horizon: the slope of a least squares line
        through the logarithms over $$tau = 2$$, ..., m, with c the intercept and m the largest lag:

        - ln(K_q(tau)) = c + q * H(q) * ln(tau)

        For a random walk the changes spread with the square root of the horizon, which gives $$H(q) = 0.5$$; $$H(2)$$
        above 0.5 is a trending and below 0.5 a mean-reverting price. For fat-tailed returns $$H(1)$$ above $$H(2)$$
        points to multifractality: small and large moves scale differently (Di Matteo, 2007).

        The Rescaled Range Analysis (R/S analysis) is the original method of Hurst (1951), studied further by Mandelbrot
        and Wallis (1969) and applied to prices by Peters (1994). It measures how far the cumulative sum of the returns
        wanders from its trend within a window, in units of the standard deviation of the window, and how that range grows
        with the length of the window: for returns without memory it grows with the square root of the window length,
        which gives $$H = 0.5$$.

        The formula for the Rescaled Range Analysis starts from the profile of a window of n log returns x: the
        cumulative sum of their deviations from the window mean, for $$k = 1$$, ..., n:

        - Y_k = sum(i=1..k, x_i - mean(x))

        The rescaled range of the window is the range of that profile divided by S, the standard deviation of the
        returns in the window (with n in the denominator):

        - RS = (max(Y) - min(Y)) / S

        Average $$RS(n)$$ is the average of RS over the $$floor(N / n)$$ windows of n returns that fit in the N returns.
        The exponent H is the slope of its logarithm on that of the window length, with $$Slope(y, x)$$ the least squares
        slope of y on x over the window lengths n:

        - H = Slope(ln(Average RS(n)), ln(n))

        In short windows the rescaled range of independent returns grows faster than the square root of n, which
        pushes H above 0.5. The correction of Anis and Lloyd (1976), as modified by Peters (1994), subtracts the
        expected rescaled range of independent normal returns and adds 0.5, with $$Gamma$$ the gamma function and pi the
        circle constant:

        - Expected RS(n) = ((n - 0.5) / n) * Gamma((n - 1) / 2) / (sqrt(pi) * Gamma(n / 2)) * sum(i=1..n-1, sqrt((n - i)
          / i))
        - Corrected H = 0.5 + Slope(ln(Average RS(n)) - ln(Expected RS(n)), ln(n))

        A Corrected H above 0.5 is a trending and below 0.5 a mean-reverting price. The rescaled range also responds
        to short-term autocorrelation, so a value above 0.5 does not by itself prove long memory (Lo, 1991).

        The Detrended Fluctuation Analysis (DFA) of Peng et al. (1994), introduced for the long-range correlations in
        DNA sequences, estimates the Hurst exponent from how the fluctuations of the cumulative returns around a local
        trend grow with the window length. Removing the trend in every window keeps slow drifts in the level from
        passing for long memory.

        The formula for the Detrended Fluctuation Analysis starts from the profile of the N log returns x, the
        cumulative sum of their deviations from the mean, for $$k = 1$$, ..., N:

        - Y_k = sum(i=1..k, x_i - mean(x))

        The profile is cut into windows of n periods, and in every window a polynomial trend $$Y_n(k)$$ (a straight line
        by default) is fitted by least squares. The fluctuation $$F(n)$$ is the root mean square of the profile around
        those trends, the mean running over the points of all windows:

        - F(n) = sqrt(mean((Y_k - Y_n(k))^2))

        The exponent H, the scaling exponent alpha of the paper, is the slope of the logarithm of the fluctuation on
        that of the window length, with $$Slope(y, x)$$ the least squares slope of y on x over the window lengths n:

        - H = Slope(ln(F(n)), ln(n))

        For returns without memory the fluctuation grows with the square root of n ($$H = 0.5$$); a higher H is a trending
        and a lower H a mean-reverting price.

        For more information, see the following sources:

        - Generalized Hurst Exponent: Di Matteo, T., Aste, T., & Dacorogna, M.M. (2005). "Long-Term Memories of
        Developed and Emerging Markets: Using the Scaling Analysis to Characterize Their Stage of Development."
        Journal of Banking & Finance, 29(4), 827-851.
        - Generalized Hurst Exponent: Di Matteo, T. (2007). "Multi-scaling in finance." Quantitative Finance, 7(1),
        21-36.
        - Rescaled Range Analysis: Hurst, H.E. (1951). "Long-term storage capacity of reservoirs." Transactions of the
        American Society of Civil Engineers, 116, 770-799.
        - Rescaled Range Analysis: Mandelbrot, B.B. and Wallis, J.R. (1969). "Robustness of the Rescaled Range R/S in
        the Measurement of Noncyclic Long Run Statistical Dependence." Water Resources Research, 5(5), 967-988.
        - Rescaled Range Analysis: Anis, A.A. & Lloyd, E.H. (1976). "The expected value of the adjusted rescaled Hurst
        range of independent normal summands." Biometrika, 63(1), 111-116.
        - Rescaled Range Analysis: Peters, E.E. (1994). "Fractal Market Analysis." Wiley.
        - Rescaled Range Analysis: Lo, A.W. (1991). "Long-Term Memory in Stock Market Prices." Econometrica, 59(5),
        1279-1313.
        - Detrended Fluctuation Analysis: Peng, C.-K., Buldyrev, S.V., Havlin, S., Simons, M., Stanley, H.E. &
        Goldberger, A.L. (1994). "Mosaic organization of DNA nucleotides." Physical Review E, 49(2), 1685-1689.

        Also known as:
        - Generalized Hurst Exponent: GHE, multifractal Hurst exponent
        - Rescaled Range Analysis: R/S analysis, rescaled range, R/S Hurst exponent, classic Hurst exponent
        - Detrended Fluctuation Analysis: DFA, DFA exponent, detrended fluctuation

        Referenced against:
        - nolds, hurst_rs (Rescaled Range Analysis): https://github.com/CSchoel/nolds/blob/0.6.3/nolds/measures.py#L1203
        - nolds, dfa (Detrended Fluctuation Analysis): https://github.com/CSchoel/nolds/blob/0.6.3/nolds/measures.py#L1997

        Shares similar logic:
        - nolds, mfhurst_dm (Generalized Hurst Exponent): https://github.com/CSchoel/nolds/blob/0.6.3/nolds/measures.py#L1695
        - antropy, detrended_fluctuation (Detrended Fluctuation Analysis): https://github.com/raphaelvallat/antropy/blob/v0.2.3/src/antropy/fractal.py#L369

        Args:
            max_lag (int, optional): The maximum lag of the generalized method, included: the
                regression runs over the lags 2 up to and including `max_lag`. Defaults to 20.
            method (str, optional): The estimation method. Options are: "generalized" (Generalized Hurst
                Exponent), "rescaled_range" (Rescaled Range Analysis), "detrended_fluctuation" (Detrended
                Fluctuation Analysis). Defaults to "generalized".
            period (str | None, optional): The data frequency. Options are: "daily", "weekly", "monthly", "quarterly",
                "yearly". Defaults to None, which uses "daily".
            rolling (int | None, optional): The number of periods of a rolling window, at least the
                shortest window with a value: 5 for "generalized", and for the other methods the second
                smallest window size, 120 with the default window sizes. Defaults to None, which
                calculates one value over the full history of every asset.
            q (float | list[float], optional): The order of the moment of the generalized method,
                or a list of orders for a column per order. Defaults to 2.0.
            window_sizes (list[int] | None, optional): The window sizes of the rescaled range and
                the detrended fluctuation. Defaults to None, which uses 10 up to a tenth of the
                observations, growing by 20%.
            corrected (bool, optional): Whether to apply the Anis-Lloyd-Peters correction to the
                rescaled range. Defaults to True.
            order (int, optional): The degree of the polynomial removed from every window of the
                detrended fluctuation. Defaults to 1.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.Series | pd.DataFrame: The Hurst Exponent per asset, with `rolling` per date (a
            column per asset), and with a list of q a column "H(q)" per order.

        Notes:
        - The generalized method works on the log prices: their lagged differences are log returns
          over the lag, whose dispersion does not depend on the price level. The rescaled range
          and the detrended fluctuation work on the log returns, the differences of the log prices.
        - The rescaled range equals nolds' `hurst_rs` without its unbiased standard deviation and with a polynomial fit,
          and the detrended fluctuation nolds' dfa without overlapping windows and with a polynomial fit, for the same
          window sizes. nolds' `mfhurst_dm` samples the differences without overlap, detrends the series and averages
          over the largest lags 5 to 19, so it differs by about 0.01 to 0.03.
        - The largest lag m of the Generalized Hurst Exponent is `max_lag` and its order q is `q`. The
          Rescaled Range Analysis applies the Anis-Lloyd-Peters correction with `corrected` (the default), and
          the polynomial trend of the Detrended Fluctuation Analysis has degree `order`.
        - The window sizes n of the Rescaled Range Analysis and the Detrended Fluctuation Analysis grow by 20%
          from 10 up to a tenth of the observations, so every size has at least ten windows, unless
          `window_sizes` gives them.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["EURUSD", "GCUSD", "BTCUSD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.risk.get_hurst_exponent()
        ```

        Which returns:

        |           |   Value |
        |:----------|--------:|
        | EURUSD    |  0.4718 |
        | GCUSD     |  0.4617 |
        | BTCUSD    |  0.5057 |
        | Benchmark |  0.4396 |
        """
        # The generalized estimator regresses the dispersion of lagged differences on the lag, which only identifies self-affinity on a level series: on log prices, as in Di Matteo et al. (2005), whose lagged differences are log returns over the lag. The rescaled range and the detrended fluctuation sum the changes themselves, so they take the log returns.  # noqa: E501
        # The smallest rolling window with a value: the generalized estimator needs two lags
        # (of 2 and 3 periods) with two differences each, five prices; the rescaled range and
        # the detrended fluctuation need two window sizes, which by default (10 and 12, at most
        # a tenth of the observations) takes 120 returns.
        if method == "generalized":
            minimum = 5
        elif window_sizes is None:
            minimum = 120
        else:
            sizes = sorted(
                size
                for size in window_sizes
                if size > (1 if method == "rescaled_range" else order + 1)
            )
            minimum = sizes[1] if len(sizes) > 1 else 2
        check_rolling(rolling, self._historical_data, period or "daily", minimum)
        log_prices = self._get_log_prices(period)

        if method == "generalized":
            orders = q if isinstance(q, list) else [q]
            hurst_exponents = {
                f"H({order_q:g})": calculate_per_window(
                    log_prices,
                    fractal_model.get_generalized_hurst_exponent,
                    rolling,
                    max_lag=max_lag,
                    q=order_q,
                )
                for order_q in orders
            }
            if not isinstance(q, list):
                hurst_exponent = next(iter(hurst_exponents.values()))
            elif rolling:
                hurst_exponent = pd.concat(hurst_exponents, axis=1)
            else:
                hurst_exponent = pd.DataFrame(hurst_exponents)
        elif method in ["rescaled_range", "detrended_fluctuation"]:
            hurst_exponent = calculate_per_window(
                self._get_log_prices(period, returns=True),
                (
                    fractal_model.get_rescaled_range_hurst_exponent
                    if method == "rescaled_range"
                    else fractal_model.get_detrended_fluctuation
                ),
                rolling,
                window_sizes=window_sizes,
                **(
                    {"corrected": corrected}
                    if method == "rescaled_range"
                    else {"order": order}
                ),
            )
        else:
            raise InvalidArgumentError(
                f"method must be one of 'generalized', 'rescaled_range' or 'detrended_fluctuation', "
                f"not {method!r}. Please pass one of these as method."
            )

        return apply_rounding(
            hurst_exponent, rounding if rounding is not None else self._rounding
        )

    def _get_log_prices(
        self, period: str | None, returns: bool = False
    ) -> pd.DataFrame:
        """
        The log of the adjusted close of `period` on the dates each ticker traded, or with
        `returns` their differences, the log returns, each ticker over its own trading days.
        """
        period = period if period else "daily"
        check_period(period, ["daily", "weekly", "monthly", "quarterly", "yearly"])

        log_prices = np.log(self._get_prices("Adj Close", period))
        if not returns:
            return log_prices

        # A day another ticker traded on is NaN here, so each ticker is differenced over its own trading days rather than losing the return around the gap.  # noqa: E501
        return log_prices.apply(lambda prices: prices.dropna().diff())

    @handle_errors
    def get_fractal_dimension(
        self,
        method: Literal["higuchi", "katz", "petrosian"] = "higuchi",
        period: str | None = None,
        rolling: int | None = None,
        kmax: int = 10,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Fractal Dimension of each asset's log price path: how rough the path is,
        between 1 for a straight line and 2 for a path that fills the plane.

        The fractal dimension measures how rough a path is: how much of the plane it fills rather than how far it
        travels. A straight line has a dimension of 1 and a path so jagged that it fills the plane a dimension of 2; a
        price path lies in between. For a self-affine path the dimension is $$2 - H$$, with H the Hurst exponent, so a
        random walk has a dimension of 1.5, a trending path a lower and a mean-reverting path a higher one. The
        measures come from the analysis of irregular time series and waveforms (Katz and Petrosian from EEG and other
        physiological signals) and work on the log prices of N periods. The dimensions are mostly of use to compare
        assets with each other or a rolling estimate over time.

        The Higuchi Fractal Dimension (HFD), introduced by Tomoyuki Higuchi in 1988 for irregular time series,
        measures how the length of the path grows as it is measured with a finer step. Halving the step leaves the
        length of a straight line unchanged, while a rough path reveals more wiggles with every finer step: the faster
        its length grows, the higher the dimension. Of the three dimensions it is the one that estimates the $$2 - H$$ of
        a self-affine path; the Katz and Petrosian dimensions measure the same roughness on scales of their own.

        The formula for the Higuchi Fractal Dimension starts from the length $$L_m(k)$$ of the path of the N log prices x
        measured with a step of k periods from the starting point m, normalised for the number of steps that fit, with
        floor rounding down and $$x_{m+ik}$$ the log price of period $$m + i * k$$:

        - L_m(k) = sum(i=1..floor((N - m) / k), abs(x_{m+ik} - x_{m+ik-k})) * (N - 1) / (floor((N - m) / k) * k) / k

        The length at step k averages these over the starting points $$m = 1$$, ..., k:

        - L(k) = mean(L_m(k))

        The length of a fractal path grows as k to the power minus its dimension, so the dimension is minus the slope of
        the log length on the log step, with $$Slope(y, x)$$ the least squares slope of y on x over the steps $$k = 1$$,
        ..., K:

        - FD = -Slope(ln(L(k)), ln(k))

        A random walk has a Higuchi Fractal Dimension of 1.5; a lower value is a smoother, trending path and a higher
        value a rougher, mean-reverting one.

        The Katz Fractal Dimension (KFD), from Michael Katz's 1988 analysis of waveforms, compares the total length of
        the path with how far it gets from its start: a straight path covers its whole length in distance, while a
        rough path travels far and stays close to where it began.

        The formula for the Katz Fractal Dimension starts from the length L of the path of the N log prices x, the sum
        of its absolute steps:

        - L = sum(i=1..N-1, abs(x_{i+1} - x_i))

        Its extent d is the largest distance of any log price from the first one, and n the number of steps:

        - d = max(abs(x_i - x_1))
        - n = N - 1

        The dimension relates the extent to the length, both measured in steps of the average size $$L / n$$:

        - FD = log(n) / (log(n) + log(d / L))

        A straight path gives 1 ($$d = L$$), and the dimension rises as the path folds back on itself. It is quick to
        calculate, but it depends on the number of observations as well as on the roughness, so compare it only
        between series of the same length.

        The Petrosian Fractal Dimension (PFD), from Arthur Petrosian's 1995 work on EEG recordings, measures roughness
        by how often the path changes direction: it reduces the series to the signs of its changes and counts how
        often the sign flips.

        The formula for the Petrosian Fractal Dimension takes the number of log prices N and the number of sign
        changes $$N_delta$$ of the returns, the changes between consecutive log prices:

        - FD = log(N) / (log(N) + log(N / (N + 0.4 * N_delta)))

        A path that never turns gives 1, and the dimension rises with the number of turns. It looks only at the
        direction of the moves, not their size, so it is the coarsest measure of roughness.

        For more information, see the following sources:

        - Higuchi Fractal Dimension: Higuchi, T. (1988). "Approach to an irregular time series on the basis of the
        fractal theory." Physica D, 31(2), 277-283.
        - Katz Fractal Dimension: Katz, M.J. (1988). "Fractals and the analysis of waveforms." Computers in Biology
        and Medicine, 18(3), 145-156.
        - Petrosian Fractal Dimension: Petrosian, A. (1995). "Kolmogorov complexity of finite sequences and
        recognition of different preictal EEG patterns." Proceedings of the Eighth IEEE Symposium on Computer-Based
        Medical Systems, 212-217.

        Also known as:
        - Higuchi Fractal Dimension: HFD, Higuchi dimension
        - Katz Fractal Dimension: KFD, Katz dimension
        - Petrosian Fractal Dimension: PFD, Petrosian dimension

        Referenced against:
        - antropy, higuchi_fd (Higuchi Fractal Dimension): https://github.com/raphaelvallat/antropy/blob/v0.2.3/src/antropy/fractal.py#L232
        - antropy, katz_fd (Katz Fractal Dimension): https://github.com/raphaelvallat/antropy/blob/v0.2.3/src/antropy/fractal.py#L104
        - antropy, petrosian_fd (Petrosian Fractal Dimension): https://github.com/raphaelvallat/antropy/blob/v0.2.3/src/antropy/fractal.py#L14

        Args:
            method (str, optional): The fractal dimension. Options are: "higuchi" (Higuchi Fractal Dimension),
                "katz" (Katz Fractal Dimension), "petrosian" (Petrosian Fractal Dimension). Defaults to "higuchi".
            period (str | None, optional): The data frequency. Options are: "daily", "weekly", "monthly", "quarterly",
                "yearly". Defaults to None, which uses "daily".
            rolling (int | None, optional): The number of periods of a rolling window, at least kmax + 2
                for "higuchi" (12 by default) and 3 for the others. Defaults to None, which calculates
                one value over the full history of every asset.
            kmax (int, optional): The largest step k of the Higuchi dimension. Defaults to 10.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.Series | pd.DataFrame: The fractal dimension per asset, or with `rolling` per date
            (a column per asset).

        Notes:
        - The dimensions equal antropy's `higuchi_fd`, `katz_fd` and `petrosian_fd` of the log prices.
        - The largest step K of the Higuchi Fractal Dimension is `kmax`. A return of 0 interrupts a pair of
          the Petrosian Fractal Dimension, so it counts no sign change. The logarithms of the Katz and Petrosian
          Fractal Dimensions have base 10 in the sources, which cancels out in the ratios.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["EURUSD", "GCUSD", "BTCUSD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.risk.get_fractal_dimension()
        ```

        Which returns:

        |           |   Value |
        |:----------|--------:|
        | EURUSD    |  1.515  |
        | GCUSD     |  1.4903 |
        | BTCUSD    |  1.4827 |
        | Benchmark |  1.5085 |
        """
        # The Higuchi dimension needs more observations than its largest step plus one, the
        # Katz and Petrosian dimensions three.
        check_rolling(
            rolling,
            self._historical_data,
            period or "daily",
            kmax + 2 if method == "higuchi" else 3,
        )
        functions = {
            "higuchi": fractal_model.get_higuchi_fractal_dimension,
            "katz": fractal_model.get_katz_fractal_dimension,
            "petrosian": fractal_model.get_petrosian_fractal_dimension,
        }
        check_option("method", method, functions)

        fractal_dimension = calculate_per_window(
            self._get_log_prices(period),
            functions[method],
            rolling,
            **({"kmax": kmax} if method == "higuchi" else {}),
        )

        return apply_rounding(
            fractal_dimension, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_correlation_dimension(
        self,
        period: str | None = None,
        embedding: int = 10,
        delay: int = 1,
        radii: list[float] | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Correlation Dimension of each asset's log returns by the Grassberger-Procaccia
        algorithm: the dimension of the set that stretches of consecutive returns fill, low for a
        deterministic process.

        The Correlation Dimension is the dimension of the set that stretches of consecutive returns fill. The algorithm
        of Grassberger and Procaccia (1983) estimates it from the correlation integral, the share of pairs of stretches
        that lie closer together than a radius, and how fast that share grows with the radius. A deterministic, chaotic
        process fills a set of a low dimension however many returns a stretch holds; for noise the dimension grows with
        the embedding dimension (close to it for independent returns).

        The formula for the Correlation Dimension is as follows:

        - C(r) = 2 * N_r / (M * (M - 1))
        - D_2 = Slope(ln(C(r)), ln(r))

        Where $$X_i$$, with the elements $$x_i$$, $$x(i + tau)$$ up to $$x(i + (m - 1) * tau)$$, are the M vectors of
        the delay embedding of the log
        returns x, with m the embedding dimension and $$tau$$ the delay, $$N_r$$ the number of pairs $$i < j$$ with
        $$Norm(X_i - X_j) < r$$, so $$C(r)$$ is the share of the $$M * (M - 1) / 2$$ pairs of vectors closer than r, Norm
        the
        Euclidean norm and $$Slope(y, x)$$ the least squares slope of y on x over the radii.

        A value well below the embedding dimension points to a low-dimensional process, and comparing several
        embedding dimensions shows whether the dimension levels off.

        For more information, see the following sources:

        - Grassberger, P. & Procaccia, I. (1983). "Characterization of strange attractors."
          Physical Review Letters, 50(5), 346-349.

        Also known as: D2, Grassberger-Procaccia dimension, correlation integral.

        Shares similar logic:
        - nolds, corr_dim: https://github.com/CSchoel/nolds/blob/0.6.3/nolds/measures.py#L1848

        Args:
            period (str | None, optional): The data frequency. Options are: "daily", "weekly", "monthly", "quarterly",
                "yearly". Defaults to None, which uses "daily".
            embedding (int, optional): The embedding dimension m. Defaults to 10.
            delay (int, optional): The number of periods between the returns of a vector.
                Defaults to 1.
            radii (list[float] | None, optional): The radii as multiples of the standard deviation
                (with n - 1 in the denominator) of the returns. Defaults to None, which uses the radii at which C(r) lies
                between 0.0001 and 0.01.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.Series: The correlation dimension per asset.

        Notes:
        - By default the slope runs over radii 3% apart at which $$C(r)$$ lies between 0.0001 and 0.01.
        - Every pair of vectors is compared, so the time grows with the square of the number of
          returns: about 0.6 seconds for ten years of daily returns.
        - With the radii given, it equals a direct count of the pairs closer than every radius. nolds'
          `corr_dim` also counts every vector as a pair with itself, which pulls its slope towards
          0 where few pairs are close (0 for ten daily returns at its default radii of 0.1 to 0.5
          standard deviations, at which there are hardly any pairs).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["EURUSD", "GCUSD", "BTCUSD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.risk.get_correlation_dimension(embedding=4)
        ```

        Which returns:

        |           |   Value |
        |:----------|--------:|
        | EURUSD    |  4.0576 |
        | GCUSD     |  3.6576 |
        | BTCUSD    |  3.8436 |
        | Benchmark |  3.8736 |
        """
        correlation_dimension = calculate_per_window(
            self._get_log_prices(period, returns=True),
            fractal_model.get_correlation_dimension,
            embedding=embedding,
            delay=delay,
            radii=radii,
        )

        return apply_rounding(
            correlation_dimension, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_lyapunov_exponent(
        self,
        method: Literal["rosenstein", "eckmann"] = "rosenstein",
        period: str | None = None,
        embedding: int = 10,
        delay: int = 1,
        min_separation: int | None = None,
        trajectory_length: int = 20,
        matrix_dimension: int = 4,
        min_neighbors: int | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Lyapunov Exponent of each asset's log returns: the rate, per period, at which
        nearby paths of the reconstructed dynamics move apart, positive for a chaotic process.

        The Lyapunov exponent measures how fast two nearly identical states of a dynamic system move apart: the
        average rate, per period, at which a small difference grows (a positive exponent) or dies out (a negative
        one). It is the defining measure of chaos, a sensitive dependence on the starting point that makes even a
        deterministic process unpredictable beyond a few periods. A price series shows only one variable of whatever
        system drives it, so the methods first rebuild the dynamics from a delay embedding: vectors of returns spaced
        a fixed number of periods apart, which by Takens' theorem trace out a path with the same exponents as the
        underlying system.

        A positive largest exponent points to chaos, a value around 0 or below to a regular process. For noise the
        estimate is not 0 but depends on the embedding, so the exponent is mostly of use to
        compare assets or periods with each other rather than as a test for chaos.

        The Rosenstein Lyapunov Exponent, from the method of Rosenstein, Collins and De Luca (1993), estimates the
        largest exponent by following pairs of nearby points of the reconstructed path and measuring how fast they
        drift apart. It was designed for short and noisy series, for which earlier methods needed far more data.

        The formula for the Rosenstein Lyapunov Exponent starts from the delay embedding of the log returns x: every
        vector $$X_i$$ holds E returns spaced $$tau$$ periods apart, starting at $$x_i$$, and its nearest neighbour
        $$X_J$$ is the closest vector by Euclidean distance that lies at least w periods away, so that the pair is not two
        neighbouring points of the same stretch of the path. The average log distance $$y(k)$$ of the pairs k periods
        later, with Norm the Euclidean norm and the mean over all pairs, is:

        - y(k) = mean(ln(Norm(X_{i+k} - X_{J+k})))

        Nearby paths of a chaotic process diverge exponentially, so this log distance grows linearly with k at the rate of
        the largest exponent $$lambda_1$$, the least squares slope $$Slope(y, x)$$ of y on x over $$k = 0$$, ...,
        $$K - 1$$:

        - lambda_1 = Slope(y(k), k)

        A positive Rosenstein Lyapunov Exponent means that nearby paths move apart at about $$lambda_1$$ per period, so a
        small difference grows by a factor $$exp(lambda_1)$$ every period. The estimate depends on the embedding dimension
        E, the delay $$tau$$ and the number of periods K the pairs are followed.

        The Eckmann Lyapunov Exponent, from the method of Eckmann, Kamphorst, Ruelle and Ciliberto (1986), estimates
        the whole spectrum of exponents rather than only the largest: it approximates the dynamics around every point
        with a linear map and measures how the product of these maps along the path stretches space in every
        direction.

        The formula for the Eckmann Lyapunov Exponent starts from the spacing m of the returns within a vector, set by
        the embedding dimension E and the number of exponents d:

        - m = (E - 1) / (d - 1)

        Every vector $$X_i$$ holds the d log returns $$x_i$$, $$x_{i+m}$$, ... spaced m periods apart. A linear map
        $$T_i$$ that takes $$X_i$$ to $$X_{i+m}$$ is fitted by least squares on the nearest neighbours of $$X_i$$ by the
        Chebyshev distance (the largest difference of any coordinate). The maps are multiplied along the path with a QR
        decomposition into an orthogonal matrix $$Q_i$$ and an upper triangular matrix $$R_i$$, starting from the Q of the
        step before:

        - T_i * Q_{i-m} = Q_i * R_i

        The diagonal of $$R_i$$ holds the stretching in each direction, so the k-th exponent $$lambda_k$$ is the average
        log of the k-th diagonal element $$R_{i,kk}$$ along the path, per period:

        - lambda_k = mean(ln(abs(R_{i,kk}))) / m

        The exponents run from the largest to the smallest: a positive first exponent points to chaos, as for the
        Rosenstein Lyapunov Exponent, and the number of positive exponents to the number of directions in which the
        dynamics stretch.

        For more information, see the following sources:

        - Rosenstein Lyapunov Exponent: Rosenstein, M.T., Collins, J.J. & De Luca, C.J. (1993). "A practical method
        for calculating largest Lyapunov exponents from small data sets." Physica D, 65(1-2), 117-134.
        - Eckmann Lyapunov Exponent: Eckmann, J.-P., Kamphorst, S.O., Ruelle, D. & Ciliberto, S. (1986). "Liapunov
        exponents from time series." Physical Review A, 34(6), 4971-4979.
        - Rosenstein Lyapunov Exponent, Eckmann Lyapunov Exponent: Takens, F. (1981). "Detecting Strange Attractors in
        Turbulence." Lecture Notes in Mathematics, 898, 366-381.

        Also known as:
        - Rosenstein Lyapunov Exponent: largest Lyapunov exponent, LLE, maximal Lyapunov exponent
        - Eckmann Lyapunov Exponent: Lyapunov spectrum, Lyapunov exponents, Eckmann-Ruelle method

        Referenced against:
        - nolds, lyap_r (Rosenstein Lyapunov Exponent): https://github.com/CSchoel/nolds/blob/0.6.3/nolds/measures.py#L117
        - nolds, lyap_e (Eckmann Lyapunov Exponent): https://github.com/CSchoel/nolds/blob/0.6.3/nolds/measures.py#L400

        Args:
            method (str, optional): The algorithm. Options are: "rosenstein" (Rosenstein Lyapunov Exponent,
                the largest exponent), "eckmann" (Eckmann Lyapunov Exponent, the spectrum). Defaults to
                "rosenstein".
            period (str | None, optional): The data frequency. Options are: "daily", "weekly", "monthly", "quarterly",
                "yearly". Defaults to None, which uses "daily".
            embedding (int, optional): The embedding dimension; for "eckmann", embedding - 1 must be
                a multiple of matrix_dimension - 1. Defaults to 10.
            delay (int, optional): The number of periods between the returns of a vector of the
                Rosenstein method. Defaults to 1.
            min_separation (int | None, optional): The smallest number of periods between a vector
                and its neighbour. Defaults to None, which uses the mean period of the returns
                (one over the power-weighted mean frequency of the periodogram, rounded up) for
                "rosenstein" and 0 for "eckmann".
            trajectory_length (int, optional): The number of periods the pairs of the Rosenstein
                method are followed. Defaults to 20.
            matrix_dimension (int, optional): The number of exponents of the Eckmann method.
                Defaults to 4.
            min_neighbors (int | None, optional): The number of neighbours of every vector of the
                Eckmann method. Defaults to None, which uses min(2 * matrix_dimension,
                matrix_dimension + 4).
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.Series | pd.DataFrame: The largest exponent per asset, or for "eckmann" the
            exponents "Exponent 1" to "Exponent d" per asset (a row per asset), per period.

        Notes:
        - The embedding dimension E is `embedding`, the delay $$tau$$ `delay`, the minimum separation w
          `min_separation`, the number of periods K `trajectory_length`, the number of exponents d
          `matrix_dimension` and the number of neighbours of the Eckmann Lyapunov Exponent `min_neighbors`.
        - Every vector is compared with every other one, so the time grows with the square of the
          number of returns: about 1 second for the Rosenstein and 2 seconds for the Eckmann
          method on ten years of daily returns.
        - The Rosenstein method equals nolds' `lyap_r` with the same delay and minimum separation and a
          polynomial fit.
          The Eckmann method multiplies the maps along each path i, $$i + m$$, $$i + 2 * m$$ and so on, where
          nolds' `lyap_e` multiplies the maps of consecutive vectors; with $$m = 1$$ both are equal, and
          on the Hénon map (largest exponent 0.42) the paths here give 0.42 for $$m = 2$$ and 3, where
          nolds gives 0.45 and 0.47.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["EURUSD", "GCUSD", "BTCUSD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.risk.get_lyapunov_exponent()
        ```

        Which returns:

        |           |   Value |
        |:----------|--------:|
        | EURUSD    |  0.0388 |
        | GCUSD     |  0.0398 |
        | BTCUSD    |  0.0395 |
        | Benchmark |  0.0409 |
        """
        log_returns = self._get_log_prices(period, returns=True)

        if method == "rosenstein":
            lyapunov_exponent = calculate_per_window(
                log_returns,
                fractal_model.get_largest_lyapunov_exponent,
                embedding=embedding,
                delay=delay,
                min_separation=min_separation,
                trajectory_length=trajectory_length,
            )
        elif method == "eckmann":
            lyapunov_exponent = calculate_per_window(
                log_returns,
                fractal_model.get_lyapunov_spectrum,
                embedding=embedding,
                matrix_dimension=matrix_dimension,
                min_neighbors=min_neighbors,
                min_separation=min_separation if min_separation is not None else 0,
            )
        else:
            raise InvalidArgumentError(
                f"method must be one of 'rosenstein' or 'eckmann', "
                f"not {method!r}. Please pass one of these as method."
            )

        return apply_rounding(
            lyapunov_exponent, rounding if rounding is not None else self._rounding
        )

    @handle_portfolio
    @handle_errors
    def get_partial_moment(
        self,
        period: str | None = None,
        order: float = 1,
        minimum_acceptable_return: float | str = 0.0,
        side: str = "lower",
        root: bool = False,
        within_period: bool = False,
        rolling: int | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Lower (or Upper) Partial Moment: how often and how far the returns of an
        investment portfolio or asset fall below (or rise above) a minimum acceptable return.

        A partial moment measures only one side of the return distribution: the lower partial moment
        averages the shortfalls below a minimum acceptable return (MAR) raised to a power, the order, and
        the upper partial moment does the same for the returns above it. The order sets what is measured:
        order 0 is how often the returns fall below the MAR (the downside frequency), order 1 how far they
        fall below it on average (the downside potential, the expected shortfall below the target), order 2
        the downside variance behind the Sortino Ratio and higher orders the weight of the extreme losses.

        Fishburn (1977) puts a lower partial moment in place of the variance for investors who care about losses rather
        than about deviations in either direction, and the ratio of an upper to a lower partial moment of order 1 is the
        Omega Ratio. Partial moments are also the building blocks of the Upside Potential Ratio.

        The formula for the Lower and Upper Partial Moments is as follows:

        - Lower Partial Moment = sum(t=1..n, max(MAR - Return_t, 0)^`order`) / n
        - Upper Partial Moment = sum(t=1..n, max(Return_t - MAR, 0)^`order`) / n

        Where MAR is the minimum acceptable return, order the power the distances are raised to and n the number of
        all returns, so the returns on the other side of the MAR count as zero rather than being left out. Of order 0
        the moment counts the returns strictly below (or above) the MAR, as a share of all returns. Raised to the
        power 1 / order (its root), order 2 becomes the Downside Deviation (the lower side) or the Upside Deviation
        (the upper side). With the mean of each sample as the MAR it gives the semi-moments around the mean (order 2:
        the semi-variance with n in the denominator).

        A higher Lower Partial Moment means more and larger shortfalls below the MAR, and the order decides how much each one counts. Read order 0 as a share of periods below the MAR, and higher orders as giving
        more weight to the largest losses, so that the worst few returns dominate the figure. Compare figures only at
        the same order and MAR. The Upper Partial Moment is read the same way for gains: a higher one means larger or
        more frequent returns above the MAR.

        For more information, see the following sources:

        - Bawa, V.S. (1975). "Optimal Rules for Ordering Uncertain Prospects." Journal of Financial
        Economics, 2(1), 95-121.
        - Fishburn, P.C. (1977). "Mean-Risk Analysis with Risk Associated with Below-Target Returns."
        The American Economic Review, 67(2), 116-126.
        - Bacon, C.R. (2008). "Practical Portfolio Performance Measurement and Attribution." John Wiley &
        Sons, chapter 4 (Downside Potential, Downside and Upside Frequency, Upside Potential).

        Also known as: LPM, UPM, semi-moment.

        Referenced against:
        - Riskfolio-Lib, LPM: https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/risk.html#RiskFunctions.LPM
        - Riskfolio-Lib, SemiKurtosis: https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/risk.html#RiskFunctions.SemiKurtosis
        - skfolio, first_lower_partial_moment: https://skfolio.org/generated/skfolio.measures.first_lower_partial_moment.html
        - skfolio, fourth_lower_partial_moment: https://skfolio.org/generated/skfolio.measures.fourth_lower_partial_moment.html

        Shares similar logic:
        - PerformanceAnalytics (R), DownsideFrequency: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/DownsideFrequency.R#L35
        - PerformanceAnalytics (R), UpsideFrequency: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/UpsideFrequency.R#L35
        - PerformanceAnalytics (R), UpsideRisk: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/UpsideRisk.R#L54
        - PerformanceAnalytics (R), DownsidePotential: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/DownsideDeviation.R#L166
        - PerformanceAnalytics (R), lpm: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/lpm.R#L23

        Args:
            period (str, optional): The data frequency for returns. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "daily".
            order (float, optional): The order of the moment, 0 or higher: 0 for the frequency, 1 for the
            potential, 2 for the variance and higher orders for the extremes. Defaults to 1.
            minimum_acceptable_return (float | str, optional): The minimum acceptable return (MAR) per
            observation of the chosen `period` (e.g. per day), or "mean" for the mean of each sample.
            Defaults to 0.0.
            side (str, optional): The side of the MAR. Options are: "lower" (the returns below the MAR),
            "upper" (the returns above it). Defaults to "lower".
            root (bool, optional): Whether to raise the moment to the power 1 / order, which needs an
            order above 0. Defaults to False.
            within_period (bool, optional): Whether to calculate the Partial Moment within the specified period or
            for the entire period. Thus whether to look at the Partial Moment within a specific year (if period =
            'yearly') or look at the entirety of all years. Defaults to False.
            Note that this requires intraday data when period = 'daily', since a
            single day only nests observations when intraday data was fetched.
            rolling (int, optional): The rolling window size to use for the calculation. If set, the Partial Moment
            is calculated over a rolling window of this many periods across the full return history
            instead of per `period`. At least 2. Defaults to None.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the Partial Moment values over time.
            Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.Series | pd.DataFrame: Partial Moment values, per ticker, or per period (or date) and ticker.

        Notes:
        - The lower partial moment of order 1 agrees with PerformanceAnalytics' DownsidePotential and
        Riskfolio-Lib's LPM of order 1, order 0 equals DownsideFrequency (UpsideFrequency on the upper side)
        and the upper side of order 1 and 2 equals the potential and the variance of UpsideRisk.
        - With the mean as the MAR, order 1 and 4 agree with skfolio's `first_lower_partial_moment` and
        `fourth_lower_partial_moment`. Riskfolio-Lib's LPM of order 2 divides by $$n - 1$$ instead of n and
        takes the root, and PerformanceAnalytics' lpm divides by the number of returns below the
        threshold. Riskfolio-Lib's SemiKurtosis is the square of the root of order 4 around the mean, and
        its EvenSemiMoment of p the (order 2p) moment to the power $$1 / p$$.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["JPM", "GS", "MS"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.risk.get_partial_moment(period="yearly", within_period=True)
        ```

        Which returns:

        |      |    JPM |     GS |     MS |   Benchmark |
        |:-----|-------:|-------:|-------:|------------:|
        | 2021 | 0.0048 | 0.0055 | 0.0057 |      0.0026 |
        | 2022 | 0.0074 | 0.0072 | 0.0081 |      0.0063 |
        | 2023 | 0.0041 | 0.0053 | 0.0056 |      0.0028 |
        | 2024 | 0.0041 | 0.0046 | 0.0048 |      0.0025 |
        | 2025 | 0.0048 | 0.0059 | 0.0057 |      0.0034 |
        """
        period = period if period else "daily"
        returns = self._get_measure_returns(period, within_period, rolling, growth)

        result = risk_model.get_partial_moment(
            returns,
            order=order,
            minimum_acceptable_return=minimum_acceptable_return,
            side=side,
            root=root,
            window_size=rolling,
        )

        return self._finalize_measure(
            result,
            bool(rolling or within_period),
            rounding,
            growth,
            lag,
            standardize,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_central_moment(
        self,
        period: str | None = None,
        order: int = 3,
        within_period: bool = False,
        rolling: int | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate a Central Moment: the average deviation of the returns of an investment portfolio or
        asset from their mean raised to a power, the spread, asymmetry or tails in the return units raised to that power.

        A central moment is the average deviation from the mean return raised to a power, the order. The second central
        moment is the (population) variance, the third measures the asymmetry of the return distribution in cubed return
        units (negative when the large deviations are losses) and the fourth the weight of the tails. Unlike the
        skewness and kurtosis, which divide by a power of the standard deviation, they keep the scale of the returns, so
        a volatile asset has larger moments, and they are the building blocks of the moment-based risk measures of
        portfolio optimization, such as the square-root kurtosis.

        The formula for the Central Moment is as follows:

        - Central Moment = sum(t=1..n, (Return_t - Mean)^`order`) / n

        Where Mean is the average return, n the number of returns of the sample and order the power the deviations are
        raised to (3 by default; the population moment, without a bias adjustment). By default it runs over all daily
        returns in the date range; it can also be taken within each period or over a rolling window of the chosen
        period's returns.

        The moments are the raw material of the shape statistics: the skewness is the third central moment divided by
        the second to the power 1.5, and the kurtosis the fourth divided by the square of the second. Keeping the scale
        is what makes them useful in a portfolio: the fourth moment of a portfolio follows from the co-moments of its
        holdings (the coskewness and cokurtosis of the performance module), and the square root of the fourth central
        moment is a risk measure in the unit of the variance that an optimizer can minimize to avoid fat tails. Odd
        moments carry the sign of the asymmetry, even moments are always positive.

        Because they are not standardized, central moments of assets with different volatility do not compare directly:
        a stock with twice the volatility of another has a fourth moment sixteen times as large for the same tail shape,
        so use the skewness and kurtosis to compare shapes. The higher the order, the more a few extreme returns
        dominate: the fourth moment of a year of daily returns can rest on a single day, so the estimate is very noisy,
        and for very fat-tailed returns the higher moments may not even exist, as Mandelbrot (1963) argued for the
        variance of price changes. The population moments are biased in small samples, unlike the bias-adjusted skewness
        and kurtosis of the same module. The L-moments of the risk module describe the same shape with less sensitivity
        to outliers.

        For more information, see the following papers:

        - Joanes, D.N. and Gill, C.A. (1998). "Comparing Measures of Sample Skewness and Kurtosis." Journal of the Royal
          Statistical Society: Series D (The Statistician), 47(1), 183-189.
          https://doi.org/10.1111/1467-9884.00122
        - Mandelbrot, B. (1963). "The Variation of Certain Speculative Prices." The Journal of Business, 36(4), 394-419.
          https://doi.org/10.1086/294632

        Also known as: moment about the mean, third central moment, fourth central moment.

        Referenced against:
        - skfolio, third_central_moment: https://skfolio.org/generated/skfolio.measures.third_central_moment.html
        - skfolio, fourth_central_moment: https://skfolio.org/generated/skfolio.measures.fourth_central_moment.html
        - Riskfolio-Lib, Kurtosis: https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/risk.html#RiskFunctions.Kurtosis

        Shares similar logic:
        - Riskfolio-Lib, EvenMoment: https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/risk.html#RiskFunctions.EvenMoment
        - PerformanceAnalytics (R), centeredmoment: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/CoMoments.R#L127

        Args:
            period (str, optional): The data frequency for returns. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "daily".
            order (int, optional): The order of the moment, an integer of 2 or higher. Defaults to 3.
            within_period (bool, optional): Whether to calculate the Central Moment within the specified period or
            for the entire period. Thus whether to look at the Central Moment within a specific year (if period =
            'yearly') or look at the entirety of all years. Defaults to False.
            Note that this requires intraday data when period = 'daily', since a
            single day only nests observations when intraday data was fetched.
            rolling (int, optional): The rolling window size to use for the calculation. If set, the Central Moment
            is calculated over a rolling window of this many periods across the full return history
            instead of per `period`. At least 2. Defaults to None.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the Central Moment values over time.
            Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.Series | pd.DataFrame: Central Moment values, per ticker, or per period (or date) and ticker.

        Notes:
        - Order 3 and 4 agree with skfolio's `third_central_moment` and `fourth_central_moment` and
        PerformanceAnalytics' centeredmoment. Riskfolio-Lib's kurtosis is the square root of order 4 and
        its EvenMoment of p the (order 2p) moment to the power 1 / p.
        - The moments of daily returns are small numbers (order 4 of a stock is about 1e-7), so use the
        rounding parameter to show them.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["XOM", "CVX", "COP"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.risk.get_central_moment(period="yearly", within_period=True, order=4, rounding=10)
        ```

        Which returns:

        |      |       XOM |       CVX |        COP |   Benchmark |
        |:-----|----------:|----------:|-----------:|------------:|
        | 2021 | 3.194e-07 | 1.706e-07 | 7.526e-07  |   1.61e-08  |
        | 2022 | 8.624e-07 | 8.274e-07 | 2.0632e-06 |   1.797e-07 |
        | 2023 | 2.417e-07 | 2.375e-07 | 6.268e-07  |   1.29e-08  |
        | 2024 | 6.71e-08  | 8.64e-08  | 2.004e-07  |   1.85e-08  |
        | 2025 | 2.85e-07  | 5.392e-07 | 1.8409e-06 |   5.877e-07 |
        """
        period = period if period else "daily"
        returns = self._get_measure_returns(period, within_period, rolling, growth)

        result = dispersion_model.get_central_moment(
            returns, order=order, window_size=rolling
        )

        return self._finalize_measure(
            result,
            bool(rolling or within_period),
            rounding,
            growth,
            lag,
            standardize,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_worst_realization(
        self,
        period: str | None = None,
        within_period: bool = False,
        rolling: int | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Worst Realization: the lowest return of an investment portfolio or asset, the loss
        on the worst day (or week, month) of the sample.

        The Worst Realization is the lowest return of the sample, the loss on the worst day (or week, month). It is the
        most conservative measure of the risk in the left tail: the limit of the Value at Risk and Conditional Value at
        Risk as their tail probability goes to 0, and the risk measure of Young's (1998) minimax portfolio, which
        minimizes the worst loss rather than the variance. It answers the plainest risk question there is: what was the
        worst that happened?

        The formula for the Worst Realization is as follows:

        - Worst Realization = min(Return_t)

        Where $$Return_t$$ are the returns of the sample, by default all daily returns in the date range; it can also be
        taken within each period or over a rolling window of the chosen period's returns. It is a return, negative for a
        loss, so a Worst Realization of -0.12 is a loss of 12% on the worst day.

        Young chose it because it needs no assumption about the distribution of the returns and turns portfolio
        selection into a linear program, and because it suits an investor who is averse to the worst outcome rather than
        to variation in general. Compare it with the Value at Risk and the Conditional Value at Risk at a small tail
        probability: when the Worst Realization is far below them, the worst day was an outlier even within the tail. A
        daily Worst Realization compared with the volatility of the daily returns shows how many standard deviations the
        worst day was, which for many stocks is far more than the normal distribution allows in a sample of that size.

        As it rests on a single observation, the Worst Realization moves in jumps and depends on the length of the
        sample: a longer history can only add worse days, so assets compare only over the same dates and frequency. It
        says nothing about how often large losses occur or how they follow each other: a single crash day and a slow
        slide of many small losses can have very different Worst Realizations and the same drawdown, which the Maximum
        Drawdown captures. An asset that has not lived through a crisis looks safe on it simply because its worst day
        has not come yet. The best counterpart on the upside is the maximum daily return of the performance module,
        which ranks assets by their best day.

        For more information, see the following paper:

        - Young, M.R. (1998). "A Minimax Portfolio Selection Rule with Linear Programming Solution." Management Science,
          44(5), 673-683.

        Also known as: worst return, minimax risk, maximum loss.

        Referenced against:
        - Riskfolio-Lib, WR: https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/risk.html#RiskFunctions.WR
        - skfolio, worst_realization: https://skfolio.org/generated/skfolio.measures.worst_realization.html

        Args:
            period (str, optional): The data frequency for returns. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "daily".
            within_period (bool, optional): Whether to calculate the Worst Realization within the specified period or
            for the entire period. Thus whether to look at the Worst Realization within a specific year (if period =
            'yearly') or look at the entirety of all years. Defaults to False.
            Note that this requires intraday data when period = 'daily', since a
            single day only nests observations when intraday data was fetched.
            rolling (int, optional): The rolling window size to use for the calculation. If set, the Worst Realization
            is calculated over a rolling window of this many periods across the full return history
            instead of per `period`. At least 2. Defaults to None.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the Worst Realization values over time.
            Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.Series | pd.DataFrame: Worst Realization values, per ticker, or per period (or date) and ticker.

        Notes:
        - Riskfolio-Lib's WR and skfolio's `worst_realization` report the loss as a positive number
        (-min(Return)); the Toolkit keeps the sign of the return.
        - The result is a return, negative for a loss, as the Value at Risk and Conditional Value at Risk of the
        Toolkit are.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["NVDA", "AMD", "INTC"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.risk.get_worst_realization(period="yearly", within_period=True)
        ```

        Which returns:

        |      |    NVDA |     AMD |    INTC |   Benchmark |
        |:-----|--------:|--------:|--------:|------------:|
        | 2021 | -0.0821 | -0.062  | -0.1168 |     -0.0244 |
        | 2022 | -0.0951 | -0.1387 | -0.0856 |     -0.0435 |
        | 2023 | -0.0589 | -0.0922 | -0.0641 |     -0.0201 |
        | 2024 | -0.1    | -0.1062 | -0.2606 |     -0.0298 |
        | 2025 | -0.1697 | -0.089  | -0.115  |     -0.0585 |
        """
        period = period if period else "daily"
        returns = self._get_measure_returns(period, within_period, rolling, growth)

        result = dispersion_model.get_worst_realization(returns, window_size=rolling)

        return self._finalize_measure(
            result,
            bool(rolling or within_period),
            rounding,
            growth,
            lag,
            standardize,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_gini_mean_difference(
        self,
        period: str | None = None,
        within_period: bool = False,
        rolling: int | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Gini Mean Difference (GMD): how far apart two returns of an investment portfolio or
        asset lie on average, a measure of dispersion that does not square the deviations.

        The Gini Mean Difference is the average absolute difference between two returns drawn from the
        sample, a measure of dispersion that, unlike the standard deviation, does not square the
        deviations and needs no mean to measure them from. Yitzhaki (1982) showed that, unlike the variance,
        it is consistent with second-degree stochastic dominance, which makes it a sound risk measure for
        returns that are not normally distributed. For a normal distribution it equals 2σ / √π, about 1.13
        times the standard deviation.

        The formula for the Gini Mean Difference is as follows:

        - Gini Mean Difference = sum(i=1..n, sum(j=1..n, abs(Return_i - Return_j))) / (n * (n - 1))

        Where the double sum runs over every pair of the n returns. It is calculated as an ordered weighted
        average (OWA) of the returns sorted from low to high, with weight 2 * (2i - 1 - n) / (n * (n - 1))
        on the i-th lowest (Cajas 2021), and equals twice the second L-moment.

        A higher Gini Mean Difference means the returns lie further apart on average, in the units of the returns. As a
        mean of absolute differences it weighs every gap equally, while the standard deviation squares the deviations,
        so a few extreme returns raise the standard deviation more than they raise this figure. A low ratio of the two
        therefore points to such outliers. Compare the figure across assets over the same window.

        For more information, see the following sources:

        - Yitzhaki, S. (1982). "Stochastic Dominance, Mean Variance, and Gini's Mean Difference." The
        American Economic Review, 72(1), 178-185.
        - Cajas, D. (2021). "OWA Portfolio Optimization: A Disciplined Convex Programming Framework."
        SSRN Electronic Journal.

        Also known as: GMD, Gini's mean difference, mean absolute difference.

        Referenced against:
        - Riskfolio-Lib, GMD: https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/risk.html#RiskFunctions.GMD
        - skfolio, gini_mean_difference: https://skfolio.org/generated/skfolio.measures.gini_mean_difference.html

        Shares similar logic:
        - Riskfolio-Lib, owa_gmd: https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/auxiliary.html#OwaWeights.owa_gmd

        Args:
            period (str, optional): The data frequency for returns. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "daily".
            within_period (bool, optional): Whether to calculate the Gini Mean Difference within the specified period or
            for the entire period. Thus whether to look at the Gini Mean Difference within a specific year (if period =
            'yearly') or look at the entirety of all years. Defaults to False.
            Note that this requires intraday data when period = 'daily', since a
            single day only nests observations when intraday data was fetched.
            rolling (int, optional): The rolling window size to use for the calculation. If set, the Gini Mean Difference
            is calculated over a rolling window of this many periods across the full return history
            instead of per `period`. At least 2. Defaults to None.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the Gini Mean Difference values over time.
            Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.Series | pd.DataFrame: Gini Mean Difference values, per ticker, or per period (or date) and ticker.

        Notes:
        - The result agrees with Riskfolio-Lib's GMD and skfolio's `gini_mean_difference`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["MCD", "SBUX", "CMG"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.risk.get_gini_mean_difference(period="yearly", within_period=True)
        ```

        Which returns:

        |      |    MCD |   SBUX |    CMG |   Benchmark |
        |:-----|-------:|-------:|-------:|------------:|
        | 2021 | 0.0104 | 0.0149 | 0.0174 |      0.009  |
        | 2022 | 0.0136 | 0.0244 | 0.0274 |      0.0171 |
        | 2023 | 0.0098 | 0.0142 | 0.0158 |      0.0093 |
        | 2024 | 0.012  | 0.0189 | 0.0194 |      0.0086 |
        | 2025 | 0.0126 | 0.022  | 0.0237 |      0.0112 |
        """
        period = period if period else "daily"
        returns = self._get_measure_returns(period, within_period, rolling, growth)

        result = dispersion_model.get_gini_mean_difference(returns, window_size=rolling)

        return self._finalize_measure(
            result,
            bool(rolling or within_period),
            rounding,
            growth,
            lag,
            standardize,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_tail_gini(
        self,
        period: str | None = None,
        alpha: float = 0.05,
        points: int = 100,
        within_period: bool = False,
        rolling: int | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Tail Gini: the loss in the worst tail of the returns of an investment portfolio or
        asset, weighing the worst returns within that tail most.

        The Tail Gini of Furman, Wang and Zitikis (2017) measures the loss in the worst tail of the returns, the alpha
        share of the worst returns, together with the variability within that tail. Cajas (2021) writes it as a
        weighted average of the Conditional Value at Risk at tail probabilities from 0.0001 up to alpha, which puts more
        weight on the worst returns within the tail than the Conditional Value at Risk at alpha, which weighs every
        return in the tail equally. It is therefore always at or below the Conditional Value at Risk and above the Worst
        Realization.

        The formula for the Tail Gini is as follows:

        - Tail Gini = sum(j=1..m, c_j * CVaR(alpha_j))
        - c_1 = alpha_2 * alpha_1 / alpha^2
        - c_j = (alpha_{j+1} - alpha_{j-1}) * alpha_j / alpha^2
        - c_m = (alpha_m - alpha_{m-1}) / alpha

        Where $$c_j$$ is the weight of the j-th tail probability, the middle one for $$j = 2$$ to $$m - 1$$,
        $$alpha_1$$ to $$alpha_m = alpha$$ are m evenly spaced tail probabilities from 0.0001 to alpha (the number of
        points) and $$CVaR(alpha_j)$$ is the average of the $$alpha_j$$ share of the lowest returns, the return at the
        boundary counting
        with its fraction (the ordered weighted average of Cajas 2021).

        A more negative Tail Gini means a larger loss in the worst alpha share of the returns, weighted toward the very
        worst of them. Compare it with the Conditional Value at Risk at the same alpha: because the Tail Gini puts more
        weight on the worst returns, it is at or below the CVaR, and a figure close to the CVaR means the tail losses
        are about evenly sized. A larger gap between the two means a few extreme returns carry most of the tail loss.

        For more information, see the following sources:

        - Furman, E., Wang, R. and Zitikis, R. (2017). "Gini-type Measures of Risk and Variability: Gini
        Shortfall, Capital Allocations, and Heavy-tailed Risks." Journal of Banking & Finance, 83, 70-84.
        - Cajas, D. (2021). "OWA Portfolio Optimization: A Disciplined Convex Programming Framework."
        SSRN Electronic Journal.

        Also known as: TG, Gini shortfall, tail Gini risk.

        Referenced against:
        - Riskfolio-Lib, TG: https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/risk.html#RiskFunctions.TG

        Shares similar logic:
        - Riskfolio-Lib, owa_tg: https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/auxiliary.html#OwaWeights.owa_tg

        Args:
            period (str, optional): The data frequency for returns. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "daily".
            alpha (float, optional): The tail probability, between 0.0001 and 1. Defaults to 0.05.
            points (int, optional): The number of tail probabilities the Conditional Value at Risk
            is averaged over. Defaults to 100.
            within_period (bool, optional): Whether to calculate the Tail Gini within the specified period or
            for the entire period. Thus whether to look at the Tail Gini within a specific year (if period =
            'yearly') or look at the entirety of all years. Defaults to False.
            Note that this requires intraday data when period = 'daily', since a
            single day only nests observations when intraday data was fetched.
            rolling (int, optional): The rolling window size to use for the calculation. If set, the Tail Gini
            is calculated over a rolling window of this many periods across the full return history
            instead of per `period`. At least 2. Defaults to None.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the Tail Gini values over time.
            Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.Series | pd.DataFrame: Tail Gini values, per ticker, or per period (or date) and ticker.

        Notes:
        - The result agrees with Riskfolio-Lib's TG with the opposite sign: Riskfolio-Lib reports the loss as
        a positive number. Its Conditional Value at Risk is the exact one of Rockafellar and Uryasev
        (2002), which can differ slightly from the average of the returns below the interpolated quantile
        that `get_conditional_value_at_risk` takes.
        - The result is a return, negative for a loss, as the Conditional Value at Risk of the Toolkit is.
        - The default alpha is 0.05 with 100 points.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["TSLA", "F", "GM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.risk.get_tail_gini(period="yearly", within_period=True)
        ```

        Which returns:

        |      |    TSLA |       F |      GM |   Benchmark |
        |:-----|--------:|--------:|--------:|------------:|
        | 2021 | -0.0785 | -0.0558 | -0.056  |     -0.0207 |
        | 2022 | -0.1    | -0.0823 | -0.0642 |     -0.0365 |
        | 2023 | -0.0832 | -0.0642 | -0.0462 |     -0.0168 |
        | 2024 | -0.0902 | -0.0719 | -0.0542 |     -0.0218 |
        | 2025 | -0.099  | -0.0526 | -0.0582 |     -0.0348 |
        """
        validate_alpha(alpha)
        period = period if period else "daily"
        returns = self._get_measure_returns(period, within_period, rolling, growth)

        result = dispersion_model.get_tail_gini(
            returns, alpha=alpha, points=points, window_size=rolling
        )

        return self._finalize_measure(
            result,
            bool(rolling or within_period),
            rounding,
            growth,
            lag,
            standardize,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_risk_range(
        self,
        period: str | None = None,
        measure: str = "range",
        alpha: float = 0.05,
        beta: float | None = None,
        points: int = 100,
        within_period: bool = False,
        rolling: int | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate a Range measure: how far the gain tail of the returns of an investment portfolio or
        asset lies from its loss tail.

        The Range is the distance between the best and the worst return. Cajas (2021) generalizes it to the tails: the VaR
        Range is the distance between the $$1 - beta$$ and the alpha quantile, the CVaR Range between the average return
        in the best $$beta$$ share and in the worst $$alpha$$ share of the returns and the Tail Gini Range between the
        Tail Gini of the gains and of the losses. The EVaR Range does the same with the historic Entropic Value at Risk,
        the most severe of these tail measures.

        These ranges measure the width of the distribution where it matters most, without the assumption of symmetry
        behind the standard deviation, and with beta different from alpha they weigh the gains and the losses
        differently. The VaR Range at alpha = beta = 0.25 is the interquartile range.

        The formula for the Range measures is as follows:

        - Range = max(Return) - min(Return)
        - VaR Range = Quantile(Return, 1 - beta) - Quantile(Return, alpha)
        - CVaR Range = -CVaR(-Return, beta) - CVaR(Return, alpha)
        - Tail Gini Range = -Tail Gini(-Return, beta) - Tail Gini(Return, alpha)
        - EVaR Range = -EVaR(-Return, beta) - EVaR(Return, alpha)

        Where $$alpha$$ is the share of the returns in the loss tail and beta that in the gain tail, the quantiles are
        interpolated linearly and the CVaR is the average of the returns beyond the quantile (the returns at or below
        $$Quantile(Return, alpha)$$ for the losses and at or above $$Quantile(Return, 1 - beta)$$ for the gains), as in
        the historic Value at Risk and Conditional Value at Risk. The Tail Gini is the Tail Gini of the losses and the
        EVaR the historic Entropic Value at Risk, each a return, negative for a loss, and measured on the negated returns
        for the gains.

        A higher Range means the gain tail lies further from the loss tail, so the distribution is wider where it
        matters. The tail ranges take alpha and beta, so compare them only at the same alpha and beta. The plain Range
        is the most sensitive to a single extreme return, so compare it with the VaR Range, which ignores everything
        beyond the quantiles; a Range much wider than the VaR Range points to extreme returns doing the work.

        For more information, see the following sources:

        - Cajas, D. (2021). "OWA Portfolio Optimization: A Disciplined Convex Programming Framework."
        SSRN Electronic Journal.

        Also known as: return range, VaR range, CVaR range, Tail Gini range, EVaR range.

        Referenced against:
        - Riskfolio-Lib, RG (Range): https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/risk.html#RiskFunctions.RG
        - Riskfolio-Lib, TGRG (Tail Gini Range): https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/risk.html#RiskFunctions.TGRG
        - Riskfolio-Lib, EVRG (EVaR Range): https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/risk.html#RiskFunctions.EVRG

        Shares similar logic:
        - Riskfolio-Lib, VRG (VaR Range): https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/risk.html#RiskFunctions.VRG
        - Riskfolio-Lib, CVRG (CVaR Range): https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/risk.html#RiskFunctions.CVRG

        Args:
            period (str, optional): The data frequency for returns. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "daily".
            measure (str, optional): The range to calculate. Options are: "range" (Range), "var" (VaR
            Range), "cvar" (CVaR Range), "tail_gini" (Tail Gini Range), "evar" (EVaR Range). Defaults to
            "range".
            alpha (float, optional): The tail probability of the losses, between 0 and 1 (between 0.0001
            and 1 for the Tail Gini). Defaults to 0.05.
            beta (float | None, optional): The tail probability of the gains. Defaults to None, which uses
            alpha.
            points (int, optional): The number of tail probabilities of the Tail Gini Range.
            Defaults to 100.
            within_period (bool, optional): Whether to calculate the Risk Range within the specified period or
            for the entire period. Thus whether to look at the Risk Range within a specific year (if period =
            'yearly') or look at the entirety of all years. Defaults to False.
            Note that this requires intraday data when period = 'daily', since a
            single day only nests observations when intraday data was fetched.
            rolling (int, optional): The rolling window size to use for the calculation. If set, the Risk Range
            is calculated over a rolling window of this many periods across the full return history
            instead of per `period`. At least 2. Defaults to None.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the Risk Range values over time.
            Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.Series | pd.DataFrame: Range values, per ticker, or per period (or date) and ticker.

        Notes:
        - The Range, the Tail Gini Range and the EVaR Range agree with Riskfolio-Lib's RG, TGRG and EVRG.
        Riskfolio-Lib's VRG and CVRG take the order statistic at $$ceil(alpha * n)$$ instead of the interpolated quantile
        and the exact Conditional Value at Risk of Rockafellar and Uryasev (2002), so the VaR Range and CVaR Range differ
        slightly from them and equal the difference of the Toolkit's own historic Value at Risk and Conditional Value at
        Risk of the gains and the losses instead.
        - The result is a positive decimal.
        - Related measures: `get_value_at_risk`, `get_conditional_value_at_risk`, `get_tail_gini`,
          `get_entropic_value_at_risk`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AMZN", "WMT", "COST"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.risk.get_risk_range(period="yearly", within_period=True, measure="cvar")
        ```

        Which returns:

        |      |   AMZN |    WMT |   COST |   Benchmark |
        |:-----|-------:|-------:|-------:|------------:|
        | 2021 | 0.065  | 0.0457 | 0.05   |      0.0352 |
        | 2022 | 0.1352 | 0.0736 | 0.0879 |      0.0634 |
        | 2023 | 0.0913 | 0.0393 | 0.0523 |      0.0332 |
        | 2024 | 0.0772 | 0.0485 | 0.0499 |      0.0352 |
        | 2025 | 0.0975 | 0.0728 | 0.0631 |      0.0538 |
        """
        validate_alpha(alpha)
        period = period if period else "daily"
        returns = self._get_measure_returns(period, within_period, rolling, growth)

        result = dispersion_model.get_risk_range(
            returns,
            measure=measure,
            alpha=alpha,
            beta=beta,
            points=points,
            window_size=rolling,
        )

        return self._finalize_measure(
            result,
            bool(rolling or within_period),
            rounding,
            growth,
            lag,
            standardize,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_l_moment(
        self,
        period: str | None = None,
        order: int = 2,
        ratio: bool = False,
        within_period: bool = False,
        rolling: int | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate an L-moment, or an L-moment ratio: the location, spread, asymmetry or tails of the
        returns of an investment portfolio or asset, robust to a few extreme returns.

        L-moments (Hosking 1990) describe the location, scale and shape of a distribution as the ordinary
        moments do, but as linear combinations of the sorted returns rather than powers of the deviations.
        This makes them far less sensitive to a few extreme returns and well defined whenever the mean is:
        the L-skewness and L-kurtosis of a sample are bounded and nearly unbiased, where the sample skewness
        and kurtosis of fat-tailed returns are dominated by the largest move. The first L-moment is the
        mean, the second a measure of scale (half the Gini Mean Difference), and the ratios of the third and
        fourth to the second, the L-skewness and L-kurtosis, measure the asymmetry and the tails. For a
        normal distribution the L-skewness is 0 and the L-kurtosis 0.1226.

        The formula for the L-moments is as follows:

        - lambda_k = sum(i=1..n, w_i * Return_i)
        - w_i = sum(j=0..k-1, (-1)^j * C(k - 1, j) * C(i - 1, k - 1 - j) * C(n - i, j)) / (k * C(n, k))
        - tau_k = lambda_k / lambda_2 if k >= 3
        - tau_2 = lambda_2 / lambda_1

        Where $$lambda_k$$ is the L-moment, $$tau_k$$ the L-moment ratio ($$tau_2$$ the L-CV), $$Return_i$$ the i-th
        lowest of the n returns, k the order and C the binomial coefficient. These are Hosking's unbiased sample
        L-moments, written as an ordered weighted average as in Cajas (2021).

        An L-moment of order 1 is the average return, in return units. A positive L-skewness means the returns have a
        longer right tail of gains, and a negative one a longer left tail of losses, where a normal distribution has an
        L-skewness of zero. A higher L-kurtosis means fatter tails than the normal distribution's, and the ratios are
        unitless, so compare them across assets over the same window rather than the scale alone.

        For more information, see the following sources:

        - Hosking, J.R.M. (1990). "L-moments: Analysis and Estimation of Distributions using Linear
        Combinations of Order Statistics." Journal of the Royal Statistical Society: Series B, 52(1),
        105-124.
        - Cajas, D. (2021). "OWA Portfolio Optimization: A Disciplined Convex Programming Framework."
        SSRN Electronic Journal.

        Also known as: L-moments, L-scale, L-skewness, L-kurtosis, L-CV, linear moments.

        Referenced against:
        - Riskfolio-Lib, L_Moment: https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/risk.html#RiskFunctions.L_Moment
        - scipy, lmoment: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.lmoment.html

        Shares similar logic:
        - Riskfolio-Lib, owa_l_moment: https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/auxiliary.html#OwaWeights.owa_l_moment

        Args:
            period (str, optional): The data frequency for returns. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "daily".
            order (int, optional): The order k, an integer of 1 or higher (1 is the mean, 2 the L-scale,
            3 with ratio=True the L-skewness and 4 the L-kurtosis). Defaults to 2.
            ratio (bool, optional): Whether to return the L-moment ratio, which needs an order of 2 or
            higher. Defaults to False.
            within_period (bool, optional): Whether to calculate the L-moment within the specified period or
            for the entire period. Thus whether to look at the L-moment within a specific year (if period =
            'yearly') or look at the entirety of all years. Defaults to False.
            Note that this requires intraday data when period = 'daily', since a
            single day only nests observations when intraday data was fetched.
            rolling (int, optional): The rolling window size to use for the calculation. If set, the L-moment
            is calculated over a rolling window of this many periods across the full return history
            instead of per `period`. At least 2. Defaults to None.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the L-moment values over time.
            Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.Series | pd.DataFrame: L-moment values, per ticker, or per period (or date) and ticker.

        Notes:
        - The L-moments agree with Riskfolio-Lib's `L_Moment` and scipy's lmoment, and the ratios with the
        standardized L-moments of scipy's lmoment.
        - A sample needs at least `order` returns, fewer give NaN.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["PFE", "MRK", "JNJ"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.risk.get_l_moment(period="yearly", within_period=True, order=3, ratio=True)
        ```

        Which returns:

        |      |     PFE |     MRK |     JNJ |   Benchmark |
        |:-----|--------:|--------:|--------:|------------:|
        | 2021 |  0.1252 | -0.0172 | -0.0248 |     -0.0386 |
        | 2022 |  0.0344 |  0.0321 |  0.0518 |      0.0138 |
        | 2023 | -0.0124 | -0.0261 | -0.0389 |     -0.0039 |
        | 2024 |  0.0588 | -0.0149 |  0.0183 |     -0.0586 |
        | 2025 | -0.0016 | -0.0154 | -0.0189 |     -0.0597 |
        """
        period = period if period else "daily"
        returns = self._get_measure_returns(period, within_period, rolling, growth)

        result = dispersion_model.get_l_moment(
            returns, order=order, ratio=ratio, window_size=rolling
        )

        return self._finalize_measure(
            result,
            bool(rolling or within_period),
            rounding,
            growth,
            lag,
            standardize,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_l_moment_risk_measure(
        self,
        period: str | None = None,
        order: int = 4,
        method: Literal["msd", "mss", "crra"] = "msd",
        risk_aversion: float = 0.5,
        max_weight: float = 0.5,
        within_period: bool = False,
        rolling: int | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the L-moment Convex Risk Measure: one risk figure for the spread, skew and tails of the
        returns of an investment portfolio or asset, robust to outliers.

        The L-moment Convex Risk Measure of Cajas (2023) combines the L-moments of order 2 up to a chosen order into one
        convex risk measure: a weighted sum of the L-scale, minus the L-moment of order 3 (so a negative skew adds risk),
        plus that of order 4 and so on, with weights that are non-negative, sum to 1 and decrease with the order. It
        captures the dispersion, the skew and the tails of the returns in one figure that is as robust to outliers as
        the L-moments themselves.

        The weights are chosen so that the ordered weighted average they imply puts at least as much weight on every
        worse return, which keeps the measure convex and therefore usable in portfolio optimization.

        The formula for the L-moment Convex Risk Measure is as follows:

        - L Moment Convex Risk Measure = sum(k=2..`order`, phi_k * (-1)^k * lambda_k)
        - sum(k=2..`order`, phi_k) = 1
        - phi_k >= 0
        - phi_k <= `max_weight`
        - phi_k >= phi_{k+1}

        Where $$lambda_k$$ is the L-moment of order k, order the highest order included and `max_weight` the largest
        weight of a single order. The weights $$phi_k$$ sum to one, are not negative, stay below the largest weight and do
        not rise with the order, and follow from the method: the minimum squared differences method minimizes the squared
        differences between the neighbouring weights of the ordered weighted average, the minimum sum of squares method
        the sum of its squared weights, and the constant relative risk aversion method sets each weight in proportion to a
        product that grows with the risk aversion of the investor, after which the ordered weights are made
        non-decreasing.

        A higher L-moment Convex Risk Measure means more risk, in the units of the returns, and it is read at the same
        order and maximum weight only. The order-2 term is the spread, while a negative skew adds risk through the
        order-3 term, so two assets with the same spread can carry different risk when one has a longer left tail.
        Compare the measure across assets computed with the same settings.

        For more information, see the following sources:

        - Cajas, D. (2023). "Higher Order Moment Portfolio Optimization with L-Moments." SSRN 4393155.
        - Hosking, J.R.M. (1990). "L-moments: Analysis and Estimation of Distributions using Linear
        Combinations of Order Statistics." Journal of the Royal Statistical Society: Series B, 52(1),
        105-124.

        Also known as: L-moment CRM, L-moment based convex risk measure.

        Referenced against:
        - Riskfolio-Lib, L_Moment_CRM (constant relative risk aversion): https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/risk.html#RiskFunctions.L_Moment_CRM

        Shares similar logic:
        - Riskfolio-Lib, owa_l_moment_crm: https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/auxiliary.html#OwaWeights.owa_l_moment_crm

        Args:
            period (str, optional): The data frequency for returns. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "daily".
            order (int, optional): The highest L-moment order, an integer of 2 or higher. Defaults to 4.
            method (str, optional): How the L-moments are weighted. Options are: "msd" (minimum squared
            differences), "mss" (minimum sum of squares), "crra" (constant relative risk aversion).
            Defaults to "msd".
            risk_aversion (float, optional): The risk aversion of the constant relative risk aversion
            method, between 0 and 1. Defaults to 0.5.
            max_weight (float, optional): The largest weight of one L-moment for "msd" and "mss", between
            0 and 1. Defaults to 0.5.
            within_period (bool, optional): Whether to calculate the L-moment Convex Risk Measure within the specified
            period or for the entire period. Thus whether to look at the L-moment Convex Risk Measure within a specific
            year (if period = 'yearly') or look at the entirety of all years. Defaults to False.
            Note that this requires intraday data when period = 'daily', since a
            single day only nests observations when intraday data was fetched.
            rolling (int, optional): The rolling window size to use for the calculation. If set, the
            L-moment Convex Risk Measure is calculated over a rolling window of this many periods across the full return
            history instead of per `period`. At least 2. Defaults to None.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the L-moment Convex Risk Measure values over time.
            Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.Series | pd.DataFrame: L-moment Convex Risk Measure values, per ticker, or per period (or date) and ticker.

        Notes:
        - The result is a positive decimal.
        - Related measures: `get_l_moment`.
        - With constant relative risk aversion the result agrees with Riskfolio-Lib's `L_Moment_CRM`. For the
        minimum squared differences and minimum sum of squares methods the weights
        solve a small convex program over the order - 1 weights with scipy (SLSQP) where Riskfolio-Lib uses
        cvxpy with the Clarabel solver; the Toolkit's weights meet the constraints exactly and match a
        tightly solved cvxpy program, while Clarabel's default tolerances leave Riskfolio-Lib's weights
        slightly off, so the results differ in the fourth significant digit for the minimum squared
        differences and the second for the minimum sum of squares. Riskfolio-Lib's maximum entropy method is
        left out: the entropy it maximizes is
        that of a bound which is the same for every set of weights, so its result depends on the solver.
        - With an order of 3 and a maximum weight of 0.5 no weights meet the constraints, which gives an error.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["V", "MA", "PYPL"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.risk.get_l_moment_risk_measure(period="yearly", within_period=True)
        ```

        Which returns:

        |      |      V |     MA |   PYPL |   Benchmark |
        |:-----|-------:|-------:|-------:|------------:|
        | 2021 | 0.0044 | 0.0052 | 0.0068 |      0.0024 |
        | 2022 | 0.0054 | 0.0058 | 0.0098 |      0.0044 |
        | 2023 | 0.0028 | 0.0031 | 0.0067 |      0.0024 |
        | 2024 | 0.0031 | 0.0029 | 0.0061 |      0.0024 |
        | 2025 | 0.0039 | 0.004  | 0.0069 |      0.0032 |
        """
        period = period if period else "daily"
        returns = self._get_measure_returns(period, within_period, rolling, growth)

        result = dispersion_model.get_l_moment_risk_measure(
            returns,
            order=order,
            method=method,
            risk_aversion=risk_aversion,
            max_weight=max_weight,
            window_size=rolling,
        )

        return self._finalize_measure(
            result,
            bool(rolling or within_period),
            rounding,
            growth,
            lag,
            standardize,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_skewness_kurtosis_ratio(
        self,
        period: str | None = None,
        within_period: bool = False,
        rolling: int | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Skewness-Kurtosis Ratio: how lopsided the returns of an investment portfolio or
        asset are relative to how heavy their tails are, higher being better.

        The Skewness-Kurtosis Ratio (Bacon 2008) divides the skewness by the kurtosis, combining the two shape
        statistics an investor in fat-tailed assets cares about into one number. A positive skew is attractive and fat
        tails are not, so a higher ratio is better. It is meant for funds whose returns are far from normal, where the
        Sharpe Ratio's reliance on the standard deviation misleads, and it answers whether the departure from normality
        works for or against the investor.

        The formula for the Skewness-Kurtosis Ratio is as follows:

        - Skewness-Kurtosis Ratio = Skewness / Kurtosis

        Where the skewness and the kurtosis are the bias-adjusted sample estimates of the returns, with Pearson's
        kurtosis (3 for a normal distribution) rather than the excess kurtosis, so the denominator is always positive
        and the sign of the ratio is that of the skewness. By default both run over all daily returns in the date range;
        they can also be taken within each period or over a rolling window of the chosen period's returns.

        A positive ratio means the returns lean towards large gains, a negative one towards large losses, and the fatter
        the tails, the closer to zero the ratio is pulled for the same skewness. For normal returns the skewness is 0
        and the ratio too. The ratio is scale-free, so it compares assets of very different volatility, but it should be
        read next to the skewness and the kurtosis themselves: a ratio of 0.1 can come from a mild skew with normal
        tails or a strong skew with very fat tails, and those are different risks.

        Both statistics are estimated with large errors, the kurtosis especially, as it rests on the fourth power of the
        deviations and a single extreme day can double it; a year of daily returns gives a noisy ratio, and a handful of
        monthly returns gives one that means little. The skewness of daily returns can have the opposite sign of that of
        monthly returns of the same asset, so compare ratios at the same frequency. Because the kurtosis is in the
        denominator, a crash raises the kurtosis and so shrinks the negative skewness it causes, which can make a crash
        year look less bad on this ratio than on the skewness alone. The Adjusted Sharpe ratio and the Cornish-Fisher
        Value at Risk use the same two statistics to correct a risk measure rather than to rank on their own.

        For more information, see the following sources:

        - Bacon, C.R. (2008). "Practical Portfolio Performance Measurement and Attribution." John Wiley & Sons, chapter
          4.
        - Joanes, D.N. and Gill, C.A. (1998). "Comparing Measures of Sample Skewness and Kurtosis." Journal of the Royal
          Statistical Society: Series D (The Statistician), 47(1), 183-189.
          https://doi.org/10.1111/1467-9884.00122

        Also known as: skewness to kurtosis ratio.

        Shares similar logic:
        - PerformanceAnalytics (R), SkewnessKurtosisRatio: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/SkewnessKurtosisRatio.R#L31

        Args:
            period (str, optional): The data frequency for returns. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "daily".
            within_period (bool, optional): Whether to calculate the Skewness-Kurtosis Ratio within the specified
            period or for the entire period. Thus whether to look at the Skewness-Kurtosis Ratio within a specific
            year (if period = 'yearly') or look at the entirety of all years. Defaults to False.
            Note that this requires intraday data when period = 'daily', since a
            single day only nests observations when intraday data was fetched.
            rolling (int, optional): The rolling window size to use for the calculation. If set, the
            Skewness-Kurtosis Ratio is calculated over a rolling window of this many periods across the full return
            history instead of per `period`. At least 4. Defaults to None.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the Skewness-Kurtosis Ratio values over time.
            Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.Series | pd.DataFrame: Skewness-Kurtosis Ratio values, per ticker, or per period (or date) and ticker.

        Notes:
        - PerformanceAnalytics' SkewnessKurtosisRatio divides the population (moment) skewness by the
        population kurtosis; the Toolkit uses its bias-adjusted sample estimates of both, as in
        `get_skewness` and `get_kurtosis`, which differ by about 0.4% of the ratio for three years of daily
        returns and more for short samples.
        - Related measures: `get_skewness`, `get_kurtosis`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["META", "GOOGL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.risk.get_skewness_kurtosis_ratio(period="yearly", within_period=True)
        ```

        Which returns:

        |      |    META |   GOOGL |    MSFT |   Benchmark |
        |:-----|--------:|--------:|--------:|------------:|
        | 2021 |  0.0058 |  0.0708 | -0.0057 |     -0.0897 |
        | 2022 | -0.0997 |  0.0468 |  0.038  |      0.0132 |
        | 2023 |  0.1119 | -0.0405 |  0.0846 |     -0.007  |
        | 2024 |  0.0804 |  0.0277 | -0.1715 |     -0.1095 |
        | 2025 |  0.0563 |  0.0465 |  0.1    |      0.0567 |
        """
        period = period if period else "daily"
        returns = self._get_measure_returns(period, within_period, rolling, growth, 4)

        result = dispersion_model.get_skewness_kurtosis_ratio(
            returns, window_size=rolling
        )

        return self._finalize_measure(
            result,
            bool(rolling or within_period),
            rounding,
            growth,
            lag,
            standardize,
            transform=transform,
        )
