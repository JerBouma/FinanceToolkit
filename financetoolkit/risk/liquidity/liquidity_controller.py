"""Liquidity Risk Module"""

__docformat__ = "google"

from collections.abc import Callable
from typing import Literal

import numpy as np
import pandas as pd

from financetoolkit.helpers import handle_portfolio
from financetoolkit.performance import factor_data_model, performance_model
from financetoolkit.ratios.helpers import map_period_data_to_daily_data
from financetoolkit.risk.helpers import check_rolling
from financetoolkit.risk.liquidity import execution_model, market_liquidity_model
from financetoolkit.utilities import logger_model
from financetoolkit.utilities.dataframe_model import filter_shown_columns
from financetoolkit.utilities.error_model import (
    InvalidArgumentError,
    check_option,
    check_period,
    handle_errors,
    validate_window,
)
from financetoolkit.utilities.sources_model import track_sources
from financetoolkit.utilities.statistics_model import (
    apply_rounding,
    finalize_dataset,
    whole_range_period,
)
from financetoolkit.utilities.transform_model import transform_result

# ruff: noqa: E501

logger = logger_model.get_logger()


@filter_shown_columns
@track_sources
@whole_range_period
class LiquidityRisk:
    """
    Market liquidity: the Amihud illiquidity measure (also over the up and down days), the
    price impact (Kyle's, Amihud's and Hasbrouck's lambdas, the Roll impact, Pastor and
    Stambaugh's γ, the Amivest, return-to-turnover, invariance, Martin and Hui-Heubel
    measures), the Roll spread, the EDGE, Corwin-Schultz, Abdi-Ranaldo and
    Fong-Holden-Trzcinka bid-ask spreads, the Bekker-Parkinson volatility, the share turnover
    and its variability, the zero-return and zero-volume days, the price delay, the
    idiosyncratic volatility and VPIN. Next to these measures of the past, the cost to expect of
    an order and the schedule to trade it with.
    """

    # The Toolkit sets this to a function returning the Weighted Average Shares of the
    # statements (tickers as index, periods as columns) and the day each period's figures
    # apply from, which the Share Turnover divides the Volume by.
    _shares_outstanding_function: (
        Callable[[], tuple[pd.DataFrame, pd.DataFrame]] | None
    ) = None

    def _daily_shares(self, volume: pd.DataFrame) -> pd.DataFrame:
        """
        The Weighted Average Shares of the statements on every day of `volume`, each period's
        figure from the day it applies (the fiscal period end, or the filing day with a
        point-in-time Toolkit), NaN before the first.
        """
        if self._shares_outstanding_function is None:
            raise InvalidArgumentError(
                "This measure needs the shares outstanding of the financial statements, "
                "which toolkit.risk of a Toolkit provides."
            )
        shares, period_end_dates = self._shares_outstanding_function()
        daily_shares = map_period_data_to_daily_data(
            period_data=shares,
            daily_dates=volume.index,
            quarterly=self._quarterly,
            period_end_dates=period_end_dates,
        )

        return daily_shares.set_axis(volume.index, axis=0).reindex(
            columns=volume.columns
        )

    @handle_portfolio
    @handle_errors
    def get_amihud_illiquidity(
        self,
        period: str | None = None,
        within_period: bool = False,
        rolling: int | None = None,
        method: Literal["all", "up", "down"] = "all",
        scale: float = 1_000_000_000,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Amihud (2002) Illiquidity ratio per asset: how much the price moves per dollar traded,
        high for an illiquid asset.

        The Amihud (2002) Illiquidity ratio measures the average price impact of trading: how much the price moves per
        dollar of trading volume. A high value means that even a small amount of trading moves the price a lot (the
        asset is illiquid), while a low value means the asset can absorb a large amount of trading with little price
        impact (the asset is liquid).

        The formula for the Amihud Illiquidity ratio is as follows:

        - Amihud Illiquidity = mean(abs(Return_t) / (Close_t * Volume_t)) * `scale`

        Where $$Return_t$$, $$Close_t$$ and $$Volume_t$$ are the return, closing price and volume of period t, the mean
        runs over the periods of the chosen frequency and scale is a constant that makes the small ratios readable.

        Brennan, Huh and Subrahmanyam (2013) split the ratio into the days the price rose and those it fell, and find
        that only the illiquidity of the down days is priced: investors pay for the ability to sell without moving the
        price. The up and down ratios take the mean over the returns above and below zero only.

        The Amihud ratio is mainly a cross-sectional measure: it ranks stocks by how much a given dollar volume moves
        the price and is used as a liquidity factor in asset pricing. Its level depends on the scale, the frequency and
        the price level of the market, so compare stocks within the same market and period.

        For more information about the method, see the following papers:

        - Amihud, Y. (2002). "Illiquidity and Stock Returns: Cross-Section and
        Time-Series Effects." Journal of Financial Markets, 5(1), 31-56.
        - Brennan, M. J., Huh, S.-W. and Subrahmanyam, A. (2013). "An Analysis of the Amihud Illiquidity
        Premium." The Review of Asset Pricing Studies, 3(1), 133-176.

        Also known as: Amihud illiquidity ratio, ILLIQ, price impact ratio.

        Args:
            period (str, optional): The data frequency for returns. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "daily".
            within_period (bool, optional): Whether to calculate the ratio within the specified period or
            for the entire period. Defaults to False. Note that this requires intraday data when period = 'daily', since a
            single day only nests observations when intraday data was fetched.
            rolling (int | None, optional): The rolling window size to use for the calculation. If set, the
                Amihud Illiquidity is calculated over a rolling window of this many periods across the full
                return history instead of per `period`. At least 2. Defaults to None.
            method (str, optional): The returns the mean runs over. Options are: "all" (every return), "up"
                (the returns above zero), "down" (the returns below zero). With `rolling`, the window counts
                the returns of that direction. Defaults to "all".
            scale (float, optional): A multiplier applied to the resulting ratio purely for readability: the
            price move per `scale` dollars of volume. Defaults to 1,000,000,000 (per billion dollars).
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the Amihud Illiquidity values over
            time. Defaults to False.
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
            pd.Series: Amihud Illiquidity values with time as the index.

        Notes:
        - With `within_period`, the mean runs over the days within each period, and periods without dollar volume are
        skipped. The formula shows the default scale of 1,000,000,000.
        - With rolling, period sets the frequency of the returns themselves and the ratio is computed over a rolling
        window of that many such returns: the average over the window of each return's size per dollar traded.

        - The scale sets the dollar volume the price move is measured per. Amihud (2002) uses 1,000,000, the move
        per million dollars of volume; the default of 1,000,000,000 gives the move per billion dollars, so that large
        caps, which trade so much dollar volume relative to their typical daily price move, do not round to 0.0 at the
        default precision. It is the same scale as `get_price_impact` with the Amihud method.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["SNAP", "ETSY", "LYFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.risk.get_amihud_illiquidity()
        ```

        Which returns:

        |           |   Value |
        |:----------|--------:|
        | SNAP      |  0.0634 |
        | ETSY      |  0.0768 |
        | LYFT      |  0.1277 |
        | Benchmark |  0.0002 |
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
        check_rolling(rolling, self._historical_data, period)

        if growth and not within_period and not rolling:
            raise InvalidArgumentError(
                "Growth calculations need one value per period, while "
                "within_period=False produces a single value for the entire period. "
                "Set within_period=True to calculate growth."
            )

        source_data = (
            self._within_historical_data[period]
            if within_period and not rolling
            else self._historical_data[period]
        )

        check_option("method", method, ("all", "up", "down"))

        # Missing returns are skipped per ticker, so a ticker with a shorter history does not cut the others.
        returns = source_data["Return"].dropna(how="all")
        if method != "all":
            returns = returns.where(returns > 0 if method == "up" else returns < 0)
        dollar_volume = source_data["Close"] * source_data["Volume"]

        illiquidity = market_liquidity_model.get_amihud_illiquidity(
            returns, dollar_volume, scale, window_size=rolling
        )

        if within_period or rolling:
            illiquidity = illiquidity.loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=illiquidity,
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
    def get_price_impact(
        self,
        period: str | None = None,
        rolling: int | None = None,
        method: Literal[
            "kyle",
            "amihud",
            "hasbrouck",
            "roll",
            "pastor_stambaugh",
            "amivest",
            "return_to_turnover",
            "invariance",
            "martin",
            "hui_heubel",
        ] = "kyle",
        scale: float | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the price impact of trading per asset and period: how much the price moves per unit traded,
        with Kyle's, Amihud's or Hasbrouck's lambda as the regression slopes of López de Prado (2018, chapter
        19.4) or with the Roll Impact (section 19.3.2).

        Price impact is the move of the price that trading itself causes: buying pushes the price up and selling
        pushes it down, and the less liquid the market, the larger the move per unit traded. It is the side of
        liquidity that matters for larger orders, beyond the bid-ask spread a small order pays, and market
        microstructure theory explains it, from the model of Kyle (1985) onwards, as the protection of market makers
        against better-informed traders. Without trade and quote data the impact is estimated from daily prices and
        volume: most measures relate the size of the daily price moves to the amount traded on those days, over the
        days within a period.

        The measures are mostly used to compare assets and periods: a rising price impact is a market that has become
        thinner. Their level depends on the size of the asset and the amount it trades, so compare assets of a similar
        size or look at the changes over time.

        The Kyle Lambda is the price impact of the model of Kyle (1985), in which market makers cannot tell informed from
        uninformed orders and move the price by $$lambda$$ per share of net order flow, so $$lambda$$ measures the depth
        of the market. López de Prado (2018, section 19.4.1) estimates it from bars, signing the volume with the tick
        rule.

        The formula for the Kyle Lambda starts from the sign $$b_t$$ of each day t, which the tick rule takes from the
        change of the close $$Delta P_t$$: a rise is buying and a fall selling, and a day without a change keeps the sign
        of the day before:

        - b_t = sign(Delta P_t) if Delta P_t != 0
        - b_t = b(t-1) if Delta P_t = 0

        The price change of a day is regressed without an intercept on its volume $$V_t$$ signed with $$b_t$$, with
        $$epsilon_t$$ the error of the day:

        - Delta P_t = lambda * b_t * V_t + epsilon_t

        The Kyle Lambda is the least squares slope of that regression over the n days within the period:

        - Kyle Lambda = sum(t=1..n, Delta P_t * b_t * V_t) / sum(t=1..n, (b_t * V_t)^2)

        A high Kyle Lambda is an illiquid asset, in which net buying moves the price a lot. It is in price units per
        share, so it is larger for a stock with a high price and few shares and compares assets best through its
        changes over time.

        The Amihud Lambda is the regression form of the illiquidity ratio of Amihud (2002), the absolute return per
        dollar traded, as López de Prado (2018, section 19.4.2) estimates it. Where the ratio averages the daily
        ratios, the regression weighs the days by their dollar volume, so a quiet day with a large move does not
        dominate it.

        The formula for the Amihud Lambda regresses, without an intercept, the absolute log return $$abs(r_t)$$ of each
        day t on its dollar volume $$DV_t$$, the close times the volume, with $$epsilon_t$$ the error of the day:

        - abs(r_t) = lambda * DV_t + epsilon_t

        The Amihud Lambda is the least squares slope of that regression over the n days within the period:

        - Amihud Lambda = sum(t=1..n, abs(r_t) * DV_t) / sum(t=1..n, DV_t^2)

        A high Amihud Lambda is an illiquid asset, whose price moves a lot per dollar traded. Unlike the Kyle Lambda
        it ignores the direction of the trading and is a return per dollar, so it compares assets with different
        prices.

        The Hasbrouck Lambda is the price impact that Hasbrouck (2009) estimates from daily data, with the impact
        growing with the square root of the dollar volume, as the impact of an order grows less than proportionally
        with its size. López de Prado (2018, section 19.4.3) estimates it from bars with the tick rule.

        The formula for the Hasbrouck Lambda starts from the sign $$b_t$$ of each day t, which the tick rule takes from
        its log return $$r_t$$: a rise is buying and a fall selling, and a day without a change keeps the sign of the day
        before:

        - b_t = sign(r_t) if r_t != 0
        - b_t = b(t-1) if r_t = 0

        The log return of a day is regressed without an intercept on the square root of its dollar volume $$DV_t$$ (the
        close times the volume), signed with $$b_t$$, with $$epsilon_t$$ the error of the day:

        - r_t = lambda * b_t * sqrt(DV_t) + epsilon_t

        The Hasbrouck Lambda is the least squares slope of that regression over the n days within the period:

        - Hasbrouck Lambda = sum(t=1..n, r_t * b_t * sqrt(DV_t)) / sum(t=1..n, DV_t)

        A high Hasbrouck Lambda is an illiquid asset. The square root makes it less sensitive than the Amihud Lambda
        to the days with the largest volume.

        The Roll Impact divides the bid-ask spread of Roll (1984) by the dollar volume, as López de Prado (2018,
        section 19.3.2) proposes: the spread paid per dollar traded, which relates the cost of trading an asset to how
        much of it trades.

        The formula for the Roll Impact starts from the Roll spread, which backs out the spread from the negative
        autocovariance that the bounce between the bid and the ask causes in the changes of the close $$Delta P_t$$, with
        cov the sample autocovariance (with $$n - 1$$ in the denominator) of consecutive changes within the period:

        - Roll Spread = 2 * sqrt(-cov(Delta P_t, Delta P(t-1)))

        It is then divided by the mean dollar volume $$DV_t$$, the close times the volume, of the days within the period:

        - Roll Impact = Roll Spread / mean(DV_t)

        A high Roll Impact is an asset that is expensive to trade for the amount that trades in it. A period with an
        autocovariance of zero or above has no Roll spread, so the Roll Impact has gaps.

        The Pastor-Stambaugh Liquidity of Pastor and Stambaugh (2003) measures how much of the order flow of a day
        reverses the next day. In an illiquid asset a day of heavy buying pushes the price above its value and it
        falls back, so the next day's return moves against the order flow of the day before. Their market-wide average
        is the liquidity factor of asset pricing.

        The formula for the Pastor-Stambaugh Liquidity starts from the excess return of each day t, the return $$R_t$$ of
        the asset over the return $$R_{m,t}$$ of the market:

        - Excess R_t = R_t - R_{m,t}

        The next day's excess return is regressed on the return of the day and on its dollar volume $$DV_t$$ (the close
        times the volume), signed with the sign of the excess return, over the pairs of consecutive trading days within
        the period, with $$theta$$ the intercept, $$phi$$ the coefficient of the return and $$epsilon(t+1)$$ the error:

        - Excess R(t+1) = theta + phi * R_t + gamma * sign(Excess R_t) * DV_t + epsilon(t+1)

        The liquidity is the coefficient of the signed dollar volume:

        - Pastor Stambaugh Liquidity = gamma

        Gamma is negative for an asset whose order flow reverses, and more so the less liquid the asset; a value close
        to 0 is a liquid asset. For a single asset over a month the estimate is noisy; Pastor and Stambaugh use the
        average over many stocks.

        The Amivest Liquidity Ratio of Cooper, Groth and Avera (1985) is the dollar volume traded per unit of absolute
        return, the older relative of the Amihud illiquidity ratio. It measures how much trading an asset absorbs for
        a given price move.

        The formula for the Amivest Liquidity Ratio divides the total dollar volume $$DV_t$$ (the close times the volume)
        by the total absolute return $$abs(R_t)$$ over the n days within the period:

        - Amivest Liquidity = sum(t=1..n, DV_t) / sum(t=1..n, abs(R_t))

        A high Amivest Liquidity Ratio marks a liquid asset, unlike an illiquidity measure such as the Amihud ratio, where
        a high value marks an illiquid one. It is undefined for a period without a price move.

        The Return-to-Turnover Ratio of Florackis, Gregoriou and Kostakis (2011) is the Amihud illiquidity ratio with
        the turnover of the day in place of its dollar volume. The dollar volume is larger for a larger company by
        construction, so the Amihud ratio partly measures size; the turnover, the share of the company that trades,
        does not.

        The formula for the Return-to-Turnover Ratio starts from the turnover $$TO_t$$ of each day t, its volume $$V_t$$
        over the weighted average shares outstanding $$S_t$$:

        - TO_t = V_t / S_t

        The ratio is the mean over the days within the period of the absolute return per unit of turnover:

        - Return to Turnover = mean(abs(R_t) / TO_t)

        A high Return-to-Turnover Ratio is an illiquid asset, whose price moves a lot for the share of the company
        that trades.

        The Invariance Illiquidity is the illiquidity that market microstructure invariance implies (Kyle and
        Obizhaeva, 2016): the cost of trading grows with the volatility and falls with the dollar volume, in the
        proportion that makes the risk transferred per bet the same in every asset.

        The formula for the Invariance Illiquidity takes the standard deviation $$sigma$$ of the daily returns of the
        period (with $$n - 1$$ in the denominator) and the mean dollar volume $$DV_t$$ (the close times the volume) of its
        days:

        - Invariance Illiquidity = (sigma^2 / mean(DV_t) * 40000000 / 0.02^2)^(1 / 3)

        A high Invariance Illiquidity is an asset that is expensive to trade: volatile for the amount that trades in
        it. The factor $$40000000 / 0.02^2$$ makes it 1 for the benchmark stock of Kyle and Obizhaeva, with a daily
        volatility of 2% and 40 million dollars of volume a day, so it reads as a multiple of that stock's illiquidity
        (Apple is about 0.14); the formula shows the default scale of about 4,641.6.

        The Martin Liquidity Index of Martin (1975) sums the squared daily price changes per share traded: the larger
        the moves for the volume, the less liquid the asset.

        The formula for the Martin Liquidity Index sums, over the n days within the period, the squared change of the
        close $$Delta P_t$$ divided by the volume $$V_t$$ of the day:

        - Martin Index = sum(t=1..n, Delta P_t^2 / V_t)

        A high Martin Liquidity Index is an illiquid asset. As it is in squared price units per share, it compares
        best between assets of a similar price.

        The Hui-Heubel Liquidity Ratio of Hui and Heubel (1984) relates the price range of a period to its turnover:
        an illiquid asset swings widely for the shares that change hands. Hui and Heubel measure it over five trading
        days.

        The formula for the Hui-Heubel Liquidity Ratio divides the range of the period, its highest High over its lowest
        Low, by its turnover: the dollar volume $$P_t * V_t$$ of the n days, with $$P_t$$ the close and $$V_t$$ the
        volume, relative to the market value from the mean shares outstanding $$S_t$$ and the mean close:

        - Hui Heubel Ratio = (max(High_t) / min(Low_t) - 1) / (sum(t=1..n, P_t * V_t) / (mean(S_t) * mean(P_t)))

        A high Hui-Heubel Liquidity Ratio is an illiquid asset. A volatile period raises it even without any change in
        liquidity, as the range holds the volatility as well.

        For more information, see the following sources:

        - Kyle Lambda: Kyle, A. S. (1985). "Continuous Auctions and Insider Trading." Econometrica, 53(6), 1315-1335.
        - Amihud Lambda: Amihud, Y. (2002). "Illiquidity and Stock Returns: Cross-Section and Time-Series Effects."
        Journal of Financial Markets, 5(1), 31-56.
        - Hasbrouck Lambda: Hasbrouck, J. (2009). "Trading Costs and Returns for U.S. Equities: Estimating Effective
        Costs from Daily Data." The Journal of Finance, 64(3), 1445-1477.
        - Roll Impact: Roll, R. (1984). "A Simple Implicit Measure of the Effective Bid-Ask Spread in an Efficient
        Market." The Journal of Finance, 39(4), 1127-1139.
        - Kyle Lambda, Amihud Lambda, Hasbrouck Lambda, Roll Impact: López de Prado, M. (2018). "Advances in Financial
        Machine Learning." Wiley, sections 19.3.2 and 19.4.
        - Pastor-Stambaugh Liquidity: Pastor, L. and Stambaugh, R. F. (2003). "Liquidity Risk and Expected Stock
        Returns." Journal of Political Economy, 111(3), 642-685.
        - Amivest Liquidity Ratio: Cooper, S. K., Groth, J. C. and Avera, W. E. (1985). "Liquidity, Exchange Listing,
        and Common Stock Performance." Journal of Economics and Business, 37(1), 19-33.
        - Return-to-Turnover Ratio: Florackis, C., Gregoriou, A. and Kostakis, A. (2011). "Trading Frequency and Asset
        Pricing on the London Stock Exchange: Evidence from a New Price Impact Ratio." Journal of Banking & Finance,
        35(12), 3335-3350.
        - Invariance Illiquidity: Kyle, A. S. and Obizhaeva, A. A. (2016). "Market Microstructure Invariance:
        Empirical Hypotheses." Econometrica, 84(4), 1345-1404.
        - Martin Liquidity Index: Martin, P. (1975). "Analysis of the Impact of Competitive Rates on the Liquidity of
        NYSE Stocks." Economic Staff Paper 75-3, Securities and Exchange Commission.
        - Hui-Heubel Liquidity Ratio: Hui, B. and Heubel, B. (1984). "Comparative Liquidity Advantages Among Major
        U.S. Stock Markets." DRI Financial Information Group Study Series 84081.

        Also known as:
        - Kyle Lambda: Kyle's lambda, price impact coefficient, market depth
        - Amihud Lambda: Amihud's lambda, Amihud price impact
        - Hasbrouck Lambda: Hasbrouck's lambda, square-root price impact
        - Roll Impact: Roll price impact
        - Pastor-Stambaugh Liquidity: Pastor-Stambaugh gamma, return reversal, liquidity factor
        - Amivest Liquidity Ratio: Amivest ratio
        - Return-to-Turnover Ratio: return-to-turnover, Florackis price impact ratio
        - Invariance Illiquidity: market microstructure invariance, invariance illiquidity measure
        - Martin Liquidity Index: Martin index
        - Hui-Heubel Liquidity Ratio: Hui-Heubel ratio, Hui-Heubel liquidity measure

        Args:
            period (str, optional): The period each regression runs within. Options are: "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "monthly".
            rolling (int, optional): Regress on the days of the last `rolling` periods together instead of one
                period (e.g. period='monthly' and rolling=3 for a three-month lambda at every month end).
                At least 2. Defaults to None.
            method (str, optional): The measure. Options are: "kyle" (Kyle Lambda), "amihud" (Amihud Lambda),
                "hasbrouck" (Hasbrouck Lambda), "roll" (Roll Impact), "pastor_stambaugh" (Pastor-Stambaugh
                Liquidity, γ), "amivest" (Amivest Liquidity Ratio, high for a liquid asset), "return_to_turnover"
                (Return-to-Turnover Ratio), "invariance" (Invariance Illiquidity), "martin" (Martin Liquidity
                Index), "hui_heubel" (Hui-Heubel Liquidity Ratio, without `rolling`). Defaults to "kyle".
            scale (float | None, optional): A multiplier applied to the measure for readability, and for
                "pastor_stambaugh" the dollar volume unit. Defaults to None, which uses 1,000,000 for
                "kyle", "hasbrouck" and "martin", 1,000,000,000 for "amihud", "roll" and "pastor_stambaugh" (γ
                per billion dollars; the paper measures the dollar volume in millions, scale=1,000,000), 0.000001
                for "amivest" (millions of dollars), (40,000,000 / 0.02^2)^(1 / 3), about 4,641.6, for "invariance"
                (1 for the benchmark stock of Kyle and Obizhaeva, 2016) and 1 otherwise.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the measure over time. Defaults to False.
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
            pd.DataFrame: The price impact with the periods as the index and the assets as columns.

        Notes:
        - The method uses the daily prices of each asset on its own trading days; the price change and log
        return of a day are those since the asset's previous trading day.
        - $$Delta P_t$$ is the change of the Close, $$V_t$$ the Volume, $$DV_t = Close_t * V_t$$ the dollar volume,
        $$r_t$$ the log return of the Adjusted Close (continuously compounded), $$R_t$$ its simple return, $$R_{m,t}$$
        that of the benchmark and $$S_t$$ the Weighted Average Shares; the sums, the covariance and the mean run over the
        days within the period (or the last `rolling` periods).
        - Every measure is multiplied by `scale` for readability, and for `"pastor_stambaugh"` the dollar volume
        is measured in units of `scale` dollars. The defaults make the measures of stocks readable: the Kyle
        $$Lambda$$ is the change of the price per million shares of net buying, the Amihud Lambda the absolute log
        return per billion dollars traded (as `get_amihud_illiquidity` is shown), the Hasbrouck Lambda the log
        return per square root of a dollar times 1,000,000, the Roll Impact the spread in price units per
        billion dollars traded a day, the Pastor-Stambaugh γ per billion dollars, the Amivest Liquidity Ratio in
        millions of dollars, the Invariance Illiquidity relative to the benchmark stock of Kyle and Obizhaeva and the
        Martin Liquidity Index per million shares.
        - The Pastor-Stambaugh Liquidity needs at least 15 pairs of consecutive trading days within the period.
        - A day without a price change keeps the sign of the last change (the tick rule), as in the book.
        - A period with fewer than two days, or for the Roll Impact with fewer than three pairs of consecutive
        price changes within the period or an autocovariance of zero or above (no Roll spread), is NaN.
        - Pastor and Stambaugh take the excess return over the value-weighted market; here it is the return
        over the benchmark, and the benchmark itself has no γ. The return-to-turnover and Hui-Heubel ratios
        need the shares outstanding, so assets without statements (the benchmark) are NaN.
        - Kyle and Obizhaeva's 1/L multiplies the invariance illiquidity by calibration constants that are the
        same for every asset, so the ranking of assets and periods is theirs.
        - The lambdas are the regression slopes of the book, not the means of the ratios ($$Delta P_t / (b_t * V_t)$$
        and the like), which would weigh every day equally however little traded on it. For the Roll impact a
        positive autocovariance is NaN, as in `get_roll_spread`, and the spread is divided by the mean dollar
        volume of the period.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["SNAP", "ETSY", "LYFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-01-01",
            end_date="2025-06-30",
        )

        toolkit.risk.get_price_impact()
        ```

        Which returns:

        | Date    |   SNAP |   ETSY |   LYFT |   Benchmark |
        |:--------|-------:|-------:|-------:|------------:|
        | 2025-01 | 0.0121 | 0.3753 | 0.018  |      0.091  |
        | 2025-02 | 0.008  | 0.2696 | 0.0139 |      0.089  |
        | 2025-03 | 0.008  | 0.2065 | 0.0151 |      0.0879 |
        | 2025-04 | 0.0079 | 0.2512 | 0.0307 |      0.1089 |
        | 2025-05 | 0.006  | 0.2008 | 0.0263 |      0.0672 |
        | 2025-06 | 0.0061 | 0.1986 | 0.0166 |      0.0462 |
        """
        check_option(
            "method",
            method,
            (
                "kyle",
                "amihud",
                "hasbrouck",
                "roll",
                "pastor_stambaugh",
                "amivest",
                "return_to_turnover",
                "invariance",
                "martin",
                "hui_heubel",
            ),
        )
        if method == "hui_heubel" and rolling:
            raise InvalidArgumentError(
                "The Hui-Heubel ratio is measured over one period (its price range), so it "
                "takes no rolling window. Pass a longer period instead."
            )

        period = period if period else "monthly"

        check_period(period, ["weekly", "monthly", "quarterly", "yearly", "all"])
        check_rolling(rolling, self._historical_data, period)

        scale = (
            scale
            if scale is not None
            else {
                "kyle": 1_000_000,
                "amihud": 1_000_000_000,
                "hasbrouck": 1_000_000,
                "roll": 1_000_000_000,
                "pastor_stambaugh": 1_000_000_000,
                "amivest": 1e-6,
                "return_to_turnover": 1,
                "invariance": market_liquidity_model.INVARIANCE_BENCHMARK_SCALE,
                "martin": 1_000_000,
                "hui_heubel": 1,
            }[method]
        )
        close, volume = self._get_prices("Close"), self._get_prices("Volume")
        dollar_volume = close * volume

        if method == "kyle":
            impact = market_liquidity_model.get_kyle_lambda(
                close, volume, period, rolling, scale
            )
        elif method == "roll":
            impact = market_liquidity_model.get_roll_impact(
                close, dollar_volume, period, rolling, scale
            )
        elif method in ("pastor_stambaugh", "amivest", "invariance"):
            returns = self._get_prices("Return")
            if method == "pastor_stambaugh":
                impact = market_liquidity_model.get_pastor_stambaugh_liquidity(
                    returns.drop(columns="Benchmark", errors="ignore"),
                    self._historical_data["daily"]["Return"]["Benchmark"],
                    dollar_volume.drop(columns="Benchmark", errors="ignore"),
                    period,
                    rolling,
                    scale,
                )
            else:
                estimator = (
                    market_liquidity_model.get_amivest_liquidity
                    if method == "amivest"
                    else market_liquidity_model.get_invariance_illiquidity
                )
                impact = estimator(returns, dollar_volume, period, rolling, scale)
        elif method == "return_to_turnover":
            impact = (
                market_liquidity_model.get_return_to_turnover(
                    self._get_prices("Return"),
                    volume
                    / self._daily_shares(volume).where(lambda shares: shares > 0),
                    period,
                    rolling,
                )
                * scale
            )
        elif method == "martin":
            impact = market_liquidity_model.get_martin_liquidity(
                close, volume, period, rolling, scale
            )
        elif method == "hui_heubel":
            impact = (
                market_liquidity_model.get_hui_heubel_liquidity(
                    self._get_prices("High"),
                    self._get_prices("Low"),
                    close,
                    volume,
                    self._daily_shares(volume),
                    period,
                )
                * scale
            )
        else:
            estimator = (
                market_liquidity_model.get_amihud_lambda
                if method == "amihud"
                else market_liquidity_model.get_hasbrouck_lambda
            )
            impact = estimator(
                self._get_prices("Adj Close"), dollar_volume, period, rolling, scale
            )

        impact = impact.loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=impact,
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
    def get_roll_spread(
        self,
        period: str | None = None,
        within_period: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the Roll (1984) implied bid-ask spread per asset: the cost of a round trip implied by the
        bounce of the price between the bid and the ask.

        The Roll (1984) implied bid-ask spread is the cost of a round trip implied by the bounce of the price between
        the bid and the ask. Roll's model shows that, under a stylized microstructure in which the true (efficient)
        price follows a random walk and observed trade prices randomly bounce between the bid and the ask, the
        effective spread can be backed out purely from the serial covariance of consecutive price changes, without
        needing any quote data.

        The formula for the Roll Spread is as follows:

        - Roll Spread = 2 * sqrt(-cov(Delta P_t, Delta P(t-1)))
        - Relative Roll Spread = Roll Spread / mean(P)
        - Delta P_t = P_t - P(t-1)

        Where P is the Close price and cov the sample autocovariance (with $$n - 1$$ in the denominator) of consecutive
        price changes. The Relative Roll Spread expresses the spread as a share of the mean price.

        The Roll measure needs no quote data, so it suits markets and periods without quotes. Where the spread is
        small relative to the daily price changes, it picks up price noise more than the bid-ask bounce, and in
        trending periods the autocovariance is positive and no estimate exists, so treat it as a rough,
        relative measure.

        For more information about the method, see the following paper:

        - Roll, R. (1984). "A Simple Implicit Measure of the Effective Bid-Ask Spread
        in an Efficient Market." The Journal of Finance, 39(4), 1127-1139.

        Also known as: Roll's implied spread, Roll measure.

        Args:
            period (str, optional): The data frequency. Options are: "daily", "weekly", "monthly", "quarterly",
                "yearly", "all" (one value over the whole date range). Defaults to "daily".
            within_period (bool, optional): Whether to calculate the spread within the specified period or
            for the entire period. Defaults to False. Note that this requires intraday data when period = 'daily', since a
            single day only nests observations when intraday data was fetched.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to
            None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The Roll Spread (in price units), the Relative Roll Spread (the Roll Spread divided
            by the mean price, as a decimal), the underlying lag-1 autocovariance, and whether that
            autocovariance was negative (i.e. whether a valid estimate could be backed out), per asset.

        Notes:
        - If the estimated covariance is zero or positive, no valid estimate can be backed out and the result is NaN.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["KO", "PEP", "PG"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.risk.get_roll_spread()
        ```

        Which returns:

        |                      |          KO |         PEP |         PG |   Benchmark |
        |:---------------------|------------:|------------:|-----------:|------------:|
        | Roll Spread          |  0.173128   |  0.72957    |  0.751753  |  1.97906    |
        | Relative Roll Spread |  0.0028038  |  0.00449337 |  0.0049553 |  0.00408282 |
        | Autocovariance       | -0.00749332 | -0.133068   | -0.141283  | -0.979167   |
        | Valid Estimate       |  1          |  1          |  1         |  1          |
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

        close_prices = self._get_prices("Close", period, within_period)

        result = market_liquidity_model.get_roll_spread(close_prices)

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    @handle_portfolio
    @handle_errors
    def get_bid_ask_spread(
        self,
        period: str | None = None,
        rolling: int | None = None,
        method: Literal[
            "edge", "corwin_schultz", "abdi_ranaldo", "fong_holden_trzcinka"
        ] = "edge",
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the bid-ask spread per asset and period: the cost of a round trip, estimated from daily
        prices alone, without quote data.

        The bid-ask spread is the gap between the price at which a market maker sells (the ask) and the price at which
        it buys (the bid): the cost of a round trip that every trader pays, and the most direct measure of the
        liquidity of an asset. Quote data to measure it is expensive and often unavailable, for older periods and
        smaller markets in particular, so a line of research estimates the spread from daily prices alone. The daily
        High is almost always a trade at the ask and the daily Low a trade at the bid, while the Open and the Close
        are trades at either. The range of a day and the distance of the Open and Close to it therefore hold both the
        volatility and the spread, and each estimator separates the two in its own way.

        The estimators are meant for where no quotes are available (historical studies, smaller markets). Where the
        spread is only a few basis points, it is close to the estimation error and dominated by the volatility within
        the day, so read it as a relative measure there.

        The Efficient Discrete Generalized Estimator (EDGE) of Ardia, Guidotti and Kroencke (2024) uses all four
        prices of the day. It takes the mid-range, the average of the High and the Low, as a proxy for the efficient
        price; the returns between it and the Open and the Close bounce with the spread. Four such estimators, two at
        the open and two at the close (one of them a generalization of the Abdi-Ranaldo Spread), are combined with the
        weights that minimize the variance of the estimate, and two probabilities correct for days without trades,
        which repeat the previous Close. It is estimated from all pairs of consecutive trading days of the period at
        once.

        The formula for the Efficient Discrete Generalized Estimator starts from the mid-range $$eta_t$$ of day t, the
        average of its log High $$h_t$$ and log Low $$l_t$$:

        - eta_t = (h_t + l_t) / 2

        Days without trades carry no information about the spread, so two probabilities correct for them. With $$tau_t$$
        equal to 1 when $$h_t$$ differs from $$l_t$$ or $$l_t$$ from the previous log Close $$c(t-1)$$, and 0 otherwise,
        $$P_{oh}$$, $$P_{ol}$$, $$P_{ch}$$ and $$P_{cl}$$ are the shares of the pairs with $$tau_t = 1$$ in which the log
        Open $$o_t$$ differs from $$h_t$$, $$o_t$$ from $$l_t$$, $$c(t-1)$$ from $$h(t-1)$$ and $$c(t-1)$$ from
        $$l(t-1)$$:

        - pi_o = -8 / (P_{oh} + P_{ol})
        - pi_c = -8 / (P_{ch} + P_{cl})

        Every pair of consecutive trading days t-1 and t gives two estimates of the squared spread, products of the
        bounces between the mid-ranges, the Open $$o_t$$ and the previous Close $$c(t-1)$$:

        - x_1 = pi_o / 2 * (eta_t - o_t) * (o_t - eta(t-1)) + pi_c / 2 * (eta_t - c(t-1)) * (c(t-1) - eta(t-1))
        - x_2 = pi_o / 2 * (eta_t - o_t) * (o_t - c(t-1)) + pi_c / 2 * (o_t - c(t-1)) * (c(t-1) - eta(t-1))

        They are combined with the weights that minimize the variance of the squared spread $$S^2$$, with E the mean and
        var the variance over the pairs within the period, and a negative squared spread is set to 0 (equation 26 of
        the paper):

        - S^2 = (var(x_2) * E(x_1) + var(x_1) * E(x_2)) / (var(x_1) + var(x_2))
        - EDGE Spread = sqrt(max(S^2, 0))

        The estimate is asymptotically unbiased and, in the simulations and empirical tests of the paper, more precise
        than the Roll, Corwin-Schultz and Abdi-Ranaldo estimators. A spread of 0.005 is a round-trip cost of 0.5% of
        the price.

        The Corwin-Schultz Spread of Corwin and Schultz (2012) backs out the spread from the daily High and Low only.
        The volatility part of the range grows with the length of the window while the spread part does not, so
        comparing the ranges of two single days with the range over both days together separates the two.

        The formula for the Corwin-Schultz Spread starts from beta, the sum of the squared log ranges of two
        consecutive trading days t and t+1, with H and L the daily High and Low:

        - beta = ln(H_t / L_t)^2 + ln(H(t+1) / L(t+1))^2

        The squared log range of the two days together, $$gamma$$, holds twice the volatility of a day but the same
        spread:

        - gamma = ln(max(H_t, H(t+1)) / min(L_t, L(t+1)))^2

        Comparing the two removes the volatility and leaves alpha, the part of the log range due to the spread:

        - alpha = (sqrt(2 * beta) - sqrt(beta)) / (3 - 2 * sqrt(2)) - sqrt(gamma / (3 - 2 * sqrt(2)))

        That converts into the spread of the two days, with a negative estimate set to 0 (the main convention of the
        paper), and the spread of the period is the mean of the two-day spreads within it:

        - Two Day Spread = max(2 * (exp(alpha) - 1) / (1 + exp(alpha)), 0)
        - Corwin Schultz Spread = mean(Two Day Spread)

        Before beta and gamma are calculated, day t+1 is adjusted for the overnight return as in the paper: when its
        Low is above the Close of day t, its High and Low are lowered by the difference, and when its High is below
        that Close, they are raised by it. A spread of 0.005 is a round-trip cost of 0.5% of the price; many two-day
        estimates of 0 in a period point to a volatility within the day that is large relative to the spread.

        The Abdi-Ranaldo Spread of Abdi and Ranaldo (2017) adds the Close to the High and the Low. The distance of the
        Close to the mid-range of its own day and to that of the next day both hold half the spread, and their product
        removes the volatility of the efficient price. Unlike the Corwin-Schultz Spread it needs no adjustment for the
        overnight return (a weekend or a gap at the open).

        The formula for the Abdi-Ranaldo Spread starts from the mid-range $$eta_t$$ of day t, the average of the logs of
        its High $$H_t$$ and its Low $$L_t$$:

        - eta_t = (ln(H_t) + ln(L_t)) / 2

        The product of the distances of the log of the Close $$C_t$$ to the mid-range of its own day and of the next day
        gives the squared spread of each pair of consecutive trading days t and t+1, with a negative estimate set to 0
        before the square root, and the spread of the period is the mean of the two-day spreads within it:

        - Two Day Spread = sqrt(max(4 * (ln(C_t) - eta_t) * (ln(C_t) - eta(t+1)), 0))
        - Abdi Ranaldo Spread = mean(Two Day Spread)

        This is the "two-day corrected" version the paper uses in its empirical analysis (equation 11). A spread of
        0.005 is a round-trip cost of 0.5% of the price.

        The Fong-Holden-Trzcinka Spread of Fong, Holden and Trzcinka (2017) needs only the daily Close. A price only
        moves once the change of the value crosses the spread, so the wider the spread for a given volatility, the
        more days without a price change. Fong, Holden and Trzcinka find it among the best daily proxies of the
        effective spread across 43 exchanges.

        The formula for the Fong-Holden-Trzcinka Spread takes z, the share of the trading days of the period with a
        return of zero, $$sigma$$, the standard deviation of the daily returns of the period (with $$n - 1$$ in the
        denominator), and $$Phi_inv$$, the inverse of the standard normal distribution function:

        - FHT Spread = 2 * sigma * Phi_inv((1 + z) / 2)

        A period without a day unchanged has a spread of 0, so the estimator separates only the assets with unchanged
        days. A spread of 0.005 is a round-trip cost of 0.5% of the price.

        For more information, see the following sources:

        - Efficient Discrete Generalized Estimator: Ardia, D., Guidotti, E., & Kroencke, T. A. (2024). "Efficient
        Estimation of Bid-Ask Spreads from Open, High, Low, and Close Prices." Journal of Financial Economics, 161,
        103916.
        - Corwin-Schultz Spread: Corwin, S. A., & Schultz, P. (2012). "A Simple Way to Estimate Bid-Ask Spreads from
        Daily High and Low Prices." The Journal of Finance, 67(2), 719-760.
        - Abdi-Ranaldo Spread: Abdi, F., & Ranaldo, A. (2017). "A Simple Estimation of Bid-Ask Spreads from Daily
        Close, High, and Low Prices." The Review of Financial Studies, 30(12), 4437-4480.
        - Fong-Holden-Trzcinka Spread: Fong, K. Y. L., Holden, C. W., & Trzcinka, C. A. (2017). "What Are the Best
        Liquidity Proxies for Global Research?" Review of Finance, 21(4), 1355-1401.

        Also known as:
        - Efficient Discrete Generalized Estimator: EDGE, EDGE spread, EDGE estimator
        - Corwin-Schultz Spread: CS spread, high-low spread estimator, HL spread
        - Abdi-Ranaldo Spread: AR spread, close-high-low spread estimator, CHL spread
        - Fong-Holden-Trzcinka Spread: FHT spread, zero-return spread

        Shares similar logic:
        - RiskLabAI, edge_estimator (Efficient Discrete Generalized Estimator): https://github.com/RiskLabAI/RiskLabAI.py/blob/v3.2.0/src/RiskLabAI/features/microstructural_features/edge.py#L42
        - RiskLabAI, corwin_schultz_estimator (Corwin-Schultz Spread): https://github.com/RiskLabAI/RiskLabAI.py/blob/v3.2.0/src/RiskLabAI/features/microstructural_features/corwin_schultz.py#L106

        Args:
            period (str, optional): The period to estimate the spread over. Options are: "weekly", "monthly", "quarterly",
                "yearly", "all" (one value over the whole date range). Defaults to "monthly", as in the papers.
            rolling (int, optional): Estimate the spread from the pairs of the last `rolling` periods together
                (method="edge", "fong_holden_trzcinka"), or average the two-day spreads of the last `rolling` periods
                (method="corwin_schultz" and "abdi_ranaldo"), instead of one period (e.g. period='monthly' and
                rolling=3 for a three-month spread at every month end). At least 2. Defaults to None.
            method (str, optional): The estimator. Options are: "edge" (Efficient Discrete Generalized Estimator,
                from the Open, High, Low and Close), "corwin_schultz" (Corwin-Schultz Spread, from the High and
                Low), "abdi_ranaldo" (Abdi-Ranaldo Spread, from the Close, High and Low), "fong_holden_trzcinka"
                (Fong-Holden-Trzcinka Spread, from the returns and the days without a price change). Defaults to
                "edge".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the spread over time. Defaults to False.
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
            pd.DataFrame: The spread as a decimal of the price (0.005 is 0.5%), with the periods as the index
            and the assets as columns.

        Notes:
        - The method uses the daily prices (split-adjusted) of each asset on its own trading days: a day on
        which only another ticker or the benchmark traded is not part of a pair, so the pair is always two
        consecutive trading days of the asset.
        - Both days of a pair fall within the period; a pair across two periods is left out, also in a
        rolling window.
        - A day with a price of 0 or below (a bad bar) is left out.
        - For the EDGE spread, a period with fewer than two pairs with a price change, or in which the Open
        (or the previous Close) equals both the High and the Low on every pair with a price change (only
        single-price days), is NaN. The estimate follows the equations of the authors' `bidask` package
        (`edge` on the days of the period, with negative squared spreads set to 0).
        - For the EDGE spread, the returns $$eta_t - o_t$$, $$eta_t - c(t-1)$$ and $$o_t - c(t-1)$$ in the first factor of
        each product are de-meaned over the pairs with $$tau_t = 1$$, as in the authors' implementation. Setting
        the squared spread of the period rather than each two-day estimate to 0 keeps the estimate consistent.
        - The Roll spread, which uses the covariance of the close-to-close price changes, is `get_roll_spread`.
        - For the Abdi-Ranaldo spread, averaging the square roots of the two-day estimates lowers the level
        when the daily volatility is large relative to the spread (in simulations with a 1% spread and a 1%
        daily volatility the estimate is about 0.8%). The paper accepts this for the closer correlation
        with the effective spread from trade and quote data; the EDGE spread has no such bias.
        - Abdi and Ranaldo discard months with fewer than 12 applicable days; no such minimum is applied
        here, as for the Corwin-Schultz spread, so a period with a single pair has an estimate.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["SNAP", "ETSY", "LYFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-01-01",
            end_date="2025-06-30",
        )

        toolkit.risk.get_bid_ask_spread()
        ```

        Which returns:

        | Date    |   SNAP |   ETSY |   LYFT |   Benchmark |
        |:--------|-------:|-------:|-------:|------------:|
        | 2025-01 | 0      | 0.0032 | 0      |      0.0019 |
        | 2025-02 | 0.0121 | 0      | 0.0296 |      0.0045 |
        | 2025-03 | 0      | 0      | 0      |      0.003  |
        | 2025-04 | 0.0245 | 0.0176 | 0.0219 |      0.0135 |
        | 2025-05 | 0.0173 | 0.0134 | 0      |      0.007  |
        | 2025-06 | 0      | 0      | 0.0061 |      0.0017 |
        """
        check_option(
            "method",
            method,
            ("edge", "corwin_schultz", "abdi_ranaldo", "fong_holden_trzcinka"),
        )

        period = period if period else "monthly"

        check_period(period, ["weekly", "monthly", "quarterly", "yearly", "all"])
        check_rolling(rolling, self._historical_data, period)

        high, low, close = (
            self._get_prices("High"),
            self._get_prices("Low"),
            self._get_prices("Close"),
        )
        if method == "edge":
            spread = market_liquidity_model.get_edge_spread(
                self._get_prices("Open"), high, low, close, period, rolling
            )
        elif method == "corwin_schultz":
            spread = market_liquidity_model.get_corwin_schultz_spread(
                high, low, close, period, rolling
            )
        elif method == "fong_holden_trzcinka":
            spread = market_liquidity_model.get_fong_holden_trzcinka_spread(
                self._get_prices("Return"), period, rolling
            )
        else:
            spread = market_liquidity_model.get_abdi_ranaldo_spread(
                high, low, close, period, rolling
            )

        spread = spread.loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=spread,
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
    def get_bekker_parkinson_volatility(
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
        Calculate the Bekker-Parkinson Volatility per asset and period: the volatility in the daily High/Low
        range once the bid-ask spread of Corwin and Schultz (2012) is taken out.

        The Bekker-Parkinson Volatility is the volatility in the daily High/Low range once the bid-ask spread is taken
        out. The daily High is almost always a trade at the ask and the daily Low one at the bid, so the range of a day
        holds both the volatility and the spread, and a range-based volatility such as Parkinson's overstates the
        volatility of an asset with a wide spread.

        Corwin and Schultz (2012) write the expected squared range of one day and of two days in terms of the spread
        and the volatility; the spread part does not grow with the length of the window while the volatility part does.
        Solving the two equations for the spread gives the Corwin-Schultz spread, and solving them for the volatility
        gives this estimate (López de Prado, 2018, section 19.3.4), the Bekker-Parkinson volatility.

        The formula for the Bekker-Parkinson Volatility is as follows:

        - beta = ln(H_t / L_t)^2 + ln(H(t+1) / L(t+1))^2
        - gamma = ln(max(H_t, H(t+1)) / min(L_t, L(t+1)))^2
        - k_2 = sqrt(8 / pi)
        - sigma_t = max((sqrt(beta / 2) - sqrt(beta)) / (k_2 * (3 - 2 * sqrt(2))) + sqrt(gamma / (k_2^2 * (3 - 2 *
          sqrt(2)))), 0)
        - Bekker Parkinson Volatility = mean(sigma_t) * sqrt(Trading Days per Period)

        Where H and L are the daily High and Low of two consecutive trading days t and t+1 of the asset, with the
        overnight adjustment of day t+1 of the Corwin-Schultz spread, and σ_t is the volatility of the log price
        (continuously compounded) over one day. The mean over the days within the period is scaled to the period by the
        square root of the trading days per period, as the Parkinson Volatility is.

        A higher Bekker-Parkinson Volatility means wider daily ranges once the spread is removed, so it is the
        volatility the High/Low range would show without the bid-ask spread. It is read in the same units as the
        Parkinson Volatility and sits below it where the spread is wide, so compare the two over the same period: the
        gap is the part of the range that the spread explains. A value of zero means the two-day ranges were narrow
        relative to the single-day ranges, so the spread accounts for the whole range, which says nothing about how calm
        the asset was.

        For more information about the method, see the following sources:

        - Corwin, S. A., & Schultz, P. (2012). "A Simple Way to Estimate Bid-Ask Spreads from Daily High and Low
        Prices." The Journal of Finance, 67(2), 719-760.
        - López de Prado, M. (2018). "Advances in Financial Machine Learning." Wiley, section 19.3.4.
        - Parkinson, M. (1980). "The Extreme Value Method for Estimating the Variance of the Rate of Return."
        Journal of Business, 53(1), 61-65.

        Also known as: Corwin-Schultz volatility, spread-adjusted high-low volatility.

        Shares similar logic:
        - RiskLabAI, bekker_parkinson_volatility_estimates: https://github.com/RiskLabAI/RiskLabAI.py/blob/v3.2.0/src/RiskLabAI/features/microstructural_features/bekker_parkinson_volatility_estimator.py#L51

        Args:
            period (str, optional): The period to estimate the volatility over and scale to. Options are: "weekly",
                "monthly", "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "monthly", as
                for the Corwin-Schultz spread.
            rolling (int, optional): Average the two-day volatilities of the last `rolling` periods instead of
                one period (e.g. period='monthly' and rolling=3 for a three-month estimate at every month end).
                At least 2. Defaults to None.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the volatility over time. Defaults to False.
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
            pd.DataFrame: The volatility as a decimal, with the periods as the index and the assets as columns.

        Notes:
        - The pairs are those of the Corwin-Schultz spread: consecutive trading days of the asset of which both
        fall within the period, without days with a price of 0 or below.
        - A two-day volatility below zero (the range over both days is narrow relative to the single days) is
        set to 0 before the average is taken, as in López de Prado's snippet 19.2.
        - RiskLabAI's `bekker_parkinson_volatility_estimates` averages β over a rolling window of days but takes
        γ of the last pair only, and does not adjust for the overnight return. Here σ is taken per pair and
        averaged per period, as the Corwin-Schultz spread is; per pair the two use the same formula.
        - The trading days per period are 252 / 12 for monthly, or 365 / 12 for a ticker that trades on weekends.
        - Related measures: `get_bid_ask_spread`, `get_volatility`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["SNAP", "ETSY", "LYFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-01-01",
            end_date="2025-06-30",
        )

        toolkit.risk.get_bekker_parkinson_volatility()
        ```

        Which returns:

        | Date    |   SNAP |   ETSY |   LYFT |   Benchmark |
        |:--------|-------:|-------:|-------:|------------:|
        | 2025-01 | 0.1554 | 0.1103 | 0.1333 |      0.03   |
        | 2025-02 | 0.1062 | 0.1188 | 0.1899 |      0.0311 |
        | 2025-03 | 0.1375 | 0.1276 | 0.1383 |      0.0458 |
        | 2025-04 | 0.1692 | 0.1336 | 0.1422 |      0.0851 |
        | 2025-05 | 0.1086 | 0.1143 | 0.1353 |      0.0319 |
        | 2025-06 | 0.1184 | 0.1271 | 0.0643 |      0.0236 |
        """
        period = period if period else "monthly"

        check_period(period, ["weekly", "monthly", "quarterly", "yearly", "all"])
        check_rolling(rolling, self._historical_data, period)

        volatility = market_liquidity_model.get_bekker_parkinson_volatility(
            self._get_prices("High"),
            self._get_prices("Low"),
            self._get_prices("Close"),
            period,
            rolling,
        )

        volatility = volatility.loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=volatility,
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
    def get_share_turnover(
        self,
        period: str | None = None,
        rolling: int | None = None,
        method: Literal[
            "turnover", "volatility", "coefficient_of_variation"
        ] = "turnover",
        window: int = 36,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Share Turnover per asset and period: the number of shares traded relative to the
        number of shares outstanding, high for a liquid asset.

        Share Turnover is the number of shares traded in a period relative to the number of shares outstanding. Datar,
        Naik and Radcliffe (1998) use it as a liquidity proxy: a share that changes hands often can be traded at a lower
        cost. They find that stocks with a lower turnover earn higher returns, also after controlling for size, the
        book-to-market ratio and the market beta.

        The formula for the Share Turnover is as follows:

        - Daily Turnover_t = Volume_t / Weighted Average Shares_t
        - Share Turnover = sum(t=1..n, Daily Turnover_t)

        Where the sum runs over the n days within the period, $$Volume_t$$ is the number of shares traded on day t and
        $$Weighted Average Shares_t$$ the number of shares of the last fiscal period that ended on or before day t.

        Chordia, Subrahmanyam and Anshuman (2001) find that stocks whose trading activity varies more earn lower
        returns. The formula for the variability of the turnover is as follows:

        - Turnover Volatility = StdDev(Share Turnover, `window`)
        - Turnover Coefficient of Variation = Turnover Volatility / SMA(Share Turnover, `window`)

        Where StdDev and SMA are the sample standard deviation (with $$n - 1$$ in the denominator) and the average over
        the last window periods.

        A turnover of 0.1 means that 10% of the shares outstanding changed hands in the period, and a value above 1
        means more shares were traded than there are outstanding. A higher Share Turnover means the stock is traded more
        actively, and in the Datar, Naik and Radcliffe reading the less liquid stocks, the ones with low turnover,
        earned higher returns. Turnover is relative to the shares outstanding, so it compares across companies of
        different size, but it says nothing about how far a trade moves the price. A high Turnover Coefficient of
        Variation means trading activity is erratic from period to period.

        For more information about the method, see the following papers:

        - Datar, V. T., Naik, N. Y., & Radcliffe, R. (1998). "Liquidity and Stock Returns: An
        Alternative Test." Journal of Financial Markets, 1(2), 203-219.
        - Chordia, T., Subrahmanyam, A. and Anshuman, V.R. (2001). "Trading Activity and Expected
        Stock Returns." Journal of Financial Economics, 59(1), 3-32.

        Also known as: turnover ratio, share turnover rate, trading turnover, turnover
        volatility, variability of trading activity, `std_turn`.

        Args:
            period (str, optional): The period to sum the daily turnover over. Options are: "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "monthly", as in the
                paper.
            rolling (int, optional): The mean of the turnover of the last `rolling` periods instead of the
                turnover per period (e.g. rolling=3 for the paper's three-month average). At least 2. Only for
                the turnover itself. Defaults to None.
            method (str, optional): The measure. Options are: "turnover" (the Share Turnover), "volatility"
                (its standard deviation over `window` periods), "coefficient_of_variation" (that standard
                deviation over the mean). Defaults to "turnover".
            window (int, optional): The number of periods of the volatility and the coefficient of
                variation; Chordia et al. use 36 months. Defaults to 36.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the turnover over time. Defaults to False.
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
            pd.DataFrame: The Share Turnover as a decimal (or its volatility or coefficient of variation), with
            the periods as the index and the assets as columns.

        Notes:
        - The number of shares is the Weighted Average Shares of the income statement, the share count the
        Toolkit's market capitalization uses as well. Each period's figure applies from the end of its fiscal
        period (from the filing day with a point-in-time Toolkit), so a day never uses a share count that was not yet
        reported. The days before the first fiscal period end in the statements have no share count, so a
        period with such a day is NaN rather than a partial sum, as is a period with a trading day without a
        positive share count.
        - The Volume is that of the asset's own trading days. The benchmark and other assets without
        financial statements are NaN.
        - The share count is not adjusted within a fiscal period, so a stock split during a period changes the
        turnover until the statements of the period after the split apply.
        - The paper measures the turnover per month and averages it over the three months before the month of the
        returns, which a rolling window of 3 gives with the default monthly period. With rolling, the result is the
        mean of the Share Turnover of the last rolling periods.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["SNAP", "ETSY", "LYFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-01-01",
            end_date="2025-06-30",
        )

        toolkit.risk.get_share_turnover()
        ```

        Which returns:

        | Date    |   SNAP |   ETSY |   LYFT |   Benchmark |
        |:--------|-------:|-------:|-------:|------------:|
        | 2025-01 | 0.3433 | 0.4878 | 0.7121 |             |
        | 2025-02 | 0.3536 | 0.6891 | 1.2397 |             |
        | 2025-03 | 0.3493 | 0.7956 | 0.905  |             |
        | 2025-04 | 0.5942 | 0.9174 | 0.7491 |             |
        | 2025-05 | 0.4435 | 0.8986 | 1.1707 |             |
        | 2025-06 | 0.4057 | 1.2026 | 0.6827 |             |
        """
        period = period if period else "monthly"

        check_period(period, ["weekly", "monthly", "quarterly", "yearly", "all"])
        check_rolling(rolling, self._historical_data, period)
        check_option(
            "method", method, ("turnover", "volatility", "coefficient_of_variation")
        )
        volume = self._get_prices("Volume")
        turnover = market_liquidity_model.get_share_turnover(
            volume,
            self._daily_shares(volume),
            period,
            rolling if method == "turnover" else None,
        )
        if method != "turnover":
            turnover = market_liquidity_model.get_turnover_variability(
                turnover, window, method
            )

        turnover = turnover.loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=turnover,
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

    def _get_idiosyncratic_regression_data(
        self, model: str, region: str
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        The daily excess returns and the factor returns of the idiosyncratic volatility and
        skewness regressions.

        Args:
            model (str): "fama_french", "capm", "q" or "q5".
            region (str): The region of the Fama and French factors.

        Returns:
            tuple[pd.DataFrame, pd.DataFrame]: The excess returns per ticker and the factors, on
            the daily dates of the Toolkit.

        Raises:
            InvalidArgumentError: For an unknown model, or a region other than the United States
                with the q-factors.
        """
        check_option("model", model, ["fama_french", "capm", "q", "q5"])

        if model in factor_data_model.Q_FACTOR_MODELS and region != "United States":
            raise InvalidArgumentError(
                f"The q-factors are of US stocks only, so model='{model}' takes region='United States'. "
                "Please leave out region or use model='fama_french'."
            )

        returns = self._historical_data["daily"]["Return"]

        if model == "capm":
            risk_free_rate = self._risk_free_rate_data["daily"].reindex(returns.index)
            excess_returns = returns.sub(risk_free_rate, axis=0)

            return (
                excess_returns.drop(columns="Benchmark"),
                excess_returns[["Benchmark"]],
            )

        if model == "fama_french":
            factors = performance_model.obtain_fama_and_french_three_factor_dataset(
                region=region
            )
            factor_names = ["Mkt-RF", "SMB", "HML"]
        else:
            factors = factor_data_model.obtain_q_factor_dataset()
            factor_names = factor_data_model.Q_FACTOR_MODELS[model]

        # A factor file that could not be retrieved leaves every period empty.
        if factors.empty:
            raise ValueError(f"No factor returns are available for model='{model}'.")

        excess_returns = returns.sub(factors["RF"].reindex(returns.index), axis=0)

        return excess_returns, factors[factor_names].reindex(returns.index)

    @handle_portfolio
    @handle_errors
    def get_idiosyncratic_volatility(
        self,
        period: str | None = None,
        model: str = "fama_french",
        rolling: int | None = None,
        annualize: bool = False,
        region: str = "United States",
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Idiosyncratic Volatility per asset and period: the volatility of the part of the
        returns the factors do not explain.

        Idiosyncratic Volatility is the volatility of the part of the returns that the factors do not explain. Ang,
        Hodrick, Xing and Zhang (2006) regress the daily excess returns of every stock on the Fama and French three
        factors within each month and take the standard deviation of the residuals. Stocks with a high idiosyncratic
        volatility earn strikingly low returns in the following month, the idiosyncratic volatility puzzle: a
        diversified investor is not exposed to this risk, so it should not be priced at all, let alone negatively.

        The factors can also be those of the CAPM, in which the regression is the market model on the excess return of
        the benchmark, or those of the q-factor model of Hou, Xue and Zhang (2015), the market, size, investment and
        return on equity factors (the q5 model of Hou, Mo, Xue and Zhang (2021) adds expected growth), the variant of
        their anomaly replications.

        The formula for the Idiosyncratic Volatility with the Fama and French three factors is as follows:

        - Excess Return_t = alpha + beta_1 * Mkt RF_t + beta_2 * SMB_t + beta_3 * HML_t + epsilon_t
        - Idiosyncratic Volatility = std(epsilon_t) * sqrt(Trading Days per Period)

        The formula of the regression with the CAPM is as follows:

        - Excess Return_t = alpha + beta * Benchmark Excess Return_t + epsilon_t

        The formula of the regression with the q-factor model is as follows:

        - Excess Return_t = alpha + beta_1 * MKT_t + beta_2 * ME_t + beta_3 * IA_t + beta_4 * ROE_t + epsilon_t

        Where Mkt RF is the market factor Mkt-RF, SMB and HML the size and value factors, MKT, ME, IA and ROE the
        market, size, investment and return on equity factors of the q-factor model and $$epsilon_t$$ the residual of day
        t. The regression runs on the daily returns within the period, and std is the sample standard deviation (with
        $$n - 1$$ in the denominator) of the residuals, scaled to the period by the trading days per period.

        A higher Idiosyncratic Volatility means the stock moves more on its own, beyond what the factors explain, and a
        lower one means the factors account for more of its moves. In the same window, one minus the squared ratio of
        the idiosyncratic to the total volatility is roughly the share of variance the factors explain, so a stock with
        a high total volatility can still have a low idiosyncratic one. The figure depends on the factor model, so
        compare stocks only on the same model and window.

        For more information about the method, see the following papers:

        - Ang, A., Hodrick, R. J., Xing, Y., & Zhang, X. (2006). "The Cross-Section of
        Volatility and Expected Returns." The Journal of Finance, 61(1), 259-299.
        - Hou, K., Xue, C. and Zhang, L. (2015). "Digesting Anomalies: An Investment Approach."
        Review of Financial Studies, 28(3), 650-705.
        - Hou, K., Mo, H., Xue, C. and Zhang, L. (2021). "An Augmented q-Factor Model with
        Expected Growth." Review of Finance, 25(1), 1-41.

        Also known as: IVOL, idiosyncratic risk, residual volatility, specific risk.

        Args:
            period (str, optional): The period each regression runs within. Options are: "monthly", "quarterly",
                "yearly", "all" (one value over the whole date range). Defaults to "monthly", as in the paper.
            model (str, optional): The factors to regress on. Options are: "fama_french" (the Fama and French
                three factors Mkt-RF, SMB and HML), "capm" (the excess return of the benchmark), "q" (the
                q-factors MKT, ME, IA and ROE of Hou, Xue and Zhang), "q5" (the q-factors and expected growth
                EG). Defaults to "fama_french".
            rolling (int, optional): Regress on the daily returns of the last `rolling` periods instead of one
                period (e.g. period='monthly' and rolling=12 for a one-year window at every month end).
                At least 2. Defaults to None.
            annualize (bool, optional): Whether to scale the daily standard deviation of the residuals to a
                year (√252) instead of to the period. Defaults to False.
            region (str, optional): The region whose Fama and French factors to use with model="fama_french".
                Options are: "United States", "Developed", "Developed ex US", "Europe", "Japan", "Asia Pacific
                ex Japan", "North America". Every region's factors are U.S. dollar returns. Defaults to
                "United States".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the Idiosyncratic Volatility over time.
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
            pd.DataFrame: The Idiosyncratic Volatility, with the periods as the index and the assets as
            columns.

        Notes:
        - The trading days per period are 252 / 12 (monthly), 252 / 4 (quarterly) or 252 (yearly), the scaling of the
        Volatility of the Risk module; annualized it is √252 for every period.
        - A period with fewer than 15 daily returns (the paper's minimum) is NaN.
        - The returns are the daily returns of the Adjusted Close on the asset's own trading days.
        - With the Fama and French factors, the excess return is the return minus the risk-free rate (RF) of the
        Fama and French dataset, the one-month Treasury bill the factors are built with, as in the paper.
        The dataset is published with a delay of a month or more, so the most recent periods are NaN.
        - With the q-factors (US stocks only, from global-q.org), the excess return is the return minus their
        risk-free rate, the one-month Treasury bill rate. They are updated once a year, through December of the
        year before, so the periods of the current year are NaN.
        - With the CAPM, the excess returns are taken over the risk-free rate of the Toolkit, an annually
        compounded yield converted to a daily rate with (1 + rate)^(1 / 252) - 1, and the benchmark itself is
        left out, as its residuals are 0.
        - The regression runs on the days with a return for both the asset and every factor.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "TSLA", "KO"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-01-01",
            end_date="2025-06-30",
        )

        toolkit.risk.get_idiosyncratic_volatility()
        ```

        Which returns:

        | Date    |   AAPL |   TSLA |     KO |   Benchmark |
        |:--------|-------:|-------:|-------:|------------:|
        | 2025-01 | 0.077  | 0.1089 | 0.0393 |      0.0015 |
        | 2025-02 | 0.0598 | 0.1275 | 0.0602 |      0.0028 |
        | 2025-03 | 0.0576 | 0.168  | 0.0413 |      0.0037 |
        | 2025-04 | 0.0545 | 0.1187 | 0.053  |      0.011  |
        | 2025-05 | 0.0659 | 0.0962 | 0.0457 |      0.0035 |
        | 2025-06 | 0.043  | 0.188  | 0.0286 |      0.0023 |
        """
        period = period if period else "monthly"

        check_period(period, ["monthly", "quarterly", "yearly", "all"])
        check_rolling(rolling, self._historical_data, period)
        excess_returns, factor_returns = self._get_idiosyncratic_regression_data(
            model, region
        )

        volatility = market_liquidity_model.get_idiosyncratic_volatility(
            excess_returns, factor_returns, period, rolling, annualize
        )

        volatility = volatility.loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=volatility,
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
    def get_idiosyncratic_skewness(
        self,
        period: str | None = None,
        model: str = "fama_french",
        rolling: int | None = None,
        region: str = "United States",
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Idiosyncratic Skewness per asset and period: the skewness of the part of the
        returns the factors do not explain, positive for a stock with lottery-like jumps up.

        Idiosyncratic Skewness is the skewness of the part of the returns that the factors do not explain, positive for
        a stock with lottery-like jumps up. Total skewness mixes in the skewness of the market and the co-skewness with
        it; the residuals leave only the asymmetry that belongs to the stock itself.

        Bali, Engle and Murray (2016) regress the daily excess returns of every stock on the Fama and French three
        factors (or the market alone) within each month and take the skewness of the residuals. Stocks with a high
        idiosyncratic skewness earn lower returns the next month in equal-weighted portfolios: investors who like
        lottery-like payoffs overpay for them, as Boyer, Mitton and Vorkink (2010) find for expected idiosyncratic
        skewness.

        The formula for the Idiosyncratic Skewness with the Fama and French three factors is as follows:

        - Excess Return_t = alpha + beta_1 * Mkt RF_t + beta_2 * SMB_t + beta_3 * HML_t + epsilon_t
        - Idiosyncratic Skewness = n / ((n - 1) * (n - 2)) * sum(t=1..n, (epsilon_t / std(epsilon))^3)

        The formula of the regressions with the CAPM and the q-factor model is as follows:

        - Excess Return_t = alpha + beta * Benchmark Excess Return_t + epsilon_t
        - Excess Return_t = alpha + beta_1 * MKT_t + beta_2 * ME_t + beta_3 * IA_t + beta_4 * ROE_t + epsilon_t

        Where Mkt RF is the market factor Mkt-RF, SMB and HML the size and value factors, MKT, ME, IA and ROE the market,
        size, investment and return on equity factors of the q-factor model and $$epsilon_t$$ the residual of day t. The
        regression runs on the daily returns within the period, n is the number of days and std the sample standard
        deviation (with $$n - 1$$ in the denominator) of the residuals. The formula is the bias-adjusted sample skewness
        (G1), which the skewness of the Risk module also uses.

        A positive Idiosyncratic Skewness means the part of the returns the factors do not explain has a long right
        tail, a few large gains that the stock's usual moves do not produce, and a negative one a long left tail with
        occasional large losses. Being standardized, it compares across stocks with different volatility, but a few
        large residuals move it strongly, so compare stocks over the same long window and factor model.

        For more information about the method, see the following sources:

        - Bali, T. G., Engle, R. F. and Murray, S. (2016). "Empirical Asset Pricing: The Cross
        Section of Stock Returns." Wiley, Chapter 13 (Skewness).
        - Boyer, B., Mitton, T. and Vorkink, K. (2010). "Expected Idiosyncratic Skewness." The
        Review of Financial Studies, 23(1), 169-202.
        - Hou, K., Xue, C. and Zhang, L. (2015). "Digesting Anomalies: An Investment Approach."
        Review of Financial Studies, 28(3), 650-705.

        Also known as: ISKEW, idiosyncratic skewness, residual skewness, IdioSkew.

        Shares similar logic:
        - scipy, skew: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.skew.html

        Args:
            period (str, optional): The period each regression runs within. Options are: "monthly", "quarterly",
                "yearly", "all" (one value over the whole date range). Defaults to "monthly", as in the book.
            model (str, optional): The factors to regress on. Options are: "fama_french" (the Fama and French
                three factors Mkt-RF, SMB and HML), "capm" (the excess return of the benchmark), "q" (the
                q-factors MKT, ME, IA and ROE of Hou, Xue and Zhang), "q5" (the q-factors and expected growth
                EG). Defaults to "fama_french".
            rolling (int, optional): Regress on the daily returns of the last `rolling` periods instead of one
                period (e.g. period='monthly' and rolling=12 for a one-year window at every month end).
                At least 2. Defaults to None.
            region (str, optional): The region whose Fama and French factors to use with model="fama_french".
                Options are: "United States", "Developed", "Developed ex US", "Europe", "Japan", "Asia Pacific
                ex Japan", "North America". Every region's factors are U.S. dollar returns. Defaults to
                "United States".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the Idiosyncratic Skewness over time.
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
            pd.DataFrame: The Idiosyncratic Skewness, with the periods as the index and the assets as
            columns.

        Notes:
        - A period with fewer than 15 daily returns is NaN.
        - The returns are the daily returns of the Adjusted Close on the asset's own trading days.
        - With the Fama and French factors, the excess return is the return minus the risk-free rate (RF) of the
        Fama and French dataset. The dataset is published with a delay of a month or more, so the most recent
        periods are NaN.
        - With the q-factors (US stocks only, from global-q.org), the excess return is the return minus their
        risk-free rate, the one-month Treasury bill rate. They are updated once a year, through December of the
        year before, so the periods of the current year are NaN.
        - With the CAPM, the excess returns are taken over the risk-free rate of the Toolkit, an annually
        compounded yield converted to a daily rate with (1 + rate)^(1 / 252) - 1, and the benchmark itself is
        left out, as its residuals are 0.
        - The regression runs on the days with a return for both the asset and every factor.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "TSLA", "KO"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-01-01",
            end_date="2025-06-30",
        )

        toolkit.risk.get_idiosyncratic_skewness()
        ```

        Which returns:

        | Date    |    AAPL |    TSLA |      KO |   Benchmark |
        |:--------|--------:|--------:|--------:|------------:|
        | 2025-01 |  0.7562 |  0.8377 |  0.496  |      0.6898 |
        | 2025-02 | -0.1736 | -0.2041 |  1.1184 |      0.3884 |
        | 2025-03 | -0.1632 | -0.3836 | -0.4182 |      0.2761 |
        | 2025-04 | -0.4433 |  0.3388 | -0.4442 |     -1.0935 |
        | 2025-05 | -1.321  |  0.5008 |  1.0094 |      0.4741 |
        | 2025-06 |  0.4936 | -0.826  | -0.1474 |      0.6629 |
        """
        period = period if period else "monthly"

        check_period(period, ["monthly", "quarterly", "yearly", "all"])
        check_rolling(rolling, self._historical_data, period)

        excess_returns, factor_returns = self._get_idiosyncratic_regression_data(
            model, region
        )

        skewness = market_liquidity_model.get_idiosyncratic_skewness(
            excess_returns, factor_returns, period, rolling
        )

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
    @transform_result
    def get_vpin(
        self,
        buckets: int = 50,
        window: int = 50,
        degrees_of_freedom: float | None = None,
        rounding: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Volume-Synchronized Probability of Informed Trading (VPIN) of Easley, López de Prado and
        O'Hara (2012) per asset and day, from daily bars: how one-sided, and thus toxic, the order flow is.

        The Volume-Synchronized Probability of Informed Trading (VPIN) measures the toxicity of the order flow, the
        share of the volume that is one-sided: informed traders buy (or sell) persistently, while uninformed trading
        roughly balances. A high VPIN means a one-sided market in which market makers lose to informed traders and may
        withdraw; Easley, López de Prado and O'Hara (2012) find that VPIN was at its highest in the hours before the
        flash crash of 6 May 2010.

        The volume is cut into buckets of the same size (a volume clock rather than a time clock), the volume of each
        bucket is split into buys and sells with the Bulk Volume Classification (a large rise is mostly buying, a day
        without a change half buying and half selling) and VPIN is the mean order imbalance over the last 50 buckets.

        The formula for the VPIN is as follows:

        - Delta P_t = P_t - P(t-1)
        - V_{B,t} = V_t * Z(Delta P_t / sigma_P)
        - V_{S,tau} = V - V_{B,tau}
        - VPIN = sum(tau=1..n, abs(V_{S,tau} - V_{B,tau})) / (n * V)

        Where P is the Adjusted Close and $$V_t$$ the Volume of day t, Z the cumulative distribution function of the
        standard normal distribution (or of the Student-t distribution), $$sigma_P$$ the sample standard deviation (with
        $$n - 1$$ in the denominator) of the price changes over a trailing window of days, $$V_{B,tau}$$ the buy volume of
        the volume in bucket $$tau$$, V the volume of a bucket and n the number of buckets the sum runs over.

        On daily bars VPIN is a coarse approximation of a measure designed for intraday data. The paper fills 50
        buckets a day from one-minute bars, so its VPIN measures the toxicity within a day. On daily bars the finest
        classification is a whole day, which nets the buying and selling within it, and a bucket holds about a day of
        volume, so VPIN here is a slow-moving estimate of the one-sidedness of the volume over about 50 trading days.
        Use it to compare assets and periods, not as the published intraday VPIN or as a warning of an intraday
        liquidity crash.

        For more information about the method, see the following sources:

        - Easley, D., López de Prado, M., & O'Hara, M. (2012). "Flow Toxicity and Liquidity in a High-Frequency
        World." The Review of Financial Studies, 25(5), 1457-1493.
        - Easley, D., López de Prado, M., & O'Hara, M. (2016). "Discerning Information from Trade Data." Journal
        of Financial Economics, 120(2), 269-285.
        - López de Prado, M. (2018). "Advances in Financial Machine Learning." Wiley, section 19.5.2.

        Also known as: volume-synchronized probability of informed trading, flow toxicity, order flow toxicity.

        Shares similar logic:
        - RiskLabAI, volume_synchronized_pin: https://github.com/RiskLabAI/RiskLabAI.py/blob/v3.2.0/src/RiskLabAI/features/microstructural_features/order_flow.py#L157

        Args:
            buckets (int, optional): The number of buckets n VPIN is the mean over. Defaults to 50, as in the
                paper.
            window (int, optional): The number of days the standard deviation of the price changes of the
                classification is taken over. Defaults to 50.
            degrees_of_freedom (float | None, optional): The degrees of freedom of a Student-t distribution for
                the classification, as in Easley, López de Prado and O'Hara (2016), instead of the standard normal
                distribution. Defaults to None.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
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
            pd.DataFrame: VPIN between 0 and 1, with the dates as the index and the assets as columns.

        Notes:
        - The volume of a bucket is the mean daily Volume of the asset over its first `window` days, the days
        before the first one classified, so a bucket holds about a day of trading at the start of the data and the
        volume clock is fixed in advance, as in the paper. Every VPIN thus uses the data up to its day only; when
        the volume grows over the years, the buckets fill faster and VPIN spans fewer days.
        - A day that fills more than the rest of a bucket carries its excess volume into the next bucket with its
        own buy share, as in the paper, so every bucket holds the same volume.
        - VPIN is updated on the day a bucket completes and kept on the days in between; it is NaN until the
        first `window` days are classified and `buckets` buckets are complete, so start the Toolkit about half
        a year before the first date of interest.
        - The days are those the asset traded on; the Adjusted Close keeps a dividend from counting as selling.
        - Every bucket holds the same volume V, so the mean imbalance of the buckets is divided by that volume.
        - The Student-t distribution is used with `degrees_of_freedom`, $$sigma_P$$ is taken over the last window days and
        n is the number of buckets.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["SNAP", "ETSY", "LYFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2024-07-01",
            end_date="2025-06-30",
        )

        toolkit.risk.get_vpin().tail()
        ```

        Which returns:

        | Date       |   SNAP |   ETSY |   LYFT |   Benchmark |
        |:-----------|-------:|-------:|-------:|------------:|
        | 2025-06-24 | 0.2988 | 0.5868 | 0.4158 |      0.2241 |
        | 2025-06-25 | 0.3125 | 0.5908 | 0.4132 |      0.2323 |
        | 2025-06-26 | 0.3138 | 0.6208 | 0.4149 |      0.2339 |
        | 2025-06-27 | 0.3097 | 0.6293 | 0.4178 |      0.2457 |
        | 2025-06-30 | 0.3153 | 0.6162 | 0.4109 |      0.2541 |
        """
        vpin = market_liquidity_model.get_vpin(
            self._get_prices("Adj Close"),
            self._get_prices("Volume"),
            buckets=buckets,
            window=window,
            degrees_of_freedom=degrees_of_freedom,
        )

        vpin = vpin.loc[self._start_date : self._end_date]

        return apply_rounding(
            vpin, rounding if rounding is not None else self._rounding
        )

    @handle_portfolio
    @handle_errors
    def get_zero_trading_days(
        self,
        period: str | None = None,
        rolling: int | None = None,
        method: Literal["zero_return", "zero_volume", "liu"] = "zero_return",
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate how often an asset does not trade or its price does not move, per period: the share of
        trading days with a return of zero or without volume, or Liu's (2006) turnover-adjusted measure.

        The zero trading days measures count how often an asset does not trade or its price does not move, a trading
        discontinuity that is a sign of illiquidity: an asset that often does not trade, or whose price does not move
        while the market does, is costly to trade. A price only moves once the change of its value exceeds the cost of
        trading on it, so the more often the price stands still, the higher that cost. The measures need nothing but
        daily prices and volume, which makes them of use for markets and periods without quote data. An asset that
        trades and moves every day scores 0, so the measures separate only the assets with days without a price change
        or without volume.

        The Zero Return Days measure is the share of the trading days of a period on which the price does not change.
        Lesmond, Ogden and Trzcinka (1999) estimate the transaction costs of a stock from it: informed traders only
        trade when the value has moved by more than the cost, so on the other days the price stays put.

        The formula for the Zero Return Days counts the number of days $$N_R$$ with a return $$R_t$$ of zero among the N
        trading days of the period:

        - Zero Return Days = N_R / N

        A share of 0.05 means one trading day in twenty without a price change. The higher the share, the more costly
        the asset is to trade; a price that is stale because nobody trades, or that is quoted in large ticks, raises
        it as well.

        The Zero Volume Days measure is the share of the trading days of a period on which the asset does not trade at
        all, the count that Liu (2006) builds his liquidity measure on.

        The formula for the Zero Volume Days counts the number of days $$N_V$$ with a volume $$V_t$$ of zero among the N
        trading days of the period:

        - Zero Volume Days = N_V / N

        A higher share is a less liquid asset, which can go days without a trade. For an asset that trades every day
        the share is 0, so the measure separates only the assets that go days without a trade.

        The Liu Liquidity Measure (LM) of Liu (2006) is the number of zero-volume days, standardised to a month of 21
        trading days and adjusted by the turnover to break ties between stocks with the same count: of two stocks that
        both trade every day, the one with the lower turnover is the less liquid. Liu shows that a liquidity-augmented
        CAPM with this measure explains the size and value premia; the 12-month version, LM12, is the main measure of
        the paper.

        The formula for the Liu Liquidity Measure starts from the turnover $$TO_x$$ over x months, the sum of the daily
        volume $$V_t$$ over the weighted average shares outstanding $$S_t$$ across the N trading days of those months:

        - TO_x = sum(t=1..N, V_t / S_t)

        It adds a small turnover term to the number of zero-volume days $$N_V$$, with the Deflator 480,000 for one month
        and 11,000 for longer (the values of Liu, which keep the turnover term below one zero-volume day), and scales
        the count to 21 trading days per month:

        - LM_x = (N_V + (1 / TO_x) / Deflator) * 21 * x / N

        The measure is in days: a higher value is a less liquid stock, and the turnover term only orders stocks with
        the same number of zero-volume days.

        For more information, see the following sources:

        - Zero Return Days: Lesmond, D. A., Ogden, J. P., & Trzcinka, C. A. (1999). "A New Estimate of Transaction
        Costs." The Review of Financial Studies, 12(5), 1113-1141.
        - Zero Volume Days, Liu Liquidity Measure: Liu, W. (2006). "A Liquidity-Augmented Capital Asset Pricing
        Model." Journal of Financial Economics, 82(3), 631-671.

        Also known as:
        - Zero Return Days: zero returns, Lesmond-Ogden-Trzcinka measure, LOT zeros, zero-return proportion, trading
        discontinuity
        - Zero Volume Days: zero volume, non-trading days, no-trade days
        - Liu Liquidity Measure: Liu's LM, LM12, Liu liquidity, turnover-adjusted zero volume

        Args:
            period (str, optional): The period counted over. Options are: "weekly", "monthly", "quarterly", "yearly",
                "all" (one value over the whole date range). Defaults to "monthly"; Liu's measure is defined for months.
            rolling (int, optional): Count over the last `rolling` periods together (rolling=12 with a monthly
                period gives Liu's LM12). At least 2. Defaults to None.
            method (str, optional): The measure. Options are: "zero_return" (Zero Return Days, the share of days
                with a return of zero), "zero_volume" (Zero Volume Days, the share of days without volume), "liu"
                (Liu Liquidity Measure, which needs the shares outstanding). Defaults to "zero_return".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the measure over time. Defaults to False.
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
            pd.DataFrame: The share of days (a decimal) or Liu's measure (in days), with the periods as the
            index and the assets as columns.

        Notes:
        - The trading days are the asset's own: a day on which only another asset or the benchmark traded
        is not counted. A day with a price but no volume is a zero-volume day.
        - N counts the trading days of the period, or of the last `rolling` periods, and x is the number of
        months of the Liu Liquidity Measure: 1, or `rolling` with a monthly period (rolling=12 gives LM12).
        $$S_t$$ is the Weighted Average Shares.
        - Liu's measure needs the shares outstanding of the statements, so assets without them (the
        benchmark) and periods before the first fiscal period end are NaN.
        - Large caps rarely have a day without a price change, so the measures separate small and
        less traded stocks.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["SNAP", "ETSY", "LYFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-01-01",
            end_date="2025-06-30",
        )

        toolkit.risk.get_zero_trading_days()
        ```

        Which returns:

        | Date    |   SNAP |   ETSY |   LYFT |   Benchmark |
        |:--------|-------:|-------:|-------:|------------:|
        | 2025-01 |      0 | 0      |   0    |           0 |
        | 2025-02 |      0 | 0.0526 |   0    |           0 |
        | 2025-03 |      0 | 0      |   0    |           0 |
        | 2025-04 |      0 | 0      |   0    |           0 |
        | 2025-05 |      0 | 0      |   0    |           0 |
        | 2025-06 |      0 | 0      |   0.05 |           0 |
        """
        check_option("method", method, ("zero_return", "zero_volume", "liu"))

        period = period if period else "monthly"

        check_period(period, ["weekly", "monthly", "quarterly", "yearly", "all"])
        check_rolling(rolling, self._historical_data, period)

        volume = self._get_prices("Volume")
        turnover = (
            volume / self._daily_shares(volume).where(lambda shares: shares > 0)
            if method == "liu"
            else None
        )
        zero_days = market_liquidity_model.get_zero_trading_days(
            self._get_prices("Return"), volume, turnover, method, period, rolling
        )

        zero_days = zero_days.loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=zero_days,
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
    def get_price_delay(
        self,
        period: str | None = None,
        method: Literal["d1", "d2", "d3"] = "d1",
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the price delay of Hou and Moskowitz (2005) per asset and period: how much of the market's
        news the price takes up only in the weeks after, a measure of the frictions that slow the spread of
        information.

        The price delay of Hou and Moskowitz (2005) measures how much of the market's news the price of an asset takes
        up only in the weeks after, a measure of the frictions that slow the spread of information. The weekly returns
        of the asset are regressed on the benchmark's returns of the same week and of the four weeks before. A price
        that reacts at once has all of its market sensitivity in the same week; a delayed one has part of it in the
        lagged returns.

        The formula for the price delay is as follows:

        - r_t = alpha + beta * r_{m,t} + sum(n=1..4, delta_n * r_{m,t-n}) + epsilon_t
        - r_t = alpha + beta * r_{m,t} + epsilon_t
        - D_1 = 1 - R_R^2 / R_U^2
        - D_2 = sum(n=1..4, n * delta_n) / (beta + sum(n=1..4, delta_n))
        - D_3 = sum(n=1..4, n * delta_n / SE(delta_n)) / (beta / SE(beta) + sum(n=1..4, delta_n / SE(delta_n)))

        Where the first line is the unrestricted and the second the restricted regression, $$R_U^2$$ and $$R_R^2$$ their
        R-squared, $$r_t$$ the weekly return of the asset, $$r_{m,t}$$ that of the benchmark, $$delta_n$$ the coefficient
        of the benchmark return n weeks before and SE the standard error of a coefficient.

        $$D_2$$ weighs the lagged coefficients by how late they are, and $$D_3$$ does so with the coefficients scaled by
        their precision. Hou and Moskowitz find that the most delayed firms are small, followed by few analysts and
        institutions, and earn a large premium that the size, value and liquidity premia do not explain.

        D1 runs from 0, when all of the market sensitivity comes in the same week, to 1, when none of it does, so a
        higher D1 means a more delayed price. D2 and D3 weigh the lagged coefficients by how late they are, and a higher
        value means the response comes later. The lags are measured against the benchmark, so compare stocks over the
        same benchmark and weeks rather than across different markets.

        For more information about the method, see the following paper:

        - Hou, K. and Moskowitz, T. J. (2005). "Market Frictions, Price Delay, and the Cross-Section of
        Expected Returns." The Review of Financial Studies, 18(3), 981-1020.

        Also known as: Hou-Moskowitz delay, D1 delay, PriceDelayRsq, PriceDelaySlope, PriceDelayTstat.

        Args:
            period (str, optional): The period each regression runs over. Options are: "quarterly", "yearly", "all" (one
                value over the whole date range). Defaults to "yearly", the year of weekly returns of the paper.
            method (str, optional): The delay measure. Options are: "d1" (the share of the R² of the lags),
                "d2" (the lag-weighted coefficients), "d3" (the lag-weighted t-statistics). Defaults to "d1".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the delay over time. Defaults to False.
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
            pd.DataFrame: The price delay with the periods as the index and the assets as columns.

        Notes:
        - The weekly returns are those of the Toolkit's weekly data (from the Adjusted Close), and the
        regressions need at least 12 weeks with the four lagged benchmark returns, so the first four weeks of
        the data only serve as lags.
        - Hou and Moskowitz estimate the delay per stock and also of portfolios of stocks sorted by it, as
        the individual estimates are noisy; a single stock's D2 and D3 can be far outside [0, 1] when its
        coefficients nearly cancel.
        - The benchmark has no delay against itself.
        - $$D_1$$, $$D_2$$ and $$D_3$$ are the D1, D2 and D3 of the result.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "SNAP", "ETSY"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2020-01-01",
            end_date="2025-12-31",
        )

        toolkit.risk.get_price_delay()
        ```

        Which returns:

        |      |   AAPL |   SNAP |   ETSY |
        |:-----|-------:|-------:|-------:|
        | 2020 | 0.0726 | 0.3822 | 0.061  |
        | 2021 | 0.0183 | 0.2828 | 0.1785 |
        | 2022 | 0.0131 | 0.0863 | 0.1098 |
        | 2023 | 0.0748 | 0.1119 | 0.063  |
        | 2024 | 0.223  | 0.4481 | 0.7619 |
        | 2025 | 0.017  | 0.2671 | 0.2373 |
        """
        check_option("method", method, ("d1", "d2", "d3"))

        period = period if period else "yearly"

        check_period(period, ["quarterly", "yearly", "all"])

        weekly_returns = self._historical_data["weekly"]["Return"]
        delay = market_liquidity_model.get_price_delay(
            weekly_returns.drop(columns="Benchmark", errors="ignore"),
            weekly_returns["Benchmark"],
            period,
            method,
        )

        delay = delay.loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=delay,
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

    def _get_order_market_data(
        self, order_value: float | list[float], window: int, with_shares: bool
    ) -> pd.DataFrame:
        """
        The size of the order and the market it trades in, per ticker, over the last trading days
        up to the end date.

        Args:
            order_value (float | list[float]): The value of the order, one for every ticker or
                one per ticker.
            window (int): The trading days the volume and the volatility are measured over.
            with_shares (bool): Whether to include the shares outstanding.

        Returns:
            pd.DataFrame: The Price, Average Daily Volume, Daily Volatility, Shares Outstanding
            (when asked for) and Order Shares, with the tickers as index. A ticker with a
            shorter history than the window has no volume and volatility.
        """
        validate_window("window", window, minimum=2)

        def last_days(column: str) -> pd.DataFrame:
            prices = self._get_prices(column).loc[: self._end_date]
            # An order is placed in one security, so neither the benchmark nor a portfolio has one.
            return prices.drop(columns=["Benchmark", "Portfolio"], errors="ignore")

        close, volume, returns = map(last_days, ("Close", "Volume", "Return"))
        tickers = close.columns
        order_values = np.asarray(order_value, dtype=float)
        if order_values.ndim == 0:
            order_values = np.full(len(tickers), order_values)
        if len(order_values) != len(tickers):
            raise InvalidArgumentError(
                f"Give one order_value or one per ticker ({', '.join(tickers)}), not "
                f"{len(order_values)}."
            )
        if any(not value > 0 for value in order_values):
            raise InvalidArgumentError("Every order_value must be positive.")

        rows = {}
        for ticker, value in zip(tickers, order_values, strict=True):
            traded = volume[ticker].dropna().tail(window)
            changes = returns[ticker].dropna().tail(window)
            enough = len(traded) == window and len(changes) == window
            if not enough:
                logger.warning(
                    "%s has fewer than %s trading days up to %s, so its cost is left empty; "
                    "choose a shorter window or an earlier start_date.",
                    ticker,
                    window,
                    self._end_date,
                )
            prices = close[ticker].dropna()
            price = prices.iloc[-1] if len(prices) else np.nan
            average_volume = traded.mean() if enough else np.nan
            rows[ticker] = {
                "Price": price,
                # A ticker without volume, such as an index, can't be traded.
                "Average Daily Volume": (
                    average_volume if average_volume > 0 else np.nan
                ),
                "Daily Volatility": changes.std() if enough else np.nan,
                "Order Shares": value / price,
            }
        market = pd.DataFrame.from_dict(rows, orient="index", dtype=float)

        if with_shares:
            # The last row, which without any trading day has no value (NaN) per ticker.
            shares = self._daily_shares(volume).ffill().tail(1).max()
            market["Shares Outstanding"] = shares.where(shares > 0)
            missing = list(market.index[market["Shares Outstanding"].isna()])
            if missing:
                logger.warning(
                    "No shares outstanding were found for %s, which the model of Almgren et al. "
                    "needs. get_trading_cost(method='square_root') does without them.",
                    ", ".join(missing),
                )

        return market

    @handle_errors
    def get_trading_cost(
        self,
        order_value: float | list[float] = 1_000_000,
        horizon: float = 1.0,
        method: Literal["almgren", "square_root"] = "almgren",
        window: int = 63,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate what buying or selling a given amount of each asset is expected to cost through its own price
        impact, before the order is traded, and how uncertain that cost is.

        A large order moves the price against itself. That price impact is the main cost of trading for anyone who
        trades a meaningful part of the daily volume, and unlike commissions it is not visible beforehand. This pre-trade
        estimate relates the size of the order to the average daily volume and the volatility of the asset, which
        explain most of the differences in impact between stocks.

        The model of Almgren, Thum, Hauptmann and Li (2005), estimated from almost 30,000 orders in US stocks, splits
        the impact in two. The permanent impact is the information the market takes from the order and stays. The
        temporary impact is the price of trading fast and is gone when the order is done. An order traded at an even pace
        pays half of the permanent impact, as it builds up along the way, and all of the temporary impact.

        The formula for the model of Almgren et al. is as follows:

        - Permanent Impact = 0.314 * sigma * X / V * (Theta / V)^(1 / 4)
        - Temporary Impact = 0.142 * sigma * (X / (V * T))^(3 / 5)
        - Cost = Permanent Impact / 2 + Temporary Impact

        Where X is the order in shares, V the average daily volume, $$sigma$$ the daily volatility, $$Theta$$ the shares
        outstanding and T the horizon in trading days.

        The square root law is the empirical regularity that the impact grows with the square root of the size, in which
        the pace of trading hardly matters (Tóth et al., 2011). The formula for the square root law is as follows:

        - Impact = sigma * sqrt(X / V)
        - Cost = 2 / 3 * Impact

        Where the Impact is that at the end of the order and the Cost the average over its shares.

        The formula for the timing risk, for both methods, is as follows:

        - Timing Risk = sigma * sqrt(T / 3)

        Read the Cost as the expected difference between the average price of the order and the price before it started,
        as a fraction of the value: 0.001 on an order of 1,000,000 is 1,000. The Timing Risk is the standard deviation
        around it from the price moving while the order trades. A longer horizon lowers the temporary impact and raises
        the timing risk. The Volume Share says how large the order is: most orders behind the estimates of
        Almgren et al. were a few percent of the daily volume or less, so the cost of a much larger one is an
        extrapolation.

        For more information about the method, see the following papers:

        - Almgren, R., Thum, C., Hauptmann, E. and Li, H. (2005). "Direct Estimation of Equity Market Impact." Risk,
        18(7), 58-62.
        - Tóth, B., Lempérière, Y., Deremble, C., de Lataillade, J., Kockelkoren, J. and Bouchaud, J.-P. (2011).
        "Anomalous Price Impact and the Critical Nature of Liquidity in Financial Markets." Physical Review X, 1(2),
        021006.

        Also known as: market impact cost, pre-trade cost estimate, implementation shortfall estimate, slippage, square
        root law.

        Args:
            order_value (float | list[float], optional): The value of the order in the currency of the asset, buying
                or selling. One value for every asset or a list with one per asset. Defaults to 1,000,000.
            horizon (float, optional): The trading days the order is spread over, 0.5 for half a day. Defaults to 1.
            method (str, optional): The model. Options are: "almgren" (Almgren, Thum, Hauptmann and Li, 2005),
                "square_root" (the square root law). Defaults to "almgren".
            window (int, optional): The number of trading days up to the end date the average volume and the
                volatility are measured over. At least 2. Defaults to 63, about three months.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per asset the Order Shares, Volume Share (of a day), Permanent Impact and Temporary Impact (or
            the Impact of the square root law), the Cost and Timing Risk as fractions of the order value, and the Cost
            Value in the currency of the asset.

        Notes:
        - The impact comes on top of commissions, taxes and the bid-ask spread of small orders.
        - The coefficients of Almgren et al. are averages over US stocks from December 2001 to June 2003. Markets
        have changed since, and small or foreign stocks can differ, so use the cost to compare orders and as an order
        of magnitude.
        - 4 decimals is 1 basis point, more than a small order in a liquid stock costs, so raise the rounding for those.
        - The shares outstanding are the Weighted Average Shares of the income statement, which funds and currencies do
        not have. The square root law does without.
        - The benchmark is left out, as an index is not traded itself.
        - The schedule that balances the cost against the timing risk is that of the execution schedule.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["SNAP", "ETSY", "LYFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-01-01",
            end_date="2025-12-31",
        )

        toolkit.risk.get_trading_cost(order_value=10_000_000)
        ```

        Which returns:

        |      |     Order Shares |   Volume Share |   Permanent Impact |   Temporary Impact |   Cost |   Timing Risk |   Cost Value |
        |:-----|-----------------:|---------------:|-------------------:|-------------------:|-------:|--------------:|-------------:|
        | SNAP |      1.23916e+06 |         0.0238 |             0.0005 |             0.0004 | 0.0007 |        0.0167 |      6925.28 |
        | ETSY | 180375           |         0.0469 |             0.001  |             0.0007 | 0.0012 |        0.018  |     12265.5  |
        | LYFT | 516262           |         0.0335 |             0.0008 |             0.0006 | 0.001  |        0.0184 |      9699.18 |
        """
        check_option("method", method, ("almgren", "square_root"))
        market = self._get_order_market_data(
            order_value, window, with_shares=method == "almgren"
        )

        costs = market[["Order Shares"]].copy()
        costs["Volume Share"] = market["Order Shares"] / market["Average Daily Volume"]
        if method == "almgren":
            costs["Permanent Impact"], costs["Temporary Impact"], costs["Cost"] = (
                execution_model.get_almgren_market_impact(
                    market["Order Shares"],
                    market["Average Daily Volume"],
                    market["Daily Volatility"],
                    market["Shares Outstanding"],
                    horizon,
                )
            )
        else:
            costs["Impact"], costs["Cost"] = (
                execution_model.get_square_root_market_impact(
                    market["Order Shares"],
                    market["Average Daily Volume"],
                    market["Daily Volatility"],
                )
            )
        costs["Timing Risk"] = execution_model.get_timing_risk(
            market["Daily Volatility"], horizon
        )
        costs["Cost Value"] = costs["Cost"] * market["Order Shares"] * market["Price"]

        return apply_rounding(
            costs, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_execution_schedule(
        self,
        order_value: float | list[float] = 1_000_000,
        horizon: float = 5.0,
        intervals: int = 5,
        risk_aversion: float = 1e-6,
        output: Literal["schedule", "summary"] = "schedule",
        window: int = 63,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate how to spread a large order over several days with the model of Almgren and Chriss (2001): the part of
        the order to have left after each interval, so that the price impact and the risk of waiting are in balance.

        Trading an order at once costs the most price impact, and spreading it out leaves the rest of it exposed to the
        price in the meantime. For a given aversion to risk one schedule minimizes the expected cost plus the risk
        aversion times the variance of the cost. Without risk aversion that is an even pace; with it, more is traded at
        the start. It is the standard model behind execution algorithms that target the arrival price.

        The formula is as follows:

        - Holdings_k = X * S(T - k * tau) / S(T)
        - S(u) = exp(kappa * u) - exp(-kappa * u)
        - kappa = ln(1 + w + sqrt(w * (w + 2))) / tau
        - w = tau^2 * lambda * sigma^2 / (2 * eta_a)
        - eta_a = eta - gamma * tau / 2
        - Expected Cost = gamma * X^2 / 2 + eta_a / tau * sum(k=1..N, n_k^2)
        - Timing Risk = sigma * sqrt(tau * sum(k=1..N, Holdings_k^2))

        Where X is the order in shares, T the horizon in days, $$tau = T / N$$ the length of each of the N intervals,
        $$n_k$$ the shares traded in interval k, $$lambda$$ the risk aversion, $$sigma$$ the daily volatility of the price
        and $$gamma$$ and $$eta$$ the permanent and temporary impact per share.

        The two impacts come from the model of Almgren et al. (2005) for an even pace, see the trading cost. Its temporary
        impact is a power of the pace, whereas the schedule has a closed form for a linear one, so $$eta$$ is set to give
        the same cost at the even pace.

        Read the schedule as the fraction of the order still open at the end of each interval: 0.4 after day 1 means 60%
        is traded on the first day. In the summary, compare the Cost and the Timing Risk with those of the even pace: the
        schedule pays the difference in cost to lower the risk. The Half-Life is the time in which the position falls by a
        factor e without a deadline. When it is much longer than the horizon the schedule is close to even, and when it
        is much shorter the order is done well before the deadline.

        For more information about the method, see the following papers:

        - Almgren, R. and Chriss, N. (2001). "Optimal Execution of Portfolio Transactions." Journal of Risk, 3(2), 5-39.
        - Almgren, R., Thum, C., Hauptmann, E. and Li, H. (2005). "Direct Estimation of Equity Market Impact." Risk,
        18(7), 58-62.

        Also known as: Almgren-Chriss model, optimal execution, optimal liquidation, implementation shortfall algorithm,
        trading trajectory.

        Args:
            order_value (float | list[float], optional): The value of the order in the currency of the asset, buying
                or selling. One value for every asset or a list with one per asset. Defaults to 1,000,000.
            horizon (float, optional): The trading days the order must be done in. Defaults to 5.
            intervals (int, optional): The number of equal intervals the horizon is split into. At least 1. Defaults to
                5, one per day.
            risk_aversion (float, optional): The extra expected cost accepted to lower the variance of the cost by one,
                per unit of currency. 0 gives an even pace. Defaults to 0.000001, as in the example of the paper.
            output (str, optional): The result. Options are: "schedule" (the part of the order left after each interval),
                "summary" (the cost and risk of the schedule next to those of an even pace). Defaults to "schedule".
            window (int, optional): The number of trading days up to the end date the average volume and the
                volatility are measured over. At least 2. Defaults to 63, about three months.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The fraction of the order left by Day (rows) and asset (columns), or per asset the Cost, Timing
            Risk, Even Cost and Even Timing Risk as fractions of the order value and the Half-Life in days.

        Notes:
        - The risk aversion is per unit of currency, so the same value stands for a lower aversion in yen than in
        dollars, and a larger order trades relatively faster at the same risk aversion.
        - The linear impact overstates the cost of trading much faster than the even pace, where the power law it is
        fitted to is flatter.
        - The Timing Risk counts the shares left after each interval, as the paper does, so the risk within an interval
        is left out and it is lower than that of the trading cost. More intervals bring the two together.
        - The expected price does not drift: a view on the direction of the price is not part of the schedule.
        - The shares outstanding the impact needs are the Weighted Average Shares of the income statement, which funds
        and currencies do not have.
        - The benchmark is left out, as an index is not traded itself.
        - For your own estimates of the impact, use `execution_model.get_optimal_execution` and
        `execution_model.get_schedule_cost`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["SNAP", "ETSY", "LYFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-01-01",
            end_date="2025-12-31",
        )

        toolkit.risk.get_execution_schedule(order_value=10_000_000, risk_aversion=1e-7)
        ```

        Which returns:

        |   Day |   SNAP |   ETSY |   LYFT |
        |------:|-------:|-------:|-------:|
        |     0 | 1      | 1      | 1      |
        |     1 | 0.3804 | 0.4369 | 0.3993 |
        |     2 | 0.1444 | 0.19   | 0.159  |
        |     3 | 0.0539 | 0.0807 | 0.0622 |
        |     4 | 0.0179 | 0.0296 | 0.0214 |
        |     5 | 0      | 0      | 0      |
        """
        check_option("output", output, ("schedule", "summary"))
        validate_window("intervals", intervals)
        market = self._get_order_market_data(order_value, window, with_shares=True)
        market["Permanent Impact"], market["Temporary Impact"], _ = (
            execution_model.get_almgren_market_impact(
                market["Order Shares"],
                market["Average Daily Volume"],
                market["Daily Volatility"],
                market["Shares Outstanding"],
                horizon,
            )
        )

        interval = horizon / intervals
        days = pd.Index(np.linspace(0, horizon, intervals + 1), name="Day")
        schedules, summaries = {}, {}
        for ticker, row in market.iterrows():
            schedules[ticker] = pd.Series(np.nan, index=days)
            summaries[ticker] = dict.fromkeys(
                ("Cost", "Timing Risk", "Even Cost", "Even Timing Risk", "Half-Life"),
                np.nan,
            )
            # Without a volume, volatility or share count there is no impact to go by.
            if not (row["Permanent Impact"] > 0 and row["Temporary Impact"] > 0):
                continue

            order, price = row["Order Shares"], row["Price"]
            permanent_impact = row["Permanent Impact"] * price / order
            # The model charges the temporary impact net of half an interval of permanent
            # impact, which is added so that an even pace costs what the power law gives.
            impacts = {
                "price_volatility": row["Daily Volatility"] * price,
                "temporary_impact": row["Temporary Impact"] * price * horizon / order
                + permanent_impact * interval / 2,
                "permanent_impact": permanent_impact,
            }
            holdings, half_life = execution_model.get_optimal_execution(
                order,
                **impacts,
                risk_aversion=risk_aversion,
                horizon=horizon,
                intervals=intervals,
            )
            schedules[ticker] = holdings / order
            cost, risk = execution_model.get_schedule_cost(
                holdings, interval, **impacts
            )
            even_cost, even_risk = execution_model.get_schedule_cost(
                order * (1 - days.to_numpy() / horizon), interval, **impacts
            )
            summaries[ticker] = {
                "Cost": cost / (order * price),
                "Timing Risk": risk / (order * price),
                "Even Cost": even_cost / (order * price),
                "Even Timing Risk": even_risk / (order * price),
                "Half-Life": half_life,
            }

        result = (
            pd.DataFrame(schedules)
            if output == "schedule"
            else pd.DataFrame.from_dict(summaries, orient="index")
        )

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )
