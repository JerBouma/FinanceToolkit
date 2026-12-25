"""Overlap Module"""

__docformat__ = "google"

from typing import Literal

import pandas as pd

from financetoolkit.helpers import handle_portfolio
from financetoolkit.technicals.cycle import cycle_model
from financetoolkit.technicals.helpers import (
    calculate_per_ticker,
    report_missing_values,
)
from financetoolkit.technicals.overlap import overlap_model
from financetoolkit.technicals.volatility import volatility_model
from financetoolkit.utilities.dataframe_model import filter_shown_columns
from financetoolkit.utilities.error_model import (
    InvalidArgumentError,
    check_option,
    check_period,
    handle_errors,
)
from financetoolkit.utilities.sources_model import track_sources
from financetoolkit.utilities.statistics_model import (
    apply_rounding,
    calculate_growth,
    calculate_standardization,
    finalize_dataset,
)

# The examples' output tables are wider than the line length.
# ruff: noqa: E501

# The moving averages of get_moving_average besides the window-only ones of
# volatility_model.MOVING_AVERAGES, with their own default window (None for those without one).
# The others default to 14 periods.
MOVING_AVERAGE_WINDOWS = {
    "kaufman_adaptive": 10,
    "t3": 5,
    "arnaud_legoux": 9,
    "volume_weighted": 14,
    "mcginley": 14,
    "variable_index_dynamic": 12,
    "fractal_adaptive": 16,
    "holt_winters": None,
    "elastic_volume_weighted": 20,
    "volume_adjusted": 8,
    "super_smoother": 10,
    "hilbert_trendline": None,
}


@report_missing_values
@filter_shown_columns
@track_sources
class OverlapTechnicals:
    """
    Overlap indicators drawn over the price: the moving averages (the moving average, including the Kaufman adaptive
    moving average, Tillson T3, Arnaud Legoux moving average, volume weighted, elastic volume weighted and volume
    adjusted moving averages, McGinley Dynamic, variable index dynamic average, fractal adaptive moving average,
    Holt-Winters moving average, Ehlers' SuperSmoother filter and the Hilbert transform instantaneous trendline),
    Guppy's multiple moving averages, the Holt-Winters channel, the price transforms and midpoints, TRIX, VWAP, the
    parabolic SAR, the Gann HiLo Activator, the Zig Zag, pivot points, support and resistance levels and Fibonacci
    retracement levels.
    """

    @handle_errors
    def collect_overlap_indicators(
        self,
        period: str = "daily",
        window: int = 14,
        close_column: str = "Adj Close",
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Collect the overlap indicators of every ticker in one table: the moving averages, bands and levels drawn on
        the same scale as the prices.

        Overlap indicators are drawn on the price chart itself, in the same units as the price: moving averages that
        smooth it into a trend, bands and channels around it, trailing stops below or above it and levels where it
        may stall, such as pivot points and Fibonacci retracements. They show where the price stands relative to its
        trend and to the levels traders watch, and many other indicators are built on them.

        Data source:
        - FinancialModelingPrep, Stock Price and Volume Data (historical-price-eod/full):
          https://site.financialmodelingprep.com/developer/docs/stable/historical-price-eod-full
        - FinancialModelingPrep, Dividend Adjusted Price Chart (historical-price-eod/dividend-adjusted):
          https://site.financialmodelingprep.com/developer/docs/stable/historical-price-eod-dividend-adjusted
        - FinancialModelingPrep, Dividends Company (dividends):
          https://site.financialmodelingprep.com/developer/docs/stable/dividends-company
        - Yahoo Finance, historical prices (Ticker.history):
          https://ranaroussi.github.io/yfinance/reference/api/yfinance.Ticker.history.html

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            window (int, optional): The window size for calculating indicators.
                Defaults to 14.
            close_column (str, optional): The name of the column containing the close prices.
                Defaults to "Adj Close".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the indicator values.
                Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation.
                Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.Series or pd.DataFrame: Overlap-based indicators calculated based on the specified parameters.

        Notes:
        - The method calculates several overlap-based indicators for each asset in the Toolkit instance.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL", "MSFT"],
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.collect_overlap_indicators().xs("AAPL", level=1, axis="columns")
        ```

        Which returns:

        | Date       |   Simple Moving Average (SMA) |   Exponential Moving Average (EMA) |   Double Exponential Moving Average (DEMA) |   TRIX |   Triangular Moving Average |   Weighted Moving Average (WMA) |   Hull Moving Average (HMA) |   Triple Exponential Moving Average (TEMA) |   Zero Lag Exponential Moving Average (ZLEMA) |   Wilder's Smoothed Moving Average (RMA) |   Sine Weighted Moving Average (SINWMA) |   Fibonacci Weighted Moving Average (FWMA) |   Pascal's Weighted Moving Average (PWMA) |   Kaufman Adaptive Moving Average (KAMA) |   Tillson T3 Moving Average (T3) |   Arnaud Legoux Moving Average (ALMA) |   Volume Weighted Moving Average (VWMA) |   McGinley Dynamic |   Variable Index Dynamic Average (VIDYA) |   Fractal Adaptive Moving Average (FRAMA) |   Holt-Winters Moving Average (HWMA) |   Holt-Winters Channel Upper Band |   Holt-Winters Channel Lower Band |   Elastic Volume Weighted Moving Average (EVWMA) |   Volume Adjusted Moving Average (VAMA) |   Midpoint |   Midpoint Price |   Average Price |   Median Price |   Typical Price |   Weighted Close Price |   Volume Weighted Average Price (VWAP) |   Parabolic SAR |   Gann HiLo Activator |   Zig Zag |   Pivot Point |   Pivot Point Resistance 1 |   Pivot Point Support 1 |   Fibonacci Retracement 50.0% |   Fibonacci Retracement 61.8% |
        |:-----------|------------------------------:|-----------------------------------:|-------------------------------------------:|-------:|----------------------------:|--------------------------------:|----------------------------:|-------------------------------------------:|----------------------------------------------:|-----------------------------------------:|----------------------------------------:|-------------------------------------------:|------------------------------------------:|-----------------------------------------:|---------------------------------:|--------------------------------------:|----------------------------------------:|-------------------:|-----------------------------------------:|------------------------------------------:|-------------------------------------:|----------------------------------:|----------------------------------:|-------------------------------------------------:|----------------------------------------:|-----------:|-----------------:|----------------:|---------------:|----------------:|-----------------------:|---------------------------------------:|----------------:|----------------------:|----------:|--------------:|---------------------------:|------------------------:|------------------------------:|------------------------------:|
        | 2025-12-17 |                       277.781 |                            275.314 |                                    275.767 | 0.0016 |                     277.982 |                         276.128 |                     273.116 |                                    273.419 |                                       274.067 |                                  273.378 |                                 278.063 |                                    273.419 |                                   277.589 |                                  274.218 |                          279.323 |                               274.905 |                                 277.896 |            271.978 |                                  270.616 |                                   275.481 |                              276.12  |                           280.057 |                           272.184 |                                          273.073 |                                 277.765 |    278.046 |          279.158 |         272.712 |        272.949 |         272.265 |                271.923 |                                277.974 |         285.493 |               280.207 |   270.697 |       273.015 |                    275.185 |                 271.488 |                       279.158 |                       277.161 |
        | 2025-12-18 |                       277.308 |                            274.771 |                                    274.694 | 0.0014 |                     277.238 |                         275.257 |                     271.901 |                                    272.199 |                                       272.815 |                                  273.226 |                                 277.267 |                                    272.587 |                                   277.094 |                                  274.081 |                          279.146 |                               273.813 |                                 277.325 |            271.925 |                                  270.663 |                                   273.495 |                              274.766 |                           278.713 |                           270.819 |                                          272.916 |                                 277.208 |    278.046 |          276.821 |         270.652 |        269.352 |         269.983 |                270.298 |                                277.321 |         284.309 |               279.456 |   266.023 |       272.265 |                    273.833 |                 269.328 |                       276.821 |                       274.272 |
        | 2025-12-19 |                       276.636 |                            274.498 |                                    274.194 | 0.0012 |                     276.433 |                         274.645 |                     271.147 |                                    271.835 |                                       272.223 |                                  273.19  |                                 276.385 |                                    272.635 |                                   276.649 |                                  273.957 |                          278.852 |                               273.059 |                                 276.053 |            271.981 |                                  270.755 |                                   272.783 |                              273.865 |                           277.958 |                           269.773 |                                          272.876 |                                 276.066 |    278.046 |          276.821 |         271.634 |        271.305 |         271.776 |                272.012 |                                276.002 |         282.481 |               278.475 |   266.023 |       269.983 |                    273.942 |                 267.286 |                       276.821 |                       274.272 |
        | 2025-12-22 |                       275.553 |                            273.902 |                                    273.122 | 0.0009 |                     275.578 |                         273.764 |                     270.399 |                                    270.666 |                                       270.96  |                                  272.964 |                                 275.489 |                                    271.634 |                                   275.978 |                                  273.151 |                          278.443 |                               272.238 |                                 275.011 |            271.838 |                                  270.713 |                                   272.504 |                              272.454 |                           276.493 |                           268.414 |                                          272.723 |                                 275.059 |    276.596 |          276.821 |         271.111 |        271.25  |         270.843 |                270.64  |                                275.063 |         280.835 |               277.345 |   266.023 |       271.776 |                    274.59  |                 269.906 |                       276.821 |                       274.272 |
        | 2025-12-23 |                       274.714 |                            273.57  |                                    272.607 | 0.0007 |                     274.764 |                         273.212 |                     269.985 |                                    270.319 |                                       270.788 |                                  272.853 |                                 274.716 |                                    271.545 |                                   275.004 |                                  272.908 |                          277.949 |                               271.772 |                                 274.32  |            271.808 |                                  270.755 |                                   272.185 |                              271.5   |                           275.349 |                           267.651 |                                          272.665 |                                 274.38  |    274.877 |          274.882 |         270.373 |        270.089 |         270.531 |                270.752 |                                274.256 |         279.354 |               276.408 |   266.023 |       270.843 |                    272.115 |                 268.757 |                       274.882 |                       272.792 |
        | 2025-12-24 |                       274.223 |                            273.476 |                                    272.559 | 0.0006 |                     274.049 |                         272.965 |                     270.161 |                                    270.616 |                                       270.958 |                                  272.854 |                                 274.088 |                                    272.044 |                                   273.884 |                                  272.904 |                          277.412 |                               271.704 |                                 273.909 |            271.882 |                                  270.834 |                                   272.353 |                              270.973 |                           274.704 |                           267.242 |                                          272.67  |                                 273.974 |    273.921 |          273.094 |         272.496 |        272.864 |         272.863 |                272.862 |                                273.798 |         278.021 |               275.97  |   266.023 |       270.531 |                    272.438 |                 269.508 |                       273.094 |                       271.425 |
        | 2025-12-26 |                       273.84  |                            273.339 |                                    272.426 | 0.0004 |                     273.429 |                         272.729 |                     270.664 |                                    270.745 |                                       271.364 |                                  272.825 |                                 273.546 |                                    272.197 |                                   272.872 |                                  272.88  |                          276.858 |                               271.784 |                                 273.559 |            271.922 |                                  270.903 |                                   272.475 |                              270.423 |                           273.963 |                           266.884 |                                          272.663 |                                 273.628 |    273.921 |          272.6   |         272.996 |        273.163 |         272.926 |                272.807 |                                273.418 |         276.821 |               275.64  |   266.023 |       272.863 |                    274.47  |                 271.252 |                       272.6   |                       271.048 |
        | 2025-12-29 |                       273.546 |                            273.268 |                                    272.416 | 0.0003 |                     272.918 |                         272.591 |                     271.326 |                                    271.012 |                                       271.765 |                                  272.824 |                                 273.082 |                                    272.429 |                                   272.145 |                                  272.877 |                          276.31  |                               272.011 |                                 273.315 |            271.984 |                                  270.911 |                                   272.462 |                              270.03  |                           273.441 |                           266.62  |                                          272.668 |                                 273.386 |    273.921 |          272.6   |         272.341 |        272.406 |         272.541 |                272.608 |                                273.16  |         275.741 |               275.206 |   266.023 |       272.926 |                    273.939 |                 271.438 |                       272.6   |                       271.048 |
        | 2025-12-30 |                       273.255 |                            273.117 |                                    272.247 | 0.0002 |                     272.531 |                         272.403 |                     271.798 |                                    271.015 |                                       271.736 |                                  272.774 |                                 272.681 |                                    272.315 |                                   271.738 |                                  272.849 |                          275.78  |                               272.173 |                                 273.113 |            271.995 |                                  270.932 |                                   272.442 |                              269.554 |                           272.853 |                           266.256 |                                          272.648 |                                 273.181 |    273.921 |          272.6   |         272.115 |        272.232 |         272.198 |                272.182 |                                272.911 |         274.769 |               274.771 |   266.023 |       272.541 |                    273.677 |                 271.674 |                       272.6   |                       271.048 |
        | 2025-12-31 |                       272.762 |                            272.823 |                                    271.815 | 0.0001 |                     272.2   |                         272.091 |                     271.883 |                                    270.627 |                                       271.745 |                                  272.642 |                                 272.319 |                                    271.777 |                                   271.608 |                                  272.686 |                          275.262 |                               272.102 |                                 272.746 |            271.917 |                                  270.932 |                                   272.383 |                              268.893 |                           272.144 |                           265.643 |                                          272.568 |                                 272.8   |    273.672 |          272.6   |         271.641 |        271.768 |         271.484 |                271.342 |                                272.594 |         273.895 |               274.318 |   266.023 |       272.198 |                    273.062 |                 271.268 |                       272.6   |                       271.048 |
        """
        self._check_arguments(period, close_column, window=window)
        check_period(
            period, ["intraday", "daily", "weekly", "monthly", "quarterly", "yearly"]
        )
        if period == "intraday" and self._historical_data[period].empty:
            raise InvalidArgumentError(
                "Please define the 'intraday_period' parameter when initializing the Toolkit."
            )

        overlap_indicators: dict = {}

        overlap_indicators["Simple Moving Average (SMA)"] = self.get_moving_average(
            period=period, close_column=close_column, window=window
        )

        overlap_indicators["Exponential Moving Average (EMA)"] = (
            self.get_moving_average(
                period=period,
                close_column=close_column,
                window=window,
                method="exponential",
            )
        )

        overlap_indicators["Double Exponential Moving Average (DEMA)"] = (
            self.get_moving_average(
                period=period,
                close_column=close_column,
                window=window,
                method="double_exponential",
            )
        )

        overlap_indicators["TRIX"] = self.get_trix(
            period=period, close_column=close_column, window=window
        )

        overlap_indicators["Triangular Moving Average"] = self.get_moving_average(
            period=period,
            close_column=close_column,
            window=window,
            method="triangular",
        )

        overlap_indicators["Weighted Moving Average (WMA)"] = self.get_moving_average(
            period=period,
            close_column=close_column,
            window=window,
            method="weighted",
        )

        overlap_indicators["Hull Moving Average (HMA)"] = self.get_moving_average(
            period=period,
            close_column=close_column,
            window=window,
            method="hull",
        )

        overlap_indicators["Triple Exponential Moving Average (TEMA)"] = (
            self.get_moving_average(
                period=period,
                close_column=close_column,
                window=window,
                method="triple_exponential",
            )
        )

        overlap_indicators["Zero Lag Exponential Moving Average (ZLEMA)"] = (
            self.get_moving_average(
                period=period,
                close_column=close_column,
                window=window,
                method="zero_lag",
            )
        )

        overlap_indicators["Wilder's Smoothed Moving Average (RMA)"] = (
            self.get_moving_average(
                period=period,
                close_column=close_column,
                window=window,
                method="wilder",
            )
        )

        overlap_indicators["Sine Weighted Moving Average (SINWMA)"] = (
            self.get_moving_average(
                period=period,
                close_column=close_column,
                window=window,
                method="sine",
            )
        )

        overlap_indicators["Fibonacci Weighted Moving Average (FWMA)"] = (
            self.get_moving_average(
                period=period,
                close_column=close_column,
                window=window,
                method="fibonacci",
            )
        )

        overlap_indicators["Pascal's Weighted Moving Average (PWMA)"] = (
            self.get_moving_average(
                period=period,
                close_column=close_column,
                window=window,
                method="pascal",
            )
        )

        overlap_indicators["Kaufman Adaptive Moving Average (KAMA)"] = (
            self.get_moving_average(
                period=period,
                close_column=close_column,
                window=window,
                method="kaufman_adaptive",
            )
        )

        overlap_indicators["Tillson T3 Moving Average (T3)"] = self.get_moving_average(
            period=period, close_column=close_column, window=window, method="t3"
        )

        overlap_indicators["Arnaud Legoux Moving Average (ALMA)"] = (
            self.get_moving_average(
                period=period,
                close_column=close_column,
                window=window,
                method="arnaud_legoux",
            )
        )

        overlap_indicators["Volume Weighted Moving Average (VWMA)"] = (
            self.get_moving_average(
                period=period,
                close_column=close_column,
                window=window,
                method="volume_weighted",
            )
        )

        overlap_indicators["McGinley Dynamic"] = self.get_moving_average(
            period=period, close_column=close_column, window=window, method="mcginley"
        )

        overlap_indicators["Variable Index Dynamic Average (VIDYA)"] = (
            self.get_moving_average(
                period=period,
                close_column=close_column,
                window=window,
                method="variable_index_dynamic",
            )
        )

        # FRAMA splits its window in two halves, so an odd window is rounded down to an even one.
        overlap_indicators["Fractal Adaptive Moving Average (FRAMA)"] = (
            self.get_moving_average(
                period=period,
                close_column=close_column,
                window=max(window // 2 * 2, 2),
                method="fractal_adaptive",
            )
        )

        overlap_indicators["Holt-Winters Moving Average (HWMA)"] = (
            self.get_moving_average(
                period=period, close_column=close_column, method="holt_winters"
            )
        )

        holt_winters_channel = self.get_holt_winters_channel(
            period=period, close_column=close_column
        )

        overlap_indicators["Holt-Winters Channel Upper Band"] = holt_winters_channel[
            "Upper Band"
        ]
        overlap_indicators["Holt-Winters Channel Lower Band"] = holt_winters_channel[
            "Lower Band"
        ]

        overlap_indicators["Elastic Volume Weighted Moving Average (EVWMA)"] = (
            self.get_moving_average(
                period=period,
                close_column=close_column,
                window=window,
                method="elastic_volume_weighted",
            )
        )

        overlap_indicators["Volume Adjusted Moving Average (VAMA)"] = (
            self.get_moving_average(
                period=period,
                close_column=close_column,
                window=window,
                method="volume_adjusted",
            )
        )

        overlap_indicators["Midpoint"] = self.get_midpoint(
            period=period, close_column=close_column, window=window
        )

        overlap_indicators["Midpoint Price"] = self.get_midpoint(
            period=period, close_column=close_column, window=window, method="high_low"
        )

        for method, name in [
            ("average", "Average Price"),
            ("median", "Median Price"),
            ("typical", "Typical Price"),
            ("weighted_close", "Weighted Close Price"),
        ]:
            overlap_indicators[name] = self.get_price_transform(
                period=period, close_column=close_column, method=method
            )

        overlap_indicators["Volume Weighted Average Price (VWAP)"] = (
            self.get_volume_weighted_average_price(
                period=period, close_column=close_column, window=window
            )
        )

        overlap_indicators["Parabolic SAR"] = self.get_parabolic_sar(
            period=period, close_column=close_column
        )

        overlap_indicators["Gann HiLo Activator"] = self.get_gann_hilo_activator(
            period=period, close_column=close_column
        )["Gann HiLo Activator"]

        overlap_indicators["Zig Zag"] = self.get_zigzag(
            period=period, close_column=close_column
        )["Zig Zag"]

        pivot_points = self.get_pivot_points(period=period, close_column=close_column)

        overlap_indicators["Pivot Point"] = pivot_points["Pivot Point"]
        overlap_indicators["Pivot Point Resistance 1"] = pivot_points["Resistance 1"]
        overlap_indicators["Pivot Point Support 1"] = pivot_points["Support 1"]

        fibonacci_retracement_levels = self.get_fibonacci_retracement_levels(
            period=period, close_column=close_column, window=window
        )

        overlap_indicators["Fibonacci Retracement 50.0%"] = (
            fibonacci_retracement_levels["50.0%"]
        )
        overlap_indicators["Fibonacci Retracement 61.8%"] = (
            fibonacci_retracement_levels["61.8%"]
        )

        # The spreads of Guppy's groups; the averages themselves are EMAs of fixed windows,
        # available through get_guppy_multiple_moving_averages.
        guppy_multiple_moving_averages = self.get_guppy_multiple_moving_averages(
            period=period, close_column=close_column
        )
        for spread in ["Short Group Spread", "Long Group Spread", "Group Spread"]:
            overlap_indicators[f"GMMA {spread}"] = guppy_multiple_moving_averages[
                spread
            ]

        self._overlap_indicators = pd.concat(overlap_indicators, axis=1)

        self._overlap_indicators = apply_rounding(
            self._overlap_indicators,
            rounding if rounding is not None else self._rounding,
        ).loc[self._start_date : self._end_date]

        if growth:
            self._overlap_indicators_growth = calculate_growth(
                dataset=self._overlap_indicators,
                lag=lag,
                rounding=rounding if rounding is not None else self._rounding,
                axis="index",
            )

        if standardize:
            standardize_rounding = rounding if rounding is not None else self._rounding
            if growth:
                self._overlap_indicators_growth = calculate_standardization(
                    dataset=self._overlap_indicators_growth,
                    rounding=standardize_rounding,
                    axis="rows",
                )
            else:
                self._overlap_indicators = calculate_standardization(
                    dataset=self._overlap_indicators,
                    rounding=standardize_rounding,
                    axis="rows",
                )

        if len(self._tickers) == 1:
            return (
                self._overlap_indicators_growth.xs(
                    self._tickers[0], level=1, axis="columns"
                )
                if growth
                else self._overlap_indicators.xs(
                    self._tickers[0], level=1, axis="columns"
                )
            )

        return self._overlap_indicators_growth if growth else self._overlap_indicators

    @handle_portfolio
    @handle_errors
    def get_moving_average(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        window: int | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        method: Literal[
            "simple",
            "exponential",
            "double_exponential",
            "triple_exponential",
            "zero_lag",
            "wilder",
            "triangular",
            "weighted",
            "hull",
            "sine",
            "fibonacci",
            "pascal",
            "kaufman_adaptive",
            "t3",
            "arnaud_legoux",
            "volume_weighted",
            "mcginley",
            "variable_index_dynamic",
            "fractal_adaptive",
            "holt_winters",
            "elastic_volume_weighted",
            "volume_adjusted",
            "super_smoother",
            "hilbert_trendline",
        ] = "simple",
        short_window: int = 2,
        long_window: int = 30,
        volume_factor: float = 0.7,
        sigma: float = 6.0,
        offset: float = 0.85,
        constant: float = 1.0,
        cmo_window: int = 9,
        level_smoothing: float = 0.2,
        velocity_smoothing: float = 0.1,
        acceleration_smoothing: float = 0.1,
        poles: int = 2,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the Simple Moving Average (SMA): the average price over a window, which smooths the prices to show
        their trend.

        A moving average smooths the price by averaging it over the last n periods, so that the trend shows through
        the noise of single periods. The direction of the
        average shows the direction of the trend, the price above (below) it an uptrend (downtrend), and other
        indicators, from the MACD to the Bollinger Bands, are built on it. Every moving average trades smoothness
        against lag: the more periods it averages, the smoother it is and the later it turns after the price. The
        averages differ in how they weight the prices within the window and whether they adapt their speed to the
        market, each a different answer to that trade-off.

        The Simple Moving Average (SMA) is the plain average of the closing price over the last n periods: every price
        in the window weighs the same.

        The formula for the Simple Moving Average is as follows:

        - SMA = sum(i=0..n-1, Close(t-i)) / n

        Where Close(t-i) is the closing price i periods ago and n the number of periods. Because every price weighs
        the same, the SMA lags the price by about half its window and moves twice for one price: when it enters the
        window and when it drops out of it.

        A close above the Simple Moving Average means the price is above its average over the window, and a rising
        average means the prices of the window are climbing. Set a shorter SMA against a longer one: the shorter above
        the longer means the recent prices run above the older ones, the crossing that Murphy (1999) reads as a buy
        signal. The trap is a sideways market, where the price keeps crossing the average and the crossings give false
        signals.

        The Exponential Moving Average (EMA) weights the prices with exponentially decaying weights, so the latest
        price weighs the most and older prices fade without ever dropping out abruptly.

        The formula for the Exponential Moving Average first sets the smoothing factor $$alpha$$ from the number of
        periods n:

        - alpha = 2 / (n + 1)

        Each EMA then moves the EMA of the period before a fraction alpha of the way to the latest close:

        - EMA = alpha * Close + (1 - alpha) * EMA(t-1)

        Where EMA(t-1) is the EMA of the period before. The EMA follows the price more closely than an SMA of the
        same length and turns earlier, at the cost of more false turns in a sideways market.

        A rising Exponential Moving Average with the price above it is read as an uptrend, a falling one with the
        price below it as a downtrend. Compare it with a longer EMA: a shorter one above it means recent prices run
        above the older ones.

        The Double Exponential Moving Average (DEMA) of Patrick Mulloy (1994) reduces the lag of the EMA by
        subtracting the EMA of the EMA, which lags twice as much, from twice the EMA.

        The formula for the Double Exponential Moving Average starts from the EMA of the closing price over n periods
        and the EMA of that EMA over the same n periods:

        - EMA_1 = EMA(Close, n)
        - EMA_2 = EMA(EMA_1, n)

        Twice the first EMA minus the second removes most of the lag of the first:

        - DEMA = 2 * EMA_1 - EMA_2

        Where $$EMA(x, n)$$ is the exponential moving average of x over n periods, with $$alpha = 2 / (n + 1)$$. The DEMA
        is not a double smoothing: it stays close to the price and turns earlier than the EMA, but it overshoots the price
        after a sharp move.

        The DEMA sits closer to the price than the EMA of the same length, because the subtraction removes part of the
        EMA's lag, so its turns come earlier and so do the false ones. The trap is the overshoot after a sharp move,
        where the DEMA runs past the price before the trend has really turned. A rising DEMA with the price above it is
        read as an uptrend.

        The Triple Exponential Moving Average (TEMA) of Patrick Mulloy (1994) takes the lag reduction of the DEMA one
        step further with a third EMA.

        The formula for the Triple Exponential Moving Average applies the EMA over n periods three times in turn:

        - EMA_1 = EMA(Close, n)
        - EMA_2 = EMA(EMA_1, n)
        - EMA_3 = EMA(EMA_2, n)

        These combine so that the lag of the first EMA cancels out:

        - TEMA = 3 * EMA_1 - 3 * EMA_2 + EMA_3

        Where $$EMA(x, n)$$ is the exponential moving average of x over n periods, with $$alpha = 2 / (n + 1)$$. The TEMA
        follows the price even more closely than the DEMA and overshoots it further after a sharp move; it suits
        short-term signals rather than smoothing.

        The Triple Exponential Moving Average changes direction on small moves, so compare it with a slower average
        before acting. The price above a rising TEMA is read as an uptrend.

        The Zero Lag Exponential Moving Average (ZLEMA) of John Ehlers and Ric Way (2010) removes the lag of the EMA by
        feeding it the price extrapolated by the lag the EMA would otherwise have.

        The formula for the Zero Lag Exponential Moving Average first sets that lag from the number of periods n,
        rounded down to a whole period:

        - Lag = floor((n - 1) / 2)

        The EMA over n periods then runs on the close plus its change over that lag, which cancels the lag:

        - ZLEMA = EMA(2 * Close - Close(t-Lag), n)

        Where Close(t-Lag) is the close Lag periods ago and $$EMA(x, n)$$ the exponential moving average of x over n
        periods, with $$alpha = 2 / (n + 1)$$. The ZLEMA turns with the price, almost without lag, but the extrapolation
        makes it noisier than the EMA.

        Against the EMA of the same length, which lags by about half the window, the ZLEMA's turns come with the price,
        and so do its false turns. The extrapolation amplifies every change in the price, so a single large move can
        swing it hard, and its turns should be checked against the price before acting. A price above a rising ZLEMA is
        read as an uptrend.

        The Wilder Moving Average (RMA), also called Wilder's smoothing or the smoothed moving average, is the
        average J. Welles Wilder (1978) built his Relative Strength Index, Average True Range and Average Directional
        Index on: an EMA with a smoothing factor of $$1 / n$$ rather than $$2 / (n + 1)$$.

        The formula for the Wilder Moving Average is as follows:

        - RMA = RMA(t-1) + (Close - RMA(t-1)) / n

        Where RMA(t-1) is the average of the period before and n the number of periods. Each period moves the
        average $$1 / n$$ of the way to the close, so it reacts more slowly than an EMA of the same n: a Wilder's average
        of n periods equals an EMA of $$2 * n - 1$$ periods. Wilder used 14 periods.

        The Wilder Moving Average is the slowest of these averages for its length: its smoothing is that of an EMA of
        $$2 * n - 1$$ periods, so compare it with that EMA rather than with one of n periods. A rise in it means the
        price has been above it for a long stretch, and a turn in the price shows in it late.

        The Triangular Moving Average (TMA) is a simple moving average of a simple moving average, which gives the
        prices in the middle of the window the largest weight and the oldest and latest prices the smallest.

        The formula for the Triangular Moving Average is as follows:

        - TMA = SMA(SMA(Close, n_1), n_2)

        Where $$SMA(x, k)$$ is the simple moving average of x over k periods and $$n_1$$ and $$n_2$$ split the n periods
        of the window: both $$(n + 1) / 2$$ for an odd n, $$n / 2$$ and $$n / 2 + 1$$ for an even n. The weights rise and
        fall linearly, 1, 2, ..., 2, 1, so the TMA is also called the symmetric weighted moving average. It is smoother
        than an SMA of the same length, at the cost of more lag.

        The Triangular Moving Average is an SMA of an SMA, so a turn in it confirms a turn in the price rather than
        leading it, and it lags more than an SMA of the same length. Use it to see the underlying direction, while a
        shorter average is the better tool for timing. A price above a rising TMA is read as an uptrend.

        The Weighted Moving Average (WMA), also called the linearly weighted moving average, gives each price a weight
        that rises linearly from the oldest to the latest price of the window.

        The formula for the Weighted Moving Average is as follows:

        - WMA = sum(i=1..n, i * Close_i) / sum(i=1..n, i)

        Where $$Close_i$$ is the i-th closing price of the window of n periods, from $$i = 1$$ for the oldest to $$i = n$$
        for the latest. The latest price weighs n times as much as the oldest, so the WMA follows the price more closely
        than the SMA of the same length, and unlike the EMA it forgets a price completely once it leaves the window.

        A Weighted Moving Average above the SMA of the same length means the latest prices are the higher ones. The
        price above a rising WMA is read as an uptrend.

        The Hull Moving Average (HMA) of Alan Hull (2005) combines weighted moving averages of different lengths to
        remove almost all lag while staying smooth.

        The formula for the Hull Moving Average first takes twice the WMA over half the window minus the WMA over the
        whole window of n periods, which extrapolates the price as the DEMA does:

        - Raw HMA = 2 * WMA(Close, floor(n / 2)) - WMA(Close, n)

        A WMA over the square root of n periods then smooths that line:

        - HMA = WMA(Raw HMA, floor(sqrt(n)))

        Where $$WMA(x, k)$$ is the weighted moving average of x over k periods. Like the DEMA it overshoots the
        price after a sharp move.

        The Hull Moving Average's small lag makes its turns come close to those of the price, and a turn of the HMA
        itself is the signal that Hull (2005) describes. The overshoot after a sharp move can produce a false turn, so
        check the price before acting on one, and set its turns against the EMA of the same length, which turns later.

        The Sine Weighted Moving Average (SINWMA) weights the prices of the window with the first half of a sine wave,
        so the prices in the middle of the window weigh the most.

        The formula for the Sine Weighted Moving Average first sets the weight $$w_i$$ of the i-th price of the window of
        n periods, from $$i = 1$$ for the oldest to $$i = n$$ for the latest, on the sine wave:

        - w_i = sin(i * pi / (n + 1))

        The average weights each closing price $$Close_i$$ with its own weight:

        - SINWMA = sum(i=1..n, w_i * Close_i) / sum(i=1..n, w_i)

        Its weights rise and fall smoothly instead of linearly, so it is a smoother version of the Triangular Moving
        Average, with a similar lag of about half the window.

        The Sine Weighted Moving Average puts its weight in the middle of the window, so it lags by about half the
        window, as the Triangular Moving Average does, and its turns come after those of the price. Compare it with the
        Triangular Moving Average of the same length, since the two differ only in the shape of their weights.

        The Fibonacci Weighted Moving Average (FWMA) weights the prices of the window with the Fibonacci numbers, which
        grow by about 1.618 a period, so the latest prices weigh by far the most.

        The formula for the Fibonacci Weighted Moving Average is as follows:

        - FWMA = sum(i=1..n, F_i * Close_i) / sum(i=1..n, F_i)

        Where $$Close_i$$ is the i-th closing price of the window of n periods, from $$i = 1$$ for the oldest to $$i = n$$
        for the latest, and $$F_i$$ the i-th Fibonacci number: 1, 1, 2, 3, 5, 8, and so on. Since the weights grow
        geometrically, it behaves much like an EMA, with the latest few prices making up most of the average.

        The direction of the Fibonacci Weighted Moving Average is set by the last few periods, since the latest prices
        carry most of its weight, so one large move can turn it quickly. Compare it with an EMA of a similar speed,
        which weights the recent prices in the same way. A rising average with the price above it is read as an uptrend.

        The Pascal Weighted Moving Average (PWMA) weights the prices of the window with a row of Pascal's triangle,
        the binomial coefficients, which form a bell curve that peaks in the middle of the window.

        The formula for the Pascal Weighted Moving Average is as follows:

        - PWMA = sum(i=0..n-1, B_i * Close_i) / sum(i=0..n-1, B_i)

        Where $$Close_i$$ is the i-th closing price of the window of n periods, from $$i = 0$$ for the oldest to
        $$i = n - 1$$ for the latest, and $$B_i$$ the binomial coefficient "$$n - 1$$ choose i", the i-th number of row
        $$n - 1$$ of Pascal's triangle. The bell-shaped weights make it the smoothest of the symmetric averages, with the
        lag of half the window, and close to a Gaussian smoothing for a long window.

        The Pascal Weighted Moving Average puts the most weight on the middle of the window, so it lags by about half
        the window and confirms a turn of the price late. Its smoothness is what it gives up for that lag, so compare it
        with a shorter average when the timing of turns matters.

        The Kaufman Adaptive Moving Average (KAMA) of Perry Kaufman changes its speed with the efficiency of the price
        move: it follows the price closely in a clean trend and barely moves in a choppy, sideways market.

        The formula for the Kaufman Adaptive Moving Average starts from the Efficiency Ratio ER: the net change of the
        close over the last n periods divided by the sum of the absolute changes from period to period over those
        periods, the path the price took:

        - Change = abs(Close - Close(t-n))
        - Volatility = sum(i=0..n-1, abs(Close_{t-i} - Close_{t-i-1}))
        - ER = Change / Volatility

        The ER sets the smoothing constant SC between that of a fast EMA of f periods and that of a slow EMA of s
        periods, squared to slow it down further in a choppy market:

        - Fast SC = 2 / (f + 1)
        - Slow SC = 2 / (s + 1)
        - SC = (ER * (Fast SC - Slow SC) + Slow SC)^2

        Each KAMA then moves the KAMA of the period before the fraction SC of the way to the latest close:

        - KAMA = KAMA(t-1) + SC * (Close - KAMA(t-1))

        Where $$Close_{t-i}$$ is the close i periods ago. The ER runs from 0, a price that went nowhere, to 1, a
        price that moved in a straight line. Kaufman's settings are $$n = 10$$, $$f = 2$$ and $$s = 30$$.

        A rising Kaufman Adaptive Moving Average is read as an uptrend and a falling one as a downtrend, while a
        flat one means a market without direction. A turn of the KAMA is the signal; check that the price confirms
        it.

        The Tillson T3 Moving Average (T3) of Tim Tillson (1998) applies a generalized DEMA three times, for an average
        that is both smooth and quick.

        The formula for the Tillson T3 Moving Average applies the EMA over n periods six times in turn, $$E_1$$ to
        $$E_6$$, each to the one before, starting from the close:

        - E_1 = EMA(Close, n)
        - E_k = EMA(E_{k-1}, n)

        The volume factor a, between 0 and 1, sets how much of the lag reduction of the DEMA each step takes, and
        gives the weights of the last four EMAs:

        - c_1 = -a^3
        - c_2 = 3 * a^2 + 3 * a^3
        - c_3 = -6 * a^2 - 3 * a - 3 * a^3
        - c_4 = 1 + 3 * a + a^3 + 3 * a^2

        The T3 is the weighted sum of those EMAs:

        - T_3 = c_1 * E_6 + c_2 * E_5 + c_3 * E_4 + c_4 * E_3

        Where $$EMA(x, n)$$ is the exponential moving average of x over n periods, with $$alpha = 2 / (n + 1)$$, and k
        runs from 2 to 6. A volume factor of 0 makes it the EMA applied three times, 1 the DEMA applied three times;
        Tillson uses 0.7. The T3 is smoother than the DEMA and TEMA and overshoots the price less after a sharp move.

        The volume factor sets the trade-off of the Tillson T3 Moving Average: a higher factor gives quicker turns and
        more overshoot, a lower one a calmer line that lags more. The factor is a setting rather than a fitted value, so
        compare T3 averages only at the same factor and period. A price above a rising T3 is read as an uptrend.

        The Arnaud Legoux Moving Average (ALMA) of Arnaud Legoux and Dimitris Kouzis-Loukas (2009) weights the prices of
        the window with a Gaussian curve whose peak can be moved towards the latest price, which balances smoothness
        against lag.

        The formula for the Arnaud Legoux Moving Average first places the peak m of the curve at a fraction o of the
        window of n periods, rounded down to a whole period, and sets the width s of the curve so that $$sigma$$ widths
        fit in the window:

        - m = floor(o * (n - 1))
        - s = n / sigma

        Each price of the window gets the weight $$w_i$$ of the Gaussian curve at its position, and the average weights
        each closing price $$Close_i$$ with it:

        - w_i = exp(-(i - m)^2 / (2 * s^2))
        - ALMA = sum(i=0..n-1, w_i * Close_i) / sum(i=0..n-1, w_i)

        Where i runs from 0 for the oldest to $$n - 1$$ for the latest price. An offset o close to 1 puts the weight on
        the latest prices and makes the ALMA quick; close to 0, it puts it on the oldest and makes the ALMA smooth. A
        larger $$sigma$$ narrows the curve. The authors' settings are $$n = 9$$, $$o = 0.85$$ and $$sigma = 6$$.

        The offset places the peak of the Arnaud Legoux weights in the window: an offset near 1 makes the average quick
        and one near 0 makes it smooth. Because the offset and sigma are settings, compare averages only with the same
        ones, and read a price above a rising ALMA as an uptrend.

        The Volume Weighted Moving Average (VWMA) weights each close with the volume traded in its period, so the
        prices at which most shares changed hands count the most.

        The formula for the Volume Weighted Moving Average is as follows:

        - VWMA = sum(i=0..n-1, Close(t-i) * Volume(t-i)) / sum(i=0..n-1, Volume(t-i))

        Where Close(t-i) and Volume(t-i) are the close and the volume i periods ago and n the number of periods.

        A Volume Weighted Moving Average above the SMA of the same length means the higher closes of the window came
        with the heavier volume, below it the lower closes. The price above or below the VWMA is read as the
        direction of the trend.

        The McGinley Dynamic (MD) of John McGinley (1997) is a moving average that adjusts its speed to the market: it
        speeds up when the price falls away below it and slows down when the price rises above it, so it hugs the
        price without the whipsaws of a fast average.

        The formula for the McGinley Dynamic is as follows:

        - MD = MD(t-1) + (Close - MD(t-1)) / (k * n * (Close / MD(t-1))^4)

        Where MD(t-1) is the Dynamic of the period before, n the number of periods and k a constant that scales the
        speed. The fourth power of the ratio of the close to the Dynamic makes it move faster as the price moves
        away from it, more so downwards than upwards. McGinley suggested $$k = 0.6$$ to follow the price more closely.

        The McGinley Dynamic slows down when the price moves above it and speeds up when the price falls below it, so it
        follows falls more closely than rises. Read it against the price itself rather than as a crossover of two
        averages, since it has one speed setting and no second length to cross. A price above a rising Dynamic is read
        as an uptrend.

        The Variable Index Dynamic Average (VIDYA) of Tushar Chande (1992) is an EMA whose smoothing factor grows with
        the strength of the price move, measured by the absolute Chande Momentum Oscillator.

        The formula for the Variable Index Dynamic Average starts from the sums of the gains and of the losses of the
        close from period to period over the last m periods, which give the absolute Chande Momentum Oscillator CMO,
        between 0 and 1:

        - Gains = sum(i=0..m-1, max(Close_{t-i} - Close_{t-i-1}, 0))
        - Losses = sum(i=0..m-1, max(Close_{t-i-1} - Close_{t-i}, 0))
        - Absolute CMO = abs(Gains - Losses) / (Gains + Losses)

        The VIDYA is an EMA of n periods whose smoothing factor $$alpha$$ is scaled by that oscillator:

        - alpha = 2 / (n + 1)
        - VIDYA = alpha * Absolute CMO * Close + (1 - alpha * Absolute CMO) * VIDYA(t-1)

        Where $$Close_{t-i}$$ is the close i periods ago and VIDYA(t-1) the average of the period before. In a strong
        trend, where the price moves mostly one way, the CMO is close to 1 and the VIDYA follows the price like an EMA;
        in a sideways market the CMO is close to 0 and the VIDYA barely moves.

        A rising Variable Index Dynamic Average is read as an uptrend and a falling one as a downtrend, and a flat
        one as a sideways market. Compare it with the price: a long flat stretch means the momentum behind the moves
        is weak.

        The Fractal Adaptive Moving Average (FRAMA) of John Ehlers (2005) adapts its speed to the fractal dimension of
        the price: quick when the price trends, slow when it moves back and forth.

        The formula for the Fractal Adaptive Moving Average works on the median price, the middle of each period's
        high and low:

        - Median Price = (High + Low) / 2

        It measures the range of the price over the latest half of the window of n periods ($$N_1$$), the half before
        ($$N_2$$) and the whole window ($$N_3$$), each per period, with $$max(x, k)$$ and $$min(x, k)$$ the highest and
        lowest value of x over the last k periods and $$h = n / 2$$:

        - N_1 = (Max(High, h) - Min(Low, h)) / h
        - N_2 = N_1(t-h)
        - N_3 = (Max(High, n) - Min(Low, n)) / n

        Comparing the ranges of the halves with that of the whole window gives the fractal dimension D, which sets the
        smoothing factor alpha:

        - D = (log(N_1 + N_2) - log(N_3)) / log(2)
        - alpha = exp(-4.6 * (D - 1))

        The FRAMA is an EMA of the median price with that smoothing factor:

        - FRAMA = alpha * Median Price + (1 - alpha) * FRAMA(t-1)

        Where FRAMA(t-1) is the average of the period before. The dimension runs from 1, a price that moves in a
        straight line, to 2, a price that fills the plane as it moves back and forth, and $$alpha$$ from 1 to 0.01 with it
        (Ehlers, 2005): the FRAMA follows a trend closely and flattens in a sideways market.

        The fractal dimension sets the speed of the Fractal Adaptive Moving Average: a trend gives a dimension near 1
        and a quick average, a sideways market one near 2 and a slow average, so it reacts most to a move when the price
        is trending. A flat FRAMA means the price moves back and forth without direction, and a rising one with the
        price above it a trend.

        The Holt-Winters Moving Average (HWMA) applies the exponential smoothing of Holt (1957) and Winters (1960),
        which smooths the level and the trend of a series separately, to the price, with the acceleration of the price
        as a third part, and adds the three up into a forecast of the next price.

        The formula for the Holt-Winters Moving Average smooths the level F towards the close, with the smoothing
        factor $$alpha$$, starting from the level the velocity V and acceleration A of the period before project:

        - F = (1 - alpha) * (F(t-1) + V(t-1) + 0.5 * A(t-1)) + alpha * Close

        It smooths the velocity V towards the change of the level, with the smoothing factor $$beta$$, and the
        acceleration A towards the change of the velocity, with the smoothing factor gamma:

        - V = (1 - beta) * (V(t-1) + A(t-1)) + beta * (F - F(t-1))
        - A = (1 - gamma) * A(t-1) + gamma * (V - V(t-1))

        The average is the level projected one step ahead:

        - HWMA = F + V + 0.5 * A

        Where $$alpha$$, $$beta$$ and $$gamma$$ lie between 0 and 1; larger values make each part follow the price more
        closely. Because it projects the trend forward, the HWMA has little lag in a steady trend, but it overshoots the
        price when the trend turns.

        The direction of the Holt-Winters Moving Average is read as the trend, and a price well above it as the trend
        speeding up. Because it is the level projected one step ahead, it sits a little below the price in an uptrend
        and a little above it in a downtrend. Its three smoothing factors set how far the forecast leads the price, so
        compare averages only at the same factors.

        The Elastic Volume Weighted Moving Average (EVWMA) of Christian Fries (2001) moves the average towards each
        close by the share of the volume that traded in that period, so a period of heavy trading moves it much more
        than a quiet one.

        The formula for the Elastic Volume Weighted Moving Average first sums the volume over the last n periods:

        - Volume Sum = sum(i=0..n-1, Volume(t-i))

        Each period then moves the average of the period before towards the close by that period's share of the
        volume sum:

        - EVWMA = ((Volume Sum - Volume) * EVWMA(t-1) + Volume * Close) / Volume Sum

        Where Volume(t-i) is the volume i periods ago and EVWMA(t-1) the average of the period before. Fries divides
        by the number of shares outstanding instead, which makes the average an estimate of the price the holders of
        those shares paid on average; the volume over n periods stands in for it. The EVWMA does not move in a period
        without volume, however far the price moves.

        A price above the Elastic Volume Weighted Moving Average means the price is above the volume weighted average of
        the recent closes, and below it the opposite. The average moves only in periods with volume, and a heavy period
        moves it much more than a quiet one, so a flat stretch means little volume relative to the window rather than a
        stable price.

        The Volume Adjusted Moving Average (VAMA) weights each close with its traded value relative to the average
        volume, so the closes of the busiest periods count the most.

        The formula for the Volume Adjusted Moving Average first gives each period a weight: its close times its volume
        relative to the simple moving average of the volume over n periods:

        - Weight = Close * Volume / SMA(Volume, n)

        The average weights each close of the last n periods with its weight:

        - VAMA = sum(i=0..n-1, Weight(t-i) * Close(t-i)) / sum(i=0..n-1, Weight(t-i))

        Where Close(t-i) and Weight(t-i) are the close and the weight i periods ago. Like the VWMA, it leans towards
        the prices at which most trading took place, and since the weight includes the close, also somewhat towards
        the higher prices of the window.

        The Volume Adjusted Moving Average leans towards the higher prices of the window as well as the busy ones, since
        its weight is the volume times the close. Compare it with the Volume Weighted Moving Average of the same length,
        which weights by volume alone. A rising VAMA with the price above it is read as an uptrend.

        The Volume Adjusted Moving Average includes the price in its weights, so it sits above an SMA of the same
        length even when the volume is flat; compare it with the Volume Weighted Moving Average, which weights by
        volume alone. The price above a rising VAMA is read as an uptrend.

        The SuperSmoother of John Ehlers is a low-pass filter that removes the cycles shorter than its critical period
        n with far less lag than a moving average of the same length.

        The formula for the SuperSmoother, in its two-pole form (Ehlers, 2013), first sets its coefficients $$a_2$$ and
        $$b_2$$ from the critical period n:

        - a_2 = exp(-sqrt(2) * pi / n)
        - b_2 = 2 * a_2 * cos(sqrt(2) * 180 / n)

        The filter then averages the last two prices and adds its own last two values:

        - Two Pole Filter = (1 - b_2 + a_2^2) * (Price + Price(t-1)) / 2 + b_2 * Two Pole Filter(t-1) - a_2^2 * Two
          Pole Filter(t-2)

        In its three-pole form (Ehlers, 2004), the SuperSmoother sets its coefficients $$a_3$$ and $$b_3$$ from the same
        critical period n:

        - a_3 = exp(-pi / n)
        - b_3 = 2 * a_3 * cos(sqrt(3) * 180 / n)

        The filter then adds its own last three values to the price:

        - Three Pole Filter = (1 - b_3 + b_3 * a_3^2 - a_3^4) * Price + (b_3 + a_3^2) * Three Pole Filter(t-1) -
          (a_3^2 + b_3 * a_3^2) * Three Pole Filter(t-2) + a_3^4 * Three Pole Filter(t-3)

        Where Price is the close and Price(t-1) the close of the period before. Averaging the last two prices removes
        the two-period cycle completely; the three-pole filter is smoother at the cost of more lag. The SuperSmoother
        shows the trend and the longer cycles, and Ehlers uses it as the smoothing step of most of his later
        indicators. Angles are in degrees.

        A rising SuperSmoother is read as an uptrend or the rising half of a cycle and a falling one the opposite.
        Compare it with the price: the distance between the two is mostly the short swings the filter removes.

        The Hilbert Transform Instantaneous Trendline of John Ehlers (2001) averages the price over its dominant cycle,
        measured with the Hilbert transform, so that the average removes exactly that cycle and leaves the trend.

        The formula for the Hilbert Transform Instantaneous Trendline first smooths the price with a four-period
        weighted moving average:

        - Smooth = (4 * Price + 3 * Price(t-1) + 2 * Price(t-2) + Price(t-3)) / 10

        It splits the smoothed price into an in-phase component $$I_1$$ and a quadrature component $$Q_1$$, a quarter
        cycle apart, with the Hilbert transform H, whose bandwidth follows the Period of the period before:

        - H(x) = (0.0962 * x + 0.5769 * x(t-2) - 0.5769 * x(t-4) - 0.0962 * x(t-6)) * (0.075 * Period(t-1) + 0.54)
        - Detrender = H(Smooth)
        - Q_1 = H(Detrender)
        - I_1 = Detrender(t-3)

        It advances both by a quarter cycle and smooths them against noise:

        - I_2 = 0.2 * (I_1 - H(Q_1)) + 0.8 * I_2(t-1)
        - Q_2 = 0.2 * (Q_1 + H(I_1)) + 0.8 * Q_2(t-1)

        The homodyne discriminator multiplies each by the value of the period before, which measures how far the
        phase turned in one period:

        - Re = 0.2 * (I_2 * I_2(t-1) + Q_2 * Q_2(t-1)) + 0.8 * Re(t-1)
        - Im = 0.2 * (I_2 * Q_2(t-1) - Q_2 * I_2(t-1)) + 0.8 * Im(t-1)

        A full cycle of 360 degrees divided by that turn is the period, which is limited to between 0.67 and 1.5 times
        the period before and to between 6 and 50 periods, then smoothed twice into the Dominant Cycle Period:

        - Raw Period = 360 / arctan(Im / Re)
        - Limited Period = max(min(Raw Period, 1.5 * Period(t-1)), 0.67 * Period(t-1))
        - Bounded Period = min(max(Limited Period, 6), 50)
        - Period = 0.2 * Bounded Period + 0.8 * Period(t-1)
        - Dominant Cycle Period = 0.33 * Period + 0.67 * Dominant Cycle Period(t-1)

        The trendline is the simple average of the price over that cycle, rounded to the nearest whole number of
        periods N, smoothed with the same four-period weighted moving average:

        - N = floor(Dominant Cycle Period + 0.5)
        - Average = sum(i=0..N-1, Price(t-i)) / N
        - Trendline = (4 * Average + 3 * Average(t-1) + 2 * Average(t-2) + Average(t-3)) / 10

        Where Price is the close and $$x(t-k)$$ the value of x k periods ago. Because it averages over exactly one
        cycle, the trendline follows the trend without the swings of the cycle. Angles are in degrees.

        The price is compared with the Hilbert Transform Instantaneous Trendline to tell a trend from a cycle: the
        further the price stays from it, the more the market trends, while crossings back and forth are read as a
        cycle (Ehlers, 2001).

        For more information, see the following sources:

        - Simple Moving Average, Exponential Moving Average, Weighted Moving Average: Murphy, J.J. (1999). "Technical
        Analysis of the Financial Markets." New York Institute of Finance.
        - Simple Moving Average, Exponential Moving Average, Triangular Moving Average, Weighted Moving Average:
        Achelis, S.B. (2000). "Technical Analysis from A to Z." 2nd edition, McGraw-Hill.
        - Double Exponential Moving Average: Mulloy, P.G. (1994). "Smoothing Data with Faster Moving Averages."
        Technical Analysis of Stocks & Commodities, 12(1).
        - Triple Exponential Moving Average: Mulloy, P.G. (1994). "Smoothing Data with Less Lag." Technical Analysis
        of Stocks & Commodities, 12(2).
        - Zero Lag Exponential Moving Average: Ehlers, J.F. & Way, R. (2010). "Zero Lag (Well, Almost)." Technical
        Analysis of Stocks & Commodities, November 2010.
        - Wilder Moving Average: Wilder, J.W. Jr. (1978). "New Concepts in Technical Trading Systems." Trend
        Research.
        - Hull Moving Average: Hull, A. (2005). "Hull Moving Average."
        - Sine Weighted Moving Average: Everget (2018). "Sine Weighted Moving Average." TradingView script.
        - Kaufman Adaptive Moving Average: Kaufman, P.J. (1998). "Trading Systems and Methods." 3rd ed. Wiley.
        - Tillson T3 Moving Average: Tillson, T. (1998). "Smoothing Techniques for More Accurate Signals." Technical
        Analysis of Stocks & Commodities, 16(1).
        - Arnaud Legoux Moving Average: Legoux, A. & Kouzis-Loukas, D. (2009). "ALMA: Arnaud Legoux Moving Average."
        arnaudlegoux.com.
        - Volume Weighted Moving Average: Dormeier, B.P. (2011). "Investing with Volume Analysis." FT Press.
        - McGinley Dynamic: McGinley, J.R. (1997). "The McGinley Dynamic." Journal of Technical Analysis (Market
        Technicians Association).
        - Variable Index Dynamic Average: Chande, T.S. (1992). "Adapting Moving Averages to Market Volatility."
        Technical Analysis of Stocks & Commodities, 10(3).
        - Variable Index Dynamic Average: Chande, T.S. & Kroll, S. (1994). "The New Technical Trader." Wiley.
        - Fractal Adaptive Moving Average: Ehlers, J.F. (2005). "Fractal Adaptive Moving Averages." Technical Analysis
        of Stocks & Commodities, 23(10), 81-82.
        - Holt-Winters Moving Average: Holt, C.C. (1957). "Forecasting Seasonals and Trends by Exponentially Weighted
        Moving Averages." ONR Memorandum 52, Carnegie Institute of Technology (reprinted in the International Journal
        of Forecasting, 20(1), 2004).
        - Holt-Winters Moving Average: Winters, P.R. (1960). "Forecasting Sales by Exponentially Weighted Moving
        Averages." Management Science, 6(3), 324-342.
        - Holt-Winters Moving Average: MQL5 Code Base: HWMA (https://www.mql5.com/en/code/20856).
        - Elastic Volume Weighted Moving Average: Fries, C.P. (2001). "Elastic Moving Averages." Technical Analysis of
        Stocks & Commodities, 19(6), 52-56 (https://www.christian-fries.de/evwma/).
        - Volume Adjusted Moving Average: Arms, R.W. Jr. (1983). "Volume Cycles in the Stock Market: Market Timing
        Through Equivolume Charting." Dow Jones-Irwin, on adjusting prices for the volume traded.
        - Hilbert Transform Instantaneous Trendline: Ehlers, J.F. (2001). "Rocket Science for Traders: Digital Signal
        Processing Applications." John Wiley & Sons.
        - SuperSmoother: Ehlers, J.F. (2004). "Cybernetic Analysis for Stocks and Futures." John Wiley & Sons.
        - SuperSmoother: Ehlers, J.F. (2013). "Cycle Analytics for Traders: Advanced Technical Trading Concepts." John
        Wiley & Sons.
        - SuperSmoother: Ehlers, J.F. (2014). "Predictive And Successful Indicators." Technical Analysis of Stocks &
        Commodities, 32(1), 16-25.

        Referenced against:
        - TA-Lib, SMA (Simple Moving Average): https://ta-lib.org/functions/sma.html
        - TA-Lib, EMA (Exponential Moving Average): https://ta-lib.org/functions/ema.html
        - TA-Lib, DEMA (Double Exponential Moving Average): https://ta-lib.org/functions/dema.html
        - TA-Lib, TEMA (Triple Exponential Moving Average): https://ta-lib.org/functions/tema.html
        - TA-Lib, ZLEMA (Zero Lag Exponential Moving Average): https://ta-lib.org/functions/zlema.html
        - TA-Lib, TRIMA (Triangular Moving Average): https://ta-lib.org/functions/trima.html
        - pandas-ta-classic, swma (Triangular Moving Average): https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/overlap/swma.py#L18
        - TA-Lib, WMA (Weighted Moving Average): https://ta-lib.org/functions/wma.html
        - TA-Lib, HMA (Hull Moving Average): https://ta-lib.org/functions/hma.html
        - TA-Lib, KAMA (Kaufman Adaptive Moving Average): https://ta-lib.org/functions/kama.html
        - TA-Lib, T3 (Tillson T3 Moving Average): https://ta-lib.org/functions/t3.html
        - pandas-ta-classic, t3 (Tillson T3 Moving Average): https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/overlap/t3.py#L14
        - TA-Lib, ALMA (Arnaud Legoux Moving Average): https://ta-lib.org/functions/alma.html
        - pandas-ta-classic, alma (Arnaud Legoux Moving Average): https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/overlap/alma.py#L12
        - TA-Lib, VWMA (Volume Weighted Moving Average): https://ta-lib.org/functions/vwma.html
        - pandas-ta-classic, vwma (Volume Weighted Moving Average): https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/overlap/vwma.py#L13
        - TA-Lib, MCGD (McGinley Dynamic): https://ta-lib.org/functions/mcgd.html
        - pandas-ta-classic, mcgd (McGinley Dynamic): https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/overlap/mcgd.py#L28
        - TA-Lib, VIDYA (Variable Index Dynamic Average): https://ta-lib.org/functions/vidya.html
        - pandas-ta-classic, vidya (Variable Index Dynamic Average): https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/overlap/vidya.py#L27
        - TA-Lib, FRAMA (Fractal Adaptive Moving Average): https://ta-lib.org/functions/frama.html
        - finta, FRAMA (Fractal Adaptive Moving Average): https://github.com/peerchemist/finta/blob/1.3/finta/finta.py#L463
        - pandas-ta-classic, sinwma (Sine Weighted Moving Average): https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/overlap/sinwma.py#L12
        - pandas-ta-classic, fwma (Fibonacci Weighted Moving Average): https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/overlap/fwma.py#L17
        - pandas-ta-classic, pwma (Pascal Weighted Moving Average): https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/overlap/pwma.py#L17
        - pandas-ta-classic, hwma (Holt-Winters Moving Average): https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/overlap/hwma.py#L31
        - finta, EVWMA (Elastic Volume Weighted Moving Average): https://github.com/peerchemist/finta/blob/1.3/finta/finta.py#L381
        - finta, VAMA (Volume Adjusted Moving Average): https://github.com/peerchemist/finta/blob/1.3/finta/finta.py#L226
        - pandas-ta-classic, ssf (SuperSmoother): https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/overlap/ssf.py#L28
        - TA-Lib, HT_TRENDLINE (Hilbert Transform Instantaneous Trendline): https://ta-lib.org/functions/ht_trendline.html
        - pandas-ta-classic, ht_trendline (Hilbert Transform Instantaneous Trendline): https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/overlap/ht_trendline.py#L14

        Shares similar logic:
        - TA-Lib, RMA (Wilder Moving Average): https://ta-lib.org/functions/rma.html
        - Tulip Indicators, vwma (Volume Weighted Moving Average): https://tulipindicators.org/vwma

        Also known as:
        - Simple Moving Average: SMA, MA, moving average, arithmetic moving average
        - Exponential Moving Average: EMA, exponentially weighted moving average, EWMA
        - Double Exponential Moving Average: DEMA
        - Triple Exponential Moving Average: TEMA
        - Zero Lag Exponential Moving Average: ZLEMA, ZLMA, zero lag moving average
        - Wilder Moving Average: Wilder's moving average, RMA, SMMA, Wilder's smoothing, smoothed moving average, running moving average
        - Triangular Moving Average: TRIMA, TMA, SWMA, symmetric weighted moving average
        - Weighted Moving Average: WMA, linear weighted moving average, linearly weighted moving average
        - Hull Moving Average: HMA, Hull MA
        - Sine Weighted Moving Average: SINWMA, sine weighted MA
        - Fibonacci Weighted Moving Average: FWMA
        - Pascal Weighted Moving Average: PWMA, Pascal's weighted moving average
        - Kaufman Adaptive Moving Average: KAMA, Kaufman's Adaptive Moving Average, adaptive moving average, AMA
        - Tillson T3 Moving Average: T3, Tillson T3, T3 moving average
        - Arnaud Legoux Moving Average: ALMA
        - Volume Weighted Moving Average: VWMA
        - McGinley Dynamic: MCGD, McGinley Dynamic Indicator
        - Variable Index Dynamic Average: VIDYA, Chande's dynamic average, variable moving average
        - Fractal Adaptive Moving Average: FRAMA
        - Holt-Winters Moving Average: HWMA, Holt-Winter moving average
        - Elastic Volume Weighted Moving Average: EVWMA, eVWMA
        - Volume Adjusted Moving Average: VAMA
        - SuperSmoother: SSF, super smoother filter, Ehlers' SuperSmoother
        - Hilbert Transform Instantaneous Trendline: instantaneous trendline, Hilbert trendline

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close".
            window (int | None, optional): Number of periods to consider for the moving average:
                the number of periods of the Efficiency Ratio ("kaufman_adaptive"), of each of the six
                EMAs ("t3"), of the volume sum ("elastic_volume_weighted"), over which the fractal
                dimension is measured, an even number ("fractal_adaptive"), and the critical period
                below which cycles are removed ("super_smoother"). Not used by "holt_winters" and
                "hilbert_trendline". Defaults to None, which uses the window of each method: 10 for
                "kaufman_adaptive" and "super_smoother", 5 for "t3", 9 for "arnaud_legoux", 12 for
                "variable_index_dynamic", 16 for "fractal_adaptive", 20 for "elastic_volume_weighted",
                8 for "volume_adjusted" and 14 for the others.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the MA.
                Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation.
                Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            method (str, optional): The moving average. Options are: "simple" (Simple Moving Average),
                "exponential" (Exponential Moving Average), "double_exponential" (Double Exponential Moving
                Average), "triple_exponential" (Triple Exponential Moving Average), "zero_lag" (Zero Lag
                Exponential Moving Average), "wilder" (Wilder Moving Average), "triangular" (Triangular Moving
                Average), "weighted" (Weighted Moving Average), "hull" (Hull Moving Average), "sine" (Sine
                Weighted Moving Average), "fibonacci" (Fibonacci Weighted Moving Average), "pascal" (Pascal
                Weighted Moving Average), "kaufman_adaptive" (Kaufman Adaptive Moving Average), "t3" (Tillson T3
                Moving Average), "arnaud_legoux" (Arnaud Legoux Moving Average), "volume_weighted" (Volume
                Weighted Moving Average), "mcginley" (McGinley Dynamic), "variable_index_dynamic" (Variable
                Index Dynamic Average), "fractal_adaptive" (Fractal Adaptive Moving Average),
                "holt_winters" (Holt-Winters Moving Average), "elastic_volume_weighted" (Elastic Volume Weighted
                Moving Average), "volume_adjusted" (Volume Adjusted Moving Average), "super_smoother" (SuperSmoother), "hilbert_trendline" (Hilbert Transform Instantaneous Trendline). Defaults
                to "simple".
            short_window (int, optional): The number of periods that corresponds to the fastest EMA
                constant, used when the Efficiency Ratio is at its maximum (1.0). Only used when
                method="kaufman_adaptive". Defaults to 2.
            long_window (int, optional): The number of periods that corresponds to the slowest EMA
                constant, used when the Efficiency Ratio is at its minimum (0.0). Only used when
                method="kaufman_adaptive". Defaults to 30.
            volume_factor (float, optional): The volume factor a of the T3, between 0 and 1. Only
                used when method="t3". Defaults to 0.7, Tillson's value.
            sigma (float, optional): The width of the Gaussian curve of the ALMA, as the number of
                standard deviations that fit in the window. Only used when method="arnaud_legoux".
                Defaults to 6.0.
            offset (float, optional): The position of the peak of the ALMA's curve in the window,
                from 0 (the oldest price) to 1 (the latest price). Only used when
                method="arnaud_legoux". Defaults to 0.85.
            constant (float, optional): The constant k of the McGinley Dynamic that multiplies the
                window. Only used when method="mcginley". Defaults to 1.0, as in TA-Lib and
                pandas-ta-classic; McGinley suggested 0.6 to follow the price more closely.
            cmo_window (int, optional): The number of periods of the Chande Momentum Oscillator of
                the VIDYA. Only used when method="variable_index_dynamic". Defaults to 9, TA-Lib's
                default.
            level_smoothing (float, optional): The smoothing factor of the level of the HWMA,
                between 0 and 1. Only used when method="holt_winters". Defaults to 0.2.
            velocity_smoothing (float, optional): The smoothing factor of the velocity of the HWMA,
                between 0 and 1. Only used when method="holt_winters". Defaults to 0.1.
            acceleration_smoothing (float, optional): The smoothing factor of the acceleration of
                the HWMA, between 0 and 1. Only used when method="holt_winters". Defaults to 0.1.
            poles (int, optional): The number of poles of the SuperSmoother filter. Options are: 2 (the two-pole
                SuperSmoother), 3 (the three-pole SuperSmoother). Only used when method="super_smoother".
                Defaults to 2.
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
            pd.DataFrame or pd.Series:
            Moving Average (MA) values in price units.

        Notes:
        - The simple, exponential, double exponential, triple exponential, zero lag exponential,
          Wilder, triangular, weighted and Hull moving averages agree with TA-Lib's SMA, EMA, DEMA, TEMA,
          ZLEMA, RMA, TRIMA, WMA and HMA, and the triangular, sine, Fibonacci and Pascal's weighted
          averages agree with pandas-ta-classic's swma, sinwma, fwma and pwma.
        - The EMA, the Wilder Moving Average and the McGinley Dynamic are seeded with SMA(Close, `window`) on the
          `window`-th period, as TA-Lib and StockCharts do, which leaves the first `window` - 1 periods of the price
          history empty. The DEMA, TRIX, MACD, Percentage Price Oscillator, Force Index, Elder Ray Index, Keltner
          Channels and Chaikin and McClellan Oscillators use the same EMA and start once their own EMAs are seeded;
          the TEMA starts at period 3 * (`window` - 1) and the ZLEMA at period Lag + `window` - 1.
        - The Triangular Moving Average splits an even `window` into `window` / 2 and `window` / 2 + 1, TA-Lib's
          TRIMA convention.
        - The Kaufman Adaptive Moving Average takes an Efficiency Ratio of 1 when the sum of the changes is not
          larger than the net change, and the absolute CMO of the Variable Index Dynamic Average is 0 when the prices
          did not move. The Alpha of the Fractal Adaptive Moving Average is limited to between 0.01 and 1, and its
          `window` must be even.
        - The Hilbert Transform Instantaneous Trendline keeps the Raw Period of the period before while Im or Re is
          zero.
        - The MESA Adaptive Moving Average gives MAMA and FAMA.
        - finta's TEMA, SMMA and SSMA start their exponential averages on the first price (with
          pandas' ewm) instead of seeding them with a simple average over the window, so they
          differ during the warm-up and converge afterwards.
        - Kaufman Adaptive Moving Average: with the default `short_window` of 2 and `long_window` of 30, which
          TA-Lib fixes, the KAMA agrees with TA-Lib's KAMA.
        - T3 Moving Average: each of the six EMAs is seeded with the simple average of its first `window`
          values, so the T3 starts at period 6 * (window - 1). It agrees with TA-Lib's T3 and
          pandas-ta-classic's t3.
        - Arnaud Legoux Moving Average: the peak m is rounded down to a whole period, and the ALMA agrees with
          TA-Lib's ALMA. pandas-ta-classic's alma measures the offset from the latest price and
          keeps m unrounded: its alma with an offset of 0.85 equals this ALMA with an offset of 0.15 and an
          unrounded peak, so it puts the weight on the older prices.
        - Volume Weighted Moving Average: the VWMA differs from the rolling VWAP
          (the volume weighted average price) only in the price it averages: the close instead
          of the typical price $$(High + Low + Close) / 3$$. It agrees with TA-Lib's VWMA and
          pandas-ta-classic's vwma. A window without any volume has no average (NaN).
        - McGinley Dynamic: the recursion is seeded with the simple average of the first `window`
          prices, as the Toolkit seeds its exponential moving averages. TA-Lib's MCGD and
          pandas-ta-classic's mcgd start the recursion from the first price instead. The
          difference fades by about a factor 1 - 1 / window per period: with the default window
          of 14 the two agree to 0.01% within about 70 periods.
        - Variable Index Dynamic Average: the volatility index is the absolute Chande Momentum
          Oscillator over unsmoothed sums (Chande & Kroll, 1994), as in TA-Lib and
          pandas-ta-classic. Chande's 1992 article and Tulip Indicators' vidya use the ratio of a
          short to a long standard deviation instead. The recursion is seeded with the simple
          average of `window` prices on the period before the first oscillator value that follows
          a full window, as the Toolkit seeds its exponential moving averages. With equal windows
          it agrees with pandas-ta-classic's vidya. TA-Lib starts the recursion from the first
          price, with the oscillator over the changes available so far, and shows it from period
          `cmo_window` on. The difference fades by a factor 1 - Alpha * |CMO| per period: with the
          defaults the two agree to 0.01% within about 100 periods.
        - Fractal Adaptive Moving Average: FRAMA averages the median price of the high and low, which with the
          default `close_column` of "Adj Close" are adjusted for dividends in the same way as the
          close. The recursion is seeded with the simple average of the first `window` median
          prices, on the window-th period, as the Toolkit seeds its exponential moving averages.
          Ehlers and TA-Lib start from the median price of that period, which TA-Lib does not
          show, so TA-Lib's FRAMA starts one period later. The difference fades by a factor
          $$1 - Alpha$$ per period: with the default window of 16 the two agree to 0.01% within about
          45 periods. A half without a range still gives a dimension, as in TA-Lib: a flat latest
          half next to a moving earlier one is a dimension of 1, so FRAMA moves to the price.
          Without any range in the window, or in both halves, the last dimension is kept.
        - Holt-Winters Moving Average: the HWMA agrees with pandas-ta-classic's hwma. The recursion starts on
          each ticker's first close, as in the MQL5 indicator, so there is no warm-up: the weight
          of the start fades by a factor $$1 - Level Smoothing$$ per period, and the first values of
          the price history lean on that close. The channel around it is
          the Holt-Winters channel.
        - Elastic Volume Weighted Moving Average: Fries divides by the number of shares outstanding (the
          float); the volume over the window stands in for it, as in finta. The recursion is
          seeded with the simple average of the first `window` closes, as the Toolkit seeds its
          exponential moving averages. finta starts it from 0, so its eVWMA climbs from 0 to the
          price; after that start has faded, about 300 periods with the default window, the two
          are equal. A window without any volume keeps the last average.
        - Volume Adjusted Moving Average: the VAMA agrees with finta's VAMA; its weight multiplies the volume
          ratio by the close as well, so it is the traded value relative to the average volume.
          A window without any volume has no average (NaN).
        - SuperSmoother: the two-pole filter (Ehlers, 2013) also averages the last two prices,
          which removes the two-period cycle completely; the three-pole filter (Ehlers, 2004) is
          smoother at the cost of more lag. The filter equals the price on the first two (three)
          periods of each ticker's own history and runs from there, as pandas-ta-classic starts
          it; Ehlers' listing starts it from zero. The three-pole filter agrees with
          pandas-ta-classic's ssf. Its two-pole ssf filters the price itself rather than the
          average of the last two prices, which differs by up to 2% on daily prices; applied to
          that average the two are equal. √2, √3 and π are exact, where Ehlers' listings write
          1.414 and 3.14159.
        - Hilbert Transform Instantaneous Trendline: equals TA-Lib's `HT_TRENDLINE` and pandas-ta-classic's
          `ht_trendline`.
          The recursion starts from zero on the 37th period of each ticker's own history, as in
          TA-Lib, and the first 63 periods (TA-Lib's lookback) are NaN. Ehlers compares the
          trendline with the smoothed price (or MAMA) to tell a trend from a cycle.
        - The Volume Adjusted Moving Average follows finta's definition, which has no published source, and the
          Fibonacci and Pascal's weighted averages follow pandas-ta-classic's.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["^GSPC"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_moving_average(window=50).tail(5)
        ```

        Which returns:

        | Date       |   ^GSPC |   Benchmark |
        |:-----------|--------:|------------:|
        | 2025-12-24 | 6784.99 |     669.712 |
        | 2025-12-26 | 6790.16 |     670.25  |
        | 2025-12-29 | 6795.7  |     670.828 |
        | 2025-12-30 | 6800.34 |     671.316 |
        | 2025-12-31 | 6802.55 |     671.566 |
        """
        self._check_arguments(
            period,
            close_column,
            window=window,
            short_window=short_window,
            long_window=long_window,
            cmo_window=cmo_window,
        )
        moving_averages = volatility_model.MOVING_AVERAGES
        methods = (*moving_averages, *MOVING_AVERAGE_WINDOWS)
        check_option("method", method, methods)
        check_period(
            period, ["intraday", "daily", "weekly", "monthly", "quarterly", "yearly"]
        )
        if period == "intraday":
            if self._historical_data[period].empty:
                raise InvalidArgumentError(
                    "Please define the 'intraday_period' parameter when initializing the Toolkit."
                )
            close_column = "Close"

        if window is None:
            window = MOVING_AVERAGE_WINDOWS.get(method) or 14

        # The prices each average takes, its calculation and its parameters.
        columns, function, arguments = {
            "kaufman_adaptive": (
                [close_column],
                overlap_model.get_kaufman_adaptive_moving_average,
                (window, short_window, long_window),
            ),
            "t3": (
                [close_column],
                overlap_model.get_t3_moving_average,
                (window, volume_factor),
            ),
            "arnaud_legoux": (
                [close_column],
                overlap_model.get_arnaud_legoux_moving_average,
                (window, sigma, offset),
            ),
            "volume_weighted": (
                [close_column, "Volume"],
                overlap_model.get_volume_weighted_moving_average,
                (window,),
            ),
            "mcginley": (
                [close_column],
                overlap_model.get_mcginley_dynamic,
                (window, constant),
            ),
            "variable_index_dynamic": (
                [close_column],
                overlap_model.get_variable_index_dynamic_average,
                (window, cmo_window),
            ),
            "fractal_adaptive": (
                ["High", "Low"],
                overlap_model.get_fractal_adaptive_moving_average,
                (window,),
            ),
            "holt_winters": (
                [close_column],
                overlap_model.get_holt_winters_moving_average,
                (level_smoothing, velocity_smoothing, acceleration_smoothing),
            ),
            "elastic_volume_weighted": (
                [close_column, "Volume"],
                overlap_model.get_elastic_volume_weighted_moving_average,
                (window,),
            ),
            "volume_adjusted": (
                [close_column, "Volume"],
                overlap_model.get_volume_adjusted_moving_average,
                (window,),
            ),
            "super_smoother": (
                [close_column],
                cycle_model.get_super_smoother_filter,
                (window, poles),
            ),
            "hilbert_trendline": (
                [close_column],
                cycle_model.get_hilbert_instantaneous_trendline,
                (),
            ),
        }.get(method, ([close_column], moving_averages.get(method), (window,)))

        # FRAMA takes the high and low, which like the close of Ehlers' filters are adjusted
        # for dividends with the adjusted close.
        historical_data = (
            self._get_historical_data(period, close_column)
            if method in ("fractal_adaptive", "super_smoother", "hilbert_trendline")
            else self._historical_data[period]
        )

        moving_average = calculate_per_ticker(
            historical_data, columns, function, *arguments
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=moving_average,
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
    def get_trix(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        window: int = 15,
        signal_window: int | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the TRIX (Triple Exponential Moving Average oscillator): the rate of change of a triple
        exponential moving average, which shows momentum without the noise of the shortest moves.

        The TRIX of Jack Hutson (1983) is a momentum oscillator: the percentage rate of change of a triple exponentially
        smoothed moving average of the close. Smoothing three times filters out the cycles shorter than the window, so
        the TRIX shows the underlying momentum without the noise of the shortest moves. Its signal line, an EMA of the
        TRIX, gives the crossings Hutson read as signals, and the histogram is the TRIX minus its signal line.

        The formula for the TRIX is as follows:

        - EMA_1 = EMA(Close, n)
        - EMA_2 = EMA(EMA_1, n)
        - EMA_3 = EMA(EMA_2, n)
        - TRIX = (EMA_3 - EMA_3(t-1)) / EMA_3(t-1)
        - Signal Line = EMA(TRIX, n_signal)
        - Histogram = TRIX - Signal Line

        Where $$EMA(x, n)$$ is the exponential moving average of x over n periods, the three EMAs share one window, 15 by
        default, and the signal line, added when its window is given, has a window of its own. The TRIX is a decimal:
        0.001 means the triple-smoothed average rose by 0.1% in the period. A TRIX above zero shows rising momentum and
        below zero falling momentum. Here $$n$$ is the `window` and $$n_signal$$ the `signal_window`.

        The triple smoothing makes the TRIX a slow, smooth line: one-period jumps barely move it, and its zero crossings
        mark the turns of the smoothed trend, the points where the triple average stops rising or falling. Hutson (1983)
        read the crossings of its signal line as signals. As a percentage change, it compares across tickers and price
        levels.

        The same smoothing makes it late: the triple average lags the price by roughly one and a half windows, so its
        turns come well after the price turned, and a fast reversal can be over before the TRIX crosses zero. In a
        sideways market it hovers near zero and crosses it often. On daily data its values are tiny, a few hundredths of a
        percent, so the rounding of the output matters. The MACD measures momentum as the difference of two averages, the
        Rate of Change as the plain percentage change, and the triple exponential moving average is a different,
        lag-reducing combination of the same averages.

        For more information, see the following sources:

        - Hutson, J.K. (1983). "Good TRIX." Technical Analysis of Stocks & Commodities, 1(5), 105-108.

        Referenced against:
        - TA-Lib, TRIX: https://ta-lib.org/functions/trix.html

        Shares similar logic:
        - pandas-ta-classic, trix: https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/momentum/trix.py#L18
        - pandas-ta-classic, trixh: https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/momentum/trixh.py#L12

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close".
            window (int, optional): The number of periods of each of the three exponential moving
                averages. Defaults to 15, the window of Hutson (1983) and StockCharts.
            signal_window (int | None, optional): The number of periods of the signal line, e.g. 9.
                Defaults to None, which returns only the TRIX.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the Trix.
                Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation.
                Defaults to 1.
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
            pd.DataFrame or pd.Series:
            Trix values as a decimal (0.001 is 0.1%), or with a `signal_window` the TRIX, Signal Line
            and Histogram.

        Notes:
        - The signal line and the histogram are added when `signal_window` is given.
        - TRIX is a decimal and agrees with TA-Lib's TRIX divided by 100, since TA-Lib's TRIX is in
          percent.
        - The signal line is an EMA seeded with the simple average of its first values, as every
          EMA of the Toolkit, and agrees with TA-Lib's EMA of the TRIX. pandas-ta-classic's trixh takes
          a simple moving average of the TRIX as its signal line instead.
        - Daily TRIX values are small (a few hundredths of a percent), so four decimals keep
          about one significant digit. Pass a higher `rounding` (or None) for more precision.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["^IXIC"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_trix(rounding=6).tail(5)
        ```

        Which returns:

        | Date       |    ^IXIC |   Benchmark |
        |:-----------|---------:|------------:|
        | 2025-12-24 | 0.000367 |    0.000541 |
        | 2025-12-26 | 0.000402 |    0.000582 |
        | 2025-12-29 | 0.000432 |    0.00062  |
        | 2025-12-30 | 0.000454 |    0.000651 |
        | 2025-12-31 | 0.000452 |    0.00066  |
        """
        self._check_arguments(
            period, close_column, window=window, signal_window=signal_window
        )
        check_period(
            period, ["intraday", "daily", "weekly", "monthly", "quarterly", "yearly"]
        )
        if period == "intraday":
            if self._historical_data[period].empty:
                raise InvalidArgumentError(
                    "Please define the 'intraday_period' parameter when initializing the Toolkit."
                )
            close_column = "Close"

        historical_data = self._historical_data[period]

        trix = calculate_per_ticker(
            historical_data,
            [close_column],
            overlap_model.get_trix,
            window,
            signal_window,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=trix,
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
    def get_price_transform(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        method: Literal["average", "median", "typical", "weighted_close"] = "typical",
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate a Price Transform: the average, median, typical or weighted close price of each period.

        A price transform condenses the open, high, low and close of a period into one price. The close alone says
        where a period ended, not where it traded; averaging it with the high and low, or the open, gives a price that
        reflects the whole range of the period. Indicators that should reflect the whole bar rather than only the
        close are built on these prices, and a moving average or oscillator of one of them reacts less to a close at
        the edge of the range than one of the close.

        The Typical Price is the average of the high, low and close of a period. Donald Lambert (1980) built the
        Commodity Channel Index on it, and the Money Flow Index and the volume weighted average price use it too.

        The formula for the Typical Price is as follows:

        - Typical Price = (High + Low + Close) / 3

        Where High, Low and Close are the highest, lowest and closing price of the period. It counts the close as one
        of three prices, so it lies between the middle of the range and the close.

        The Average Price is the average of the open, high, low and close of a period: the four prices of a bar
        weighted equally.

        The formula for the Average Price is as follows:

        - Average Price = (Open + High + Low + Close) / 4

        Where Open, High, Low and Close are the opening, highest, lowest and closing price of the period. It is the
        only one of the four transforms that includes the open, so it also reflects a gap between the close of the
        period before and the open.

        The Average Price above the close means the close finished below the average of the four prices of its bar, and
        one below it means the close finished above them. Because the open is in the average, a gap at the open moves
        it, where the Typical Price and the Weighted Close Price would not move at all.

        The Median Price is the middle of the high and the low of a period, the centre of its range. The Awesome
        Oscillator and the Fractal Adaptive Moving Average are built on it.

        The formula for the Median Price is as follows:

        - Median Price = (High + Low) / 2

        Where High and Low are the highest and lowest price of the period. It ignores where the period opened and
        closed, so it shows where the price traded rather than where it settled.

        The Weighted Close Price is the average of the high, low and close of a period with the close counted twice,
        as the price the period settled at.

        The formula for the Weighted Close Price is as follows:

        - Weighted Close Price = (High + Low + 2 * Close) / 4

        Where High, Low and Close are the highest, lowest and closing price of the period. It weights the close more
        than the Typical Price does, so it lies closer to the close while still reflecting the range.

        A Weighted Close Price above the Typical Price means the close sits in the upper half of the period's range, and
        below it means the lower half, since the close counts twice while the high and low count once. The two are equal
        only when the close is at the middle of the high and low, so the gap between them measures how far the close
        pulls the price away from that middle.

        For more information, see the following sources:

        - Typical Price: Lambert, D.R. (1980). "Commodity Channel Index: Tool for Trading Cyclic Trends."
        Commodities, October 1980.
        - Typical Price, Median Price, Weighted Close Price: Achelis, S.B. (2000). "Technical Analysis from A to Z."
        2nd edition, McGraw-Hill.

        Referenced against:
        - TA-Lib, AVGPRICE (Average Price): https://ta-lib.org/functions/avgprice.html
        - TA-Lib, MEDPRICE (Median Price): https://ta-lib.org/functions/medprice.html
        - TA-Lib, TYPPRICE (Typical Price): https://ta-lib.org/functions/typprice.html
        - TA-Lib, WCLPRICE (Weighted Close Price): https://ta-lib.org/functions/wclprice.html

        Shares similar logic:
        - pandas-ta-classic, ohlc4 (Average Price): https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/overlap/ohlc4.py#L12
        - pandas-ta-classic, hl2 (Median Price): https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/overlap/hl2.py#L12
        - pandas-ta-classic, hlc3 (Typical Price): https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/overlap/hlc3.py#L12
        - pandas-ta-classic, wcp (Weighted Close Price): https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/overlap/wcp.py#L12
        - finta, TP (Typical Price): https://github.com/peerchemist/finta/blob/1.3/finta/finta.py#L1405
        - Tulip Indicators, avgprice (Average Price): https://tulipindicators.org/avgprice
        - Tulip Indicators, medprice (Median Price): https://tulipindicators.org/medprice
        - Tulip Indicators, typprice (Typical Price): https://tulipindicators.org/typprice
        - Tulip Indicators, wcprice (Weighted Close Price): https://tulipindicators.org/wcprice

        Also known as:
        - Typical Price: TYPPRICE, HLC3, pivot price
        - Average Price: AVGPRICE, OHLC4
        - Median Price: MEDPRICE, HL2
        - Weighted Close Price: WCLPRICE, weighted close, HLCC4

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close", in which case the open, high and low prices are adjusted
                for dividends in the same way.
            method (str, optional): The price. Options are: "average" (Average Price, of the open, high, low and
                close), "median" (Median Price, of the high and low), "typical" (Typical Price, of the high, low
                and close), "weighted_close" (Weighted Close Price, (high + low + 2 × close) / 4). Defaults to
                "typical".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the price.
                Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation.
                Defaults to 1.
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
            pd.DataFrame or pd.Series: The price of each period.

        Notes:
        - The four prices agree with TA-Lib's AVGPRICE, MEDPRICE, TYPPRICE and WCLPRICE.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["NVDA"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_price_transform(method="weighted_close").tail(5)
        ```

        Which returns:

        | Date       |    NVDA |   Benchmark |
        |:-----------|--------:|------------:|
        | 2025-12-24 | 187.741 |     684.502 |
        | 2025-12-26 | 189.993 |     685.038 |
        | 2025-12-29 | 187.339 |     682.413 |
        | 2025-12-30 | 187.312 |     681.964 |
        | 2025-12-31 | 187.075 |     677.933 |
        """
        self._check_arguments(period, close_column)
        check_option(
            "method", method, ("average", "median", "typical", "weighted_close")
        )
        check_period(
            period, ["intraday", "daily", "weekly", "monthly", "quarterly", "yearly"]
        )
        if period == "intraday":
            if self._historical_data[period].empty:
                raise InvalidArgumentError(
                    "Please define the 'intraday_period' parameter when initializing the Toolkit."
                )
            close_column = "Close"

        historical_data = self._get_historical_data(period, close_column)

        price_transform = calculate_per_ticker(
            historical_data,
            ["Open", "High", "Low", close_column],
            overlap_model.get_price_transform,
            method,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=price_transform,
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
    def get_midpoint(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        window: int = 14,
        method: Literal["close", "high_low"] = "close",
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the Midpoint: the middle of the highest and lowest price over a window.

        The midpoint is the centre of the range the price covered over the last n periods: a moving average that only
        looks at the extremes. Where a moving average weighs every price of the window, the midpoint moves only when
        the window sets a new high or low or an old one drops out, so it stays flat while the price moves inside its
        range and steps when it breaks out.

        The Midpoint is the middle of the highest and the lowest close over the last n periods, including the current
        one.

        The formula for the Midpoint is as follows:

        - Midpoint = (Max(Close, n) + Min(Close, n)) / 2

        Where $$max(Close, n)$$ and $$min(Close, n)$$ are the highest and lowest close of the last n periods. A close
        above the Midpoint lies in the upper half of the recent range and a close below it in the lower half; a rising
        Midpoint shows that the range moves up.

        The Midpoint Price is the middle of the highest high and the lowest low over the last n periods, including the
        current one: the middle line of a Donchian Channel.

        The formula for the Midpoint Price is as follows:

        - Midpoint Price = (Max(High, n) + Min(Low, n)) / 2

        Where $$max(High, n)$$ is the highest high and $$min(Low, n)$$ the lowest low of the last n periods. Since it
        takes the highs and lows rather than the closes, it covers the full range the price traded in, intraday spikes
        included. It is read like the Midpoint.

        For more information, see the following sources:

        - Midpoint Price: Donchian, R.D. (1960). "Commodities: High Finance in Copper." Financial Analysts Journal,
        16(6), 133-142.

        Referenced against:
        - TA-Lib, MIDPOINT (Midpoint): https://ta-lib.org/functions/midpoint.html
        - TA-Lib, MIDPRICE (Midpoint Price): https://ta-lib.org/functions/midprice.html

        Shares similar logic:
        - pandas-ta-classic, midpoint (Midpoint): https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/overlap/midpoint.py#L12
        - pandas-ta-classic, midprice (Midpoint Price): https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/overlap/midprice.py#L12

        Also known as:
        - Midpoint: MIDPOINT, midpoint over period
        - Midpoint Price: MIDPRICE, midprice, Donchian middle line

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close", in which case the high and low prices are adjusted for
                dividends in the same way.
            window (int, optional): The number of periods, including the current one. Defaults to 14.
            method (str, optional): Options are: "close" (Midpoint, of the closes), "high_low" (Midpoint Price, of
                the highs and lows). Defaults to "close".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the midpoint.
                Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation.
                Defaults to 1.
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
            pd.DataFrame or pd.Series: Midpoint values.

        Notes:
        - The midpoint agrees with TA-Lib's MIDPOINT and the midpoint price its MIDPRICE. The middle
          line of the Donchian channels ends one period earlier, so it differs whenever the
          current period sets a new high or low.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AMZN"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_midpoint(method="high_low").tail(5)
        ```

        Which returns:

        | Date       |   AMZN |   Benchmark |
        |:-----------|-------:|------------:|
        | 2025-12-24 | 226.97 |     674.756 |
        | 2025-12-26 | 226.99 |     675.168 |
        | 2025-12-29 | 226.99 |     675.168 |
        | 2025-12-30 | 226.99 |     675.168 |
        | 2025-12-31 | 226.99 |     675.168 |
        """
        self._check_arguments(period, close_column, window=window)
        check_option("method", method, ("close", "high_low"))
        check_period(
            period, ["intraday", "daily", "weekly", "monthly", "quarterly", "yearly"]
        )
        if period == "intraday":
            if self._historical_data[period].empty:
                raise InvalidArgumentError(
                    "Please define the 'intraday_period' parameter when initializing the Toolkit."
                )
            close_column = "Close"

        historical_data = self._get_historical_data(period, close_column)
        columns = (
            ["High", "Low"] if method == "high_low" else [close_column, close_column]
        )

        midpoint = calculate_per_ticker(
            historical_data, columns, overlap_model.get_midpoint, window
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=midpoint,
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
    def get_holt_winters_channel(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        level_smoothing: float = 0.2,
        velocity_smoothing: float = 0.1,
        acceleration_smoothing: float = 0.1,
        deviation_smoothing: float = 0.1,
        multiplier: float = 1.0,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the Holt-Winters Channel: bands a multiple of the smoothed standard deviation around the
        Holt-Winters Moving Average, which widen when the price strays from its trend.

        The Holt-Winters Channel draws bands around the Holt-Winters Moving Average at a multiple of an exponentially
        smoothed standard deviation of the close from the average. It widens when the price strays from its trend and
        narrows when it follows it, so a close outside the channel marks a move the trend does not explain.

        The formula for the Holt-Winters Channel is as follows:

        - Var = (1 - Deviation Smoothing) * Var(t-1) + Deviation Smoothing * (Close(t-1) - HWMA(t-1))^2
        - Upper Band = HWMA + Multiplier * sqrt(Var(t-1))
        - Lower Band = HWMA - Multiplier * sqrt(Var(t-1))

        Where the Middle Band is the Holt-Winters Moving Average (HWMA), a level, velocity and acceleration smoothed with
        factors of 0.2, 0.1 and 0.1 by default, Close(t-1) the previous close, the variance Var starts at 0 and is
        smoothed with its own factor, 0.1 by default, and the bands lie a multiple of its square root from the middle
        band, 1 by default. Here Deviation Smoothing is the `deviation_smoothing` and Multiplier the `multiplier`.

        The middle band follows the method of Holt (1957) and Winters (1960), who smoothed the level and the trend of a
        series separately so that an exponential average does not lag behind a trend; the velocity and acceleration terms
        let it keep pace with a price that rises at a steady or increasing rate. The band width is an exponentially
        weighted standard deviation of the price around that average, so it measures how far the price strays from the
        trend the average expects, not how volatile the returns are. A close outside the bands is a move larger than the
        recent deviations, the start of a new trend or an overreaction.

        Low smoothing factors make the average and the width slow, so after a sudden change the price can stay outside the
        band for a while; high factors make both follow the price closely and the band breaks rarely. With a multiplier of
        1, closes outside the band are common, so it serves for a channel of the recent path rather than for rare signals.
        The bands start from a variance of 0, so the first periods are too narrow until the variance builds up. The
        Bollinger Bands use a simple average and the standard deviation of the window, and the Keltner Channels an
        exponential average and the Average True Range.

        For more information, see the following sources:

        - Holt, C.C. (1957). "Forecasting Seasonals and Trends by Exponentially Weighted Moving
          Averages." ONR Memorandum 52, Carnegie Institute of Technology.
        - Winters, P.R. (1960). "Forecasting Sales by Exponentially Weighted Moving Averages."
          Management Science, 6(3), 324-342.
        - MQL5 Code Base: HWC (https://www.mql5.com/en/code/20857).

        Referenced against:
        - pandas-ta-classic, hwc: https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/volatility/hwc.py#L75

        Also known as: HWC, Holt-Winters channel, Holt-Winter channel.

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close".
            level_smoothing (float, optional): The smoothing factor of the level. Defaults to 0.2.
            velocity_smoothing (float, optional): The smoothing factor of the velocity. Defaults to 0.1.
            acceleration_smoothing (float, optional): The smoothing factor of the acceleration.
                Defaults to 0.1.
            deviation_smoothing (float, optional): The smoothing factor of the variance. Defaults to 0.1.
            multiplier (float, optional): The number of standard deviations of the bands. Defaults to 1.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the bands.
                Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation.
                Defaults to 1.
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
            pd.DataFrame or pd.Series: The Upper Band, Middle Band and Lower Band.

        Notes:
        - Related measures: the moving average, whose Holt-Winters Moving Average is the middle band.
        - The channel agrees with pandas-ta-classic's hwc. The band of a period uses the variance up
          to the period before, which holds the deviations up to two periods before, as in the
          MQL5 indicator. Since the average starts on the first close, the bands open from the
          fourth close on.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["GOOGL"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_holt_winters_channel().xs("GOOGL", level=1, axis="columns").tail(5)
        ```

        Which returns:

        | Date       |   Lower Band |   Middle Band |   Upper Band |
        |:-----------|-------------:|--------------:|-------------:|
        | 2025-12-24 |      295.027 |       307.333 |      319.639 |
        | 2025-12-26 |      294.832 |       306.652 |      318.472 |
        | 2025-12-29 |      294.639 |       306.02  |      317.401 |
        | 2025-12-30 |      294.532 |       305.508 |      316.484 |
        | 2025-12-31 |      294.23  |       304.872 |      315.512 |
        """
        self._check_arguments(period, close_column)
        check_period(
            period, ["intraday", "daily", "weekly", "monthly", "quarterly", "yearly"]
        )
        if period == "intraday":
            if self._historical_data[period].empty:
                raise InvalidArgumentError(
                    "Please define the 'intraday_period' parameter when initializing the Toolkit."
                )
            close_column = "Close"

        historical_data = self._historical_data[period]

        holt_winters_channel = calculate_per_ticker(
            historical_data,
            [close_column],
            overlap_model.get_holt_winters_channel,
            level_smoothing,
            velocity_smoothing,
            acceleration_smoothing,
            deviation_smoothing,
            multiplier,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=holt_winters_channel,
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
    def get_gann_hilo_activator(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        high_window: int = 13,
        low_window: int = 21,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the Gann HiLo Activator: a trailing stop drawn from a moving average of the lows in an uptrend and
        of the highs in a downtrend, which flips when the close crosses the other average.

        The Gann HiLo Activator of Robert Krausz (1998) is a trailing stop drawn from a moving average of the highs
        and one of the lows. A close above the previous average of the highs turns the trend up, after which the line
        follows the average of the lows beneath the price; a close below the previous average of the lows turns it
        down, after which the line follows the average of the highs above the price. A close between the two averages
        keeps the trend, so the line only flips side on a clear break.

        The formula for the Gann HiLo Activator is as follows:

        - High Average = SMA(High, n_high)
        - Low Average = SMA(Low, n_low)
        - Trend = 1 if Close > High Average(t-1)
        - Trend = -1 if Close < Low Average(t-1)

        Where $$SMA(x, n)$$ is the simple moving average of x over n periods, each average with its own window. The Trend
        keeps its value of the period before while the close stays between Low Average(t-1) and High Average(t-1). The
        HiLo Activator is the Low Average while the Trend is 1 and the High Average while it is -1. Here $$n_high$$ is the
        `high_window` and $$n_low$$ the `low_window`.

        A close above the activator means the trend is up and the line is the stop beneath the price, and a close below
        it means the trend is down and the line is the stop above it. The line flips only when the close breaks out of
        the band between the two averages, so the distance between the price and the activator is how far the close can
        move against the trend before it flips.

        For more information, see the following sources:

        - Krausz, R. (1998). "The New Gann Swing Chartist." Technical Analysis of Stocks &
          Commodities, 16(2).

        Shares similar logic:
        - pandas-ta-classic, hilo: https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/overlap/hilo.py#L40

        Also known as: HiLo, Gann HiLo, Gann HiLo Activator, HiLo Activator.

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close", in which case the high and low prices are adjusted for
                dividends in the same way.
            high_window (int, optional): The number of periods of the average of the highs.
                Defaults to 13.
            low_window (int, optional): The number of periods of the average of the lows.
                Defaults to 21.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the activator.
                Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation.
                Defaults to 1.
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
            pd.DataFrame or pd.Series: The Gann HiLo Activator and the Trend Direction (1 up, -1 down).

        Notes:
        - The line follows the average of the side of the trend every period, as in Krausz's
          formula. pandas-ta-classic's hilo keeps the previous value of the line on a close
          between the two averages instead, so the two are equal on every period with a close
          beyond an average and differ on the others.
        - The defaults are those of pandas-ta-classic and TradingView (13 and 21 periods);
          Krausz used three-period averages of both.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AMD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_gann_hilo_activator().xs("AMD", level=1, axis="columns").tail(5)
        ```

        Which returns:

        | Date       |   Gann HiLo Activator |   Trend Direction |
        |:-----------|----------------------:|------------------:|
        | 2025-12-24 |               217.501 |                -1 |
        | 2025-12-26 |               216.971 |                -1 |
        | 2025-12-29 |               216.295 |                -1 |
        | 2025-12-30 |               215.85  |                -1 |
        | 2025-12-31 |               215.553 |                -1 |
        """
        self._check_arguments(
            period, close_column, high_window=high_window, low_window=low_window
        )
        check_period(
            period, ["intraday", "daily", "weekly", "monthly", "quarterly", "yearly"]
        )
        if period == "intraday":
            if self._historical_data[period].empty:
                raise InvalidArgumentError(
                    "Please define the 'intraday_period' parameter when initializing the Toolkit."
                )
            close_column = "Close"

        historical_data = self._get_historical_data(period, close_column)

        gann_hilo_activator = calculate_per_ticker(
            historical_data,
            ["High", "Low", close_column],
            overlap_model.get_gann_hilo_activator,
            high_window,
            low_window,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=gann_hilo_activator,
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
    def get_zigzag(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        sensitivity: float = 0.05,
        minimum_trend_length: int = 1,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the Zig Zag: the swing highs and lows of the prices, ignoring moves smaller than a threshold,
        which shows the trend's turning points.

        The Zig Zag of Arthur Merrill (1977) filters out the moves of the price smaller than a set percentage, its
        sensitivity. It follows the highest high of a rising leg until the low falls the sensitivity below it, which
        confirms that high as a swing high and starts a falling leg from that low, and the lowest low of a falling
        leg until the high rises the sensitivity above it. Drawn on a chart, the lines between the confirmed swing
        highs and lows are the zig zag, which shows the waves of the market without the noise in between.

        The formula for the Zig Zag is as follows:

        - Down Threshold = Extreme * (1 - Sensitivity)
        - Up Threshold = Extreme * (1 + Sensitivity)
        - Rising Extreme = max(Extreme(t-1), High)
        - Falling Extreme = min(Extreme(t-1), Low)

        Where Extreme is the extreme price of the current leg. In a rising leg the trend turns down when the Low falls
        to the Down Threshold or below, and otherwise the Extreme follows the highs; in a falling leg the trend turns
        up when the High rises to the Up Threshold or above, and otherwise the Extreme follows the lows. A leg only
        turns once a minimum number of periods has passed since its extreme. Here Sensitivity is is the `sensitivity`.

        The Trend Direction shows whether the current leg is rising from its last low (1) or falling from its last high
        (-1), and the Periods Since Pivot shows how long ago that extreme was set. A long run of periods since the pivot
        means the leg has not reversed by the sensitivity, while the Zig Zag value itself is the extreme of the current
        leg, so it moves as long as the leg runs and settles only once the trend turns.

        For more information, see the following sources:

        - Merrill, A.A. (1977). "Filtered Waves: Basic Theory." Analysis Press.

        Referenced against:
        - TA-Lib, ZIGZAG: https://ta-lib.org/functions/zigzag.html

        Also known as: ZIGZAG, Zig Zag, swing filter, filtered waves.

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close", in which case the high and low prices are adjusted for
                dividends in the same way.
            sensitivity (float, optional): The reversal from the extreme that turns a leg, as a
                decimal (0.05 is 5%). Defaults to 0.05.
            minimum_trend_length (int, optional): The number of periods since the extreme of a
                leg before it can turn. Defaults to 1.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the values.
                Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation.
                Defaults to 1.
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
            pd.DataFrame or pd.Series: The Zig Zag (the extreme of the current leg), the Trend
            Direction (1 rising, -1 falling) and the Periods Since Pivot (since that extreme).

        Notes:
        - The minimum number of periods before a leg turns is `minimum_trend_length`.
        - Every period shows what is known at its close: the extreme of the current leg, its
          direction and how many periods ago it was set. This agrees with TA-Lib's ZIGZAG (with the
          sensitivity in percent there and the pivot as a position instead of the periods since
          it) and a value never changes once its period has passed. The line drawn on a chart
          instead connects the swings, and its last leg is redrawn as long as the leg runs: a
          swing high or low is only confirmed by the reversal that follows it, which here is the
          period the Trend Direction turns.
        - The first leg starts falling from the first low, as in TA-Lib, and the first
          `minimum_trend_length` periods are empty. A price equal to the extreme moves the pivot
          to the later period.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["SIUSD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_zigzag(sensitivity=0.1).xs("SIUSD", level=1, axis="columns").tail(5)
        ```

        Which returns:

        | Date       |   Periods Since Pivot |   Trend Direction |   Zig Zag |
        |:-----------|----------------------:|------------------:|----------:|
        | 2025-12-26 |                     0 |                 1 |    79.7   |
        | 2025-12-28 |                     0 |                 1 |    82.67  |
        | 2025-12-29 |                     0 |                -1 |    70.215 |
        | 2025-12-30 |                     0 |                 1 |    78.065 |
        | 2025-12-31 |                     0 |                -1 |    69.255 |
        """
        self._check_arguments(period, close_column)
        check_period(
            period, ["intraday", "daily", "weekly", "monthly", "quarterly", "yearly"]
        )
        if period == "intraday":
            if self._historical_data[period].empty:
                raise InvalidArgumentError(
                    "Please define the 'intraday_period' parameter when initializing the Toolkit."
                )
            close_column = "Close"

        historical_data = self._get_historical_data(period, close_column)

        zigzag = calculate_per_ticker(
            historical_data,
            ["High", "Low"],
            overlap_model.get_zigzag,
            sensitivity,
            minimum_trend_length,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=zigzag,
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
    def get_volume_weighted_average_price(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        window: int = 14,
        anchor: str | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the Volume Weighted Average Price (VWAP): the average price weighted by volume since an anchor
        date, the price at which most volume traded.

        The Volume Weighted Average Price (VWAP) weighs the typical price of each period by its traded volume, giving
        a more volume-informed view of the average price than a plain moving average: the prices at which most
        shares changed hands count the most. The VWAP that trading desks use as an execution benchmark is calculated
        from the trades of a single session and resets every day. Built from the high, low, close and volume of
        each period over a rolling window, it works as a volume-weighted moving average. The Anchored VWAP starts its
        sums at a fixed point instead, such as the start of a session, an earnings release or a market low, and shows
        the average price paid since that event.

        The formula for the Volume Weighted Average Price is as follows:

        - Typical Price = (High + Low + Close) / 3
        - VWAP = Sum(Typical Price * Volume, n) / Sum(Volume, n)
        - Anchored VWAP = Cumulative Sum(Typical Price * Volume) / Cumulative Sum(Volume)

        Where $$Sum(x, n)$$ is the sum of x over the last n periods and the cumulative sums run from the anchor on.
        Here $$n$$ is the `window`.

        A price above the VWAP means it trades above the volume-weighted typical price since the window or anchor began,
        and a price below it means the opposite. The distance between the two is how far the price has moved from the
        average price traded. Because the VWAP is built from past volume, a long window or an anchor set far back makes
        it slow to move, so it reads as a reference for the price paid rather than a forecast.

        For more information, see the following sources:

        - Berkowitz, S.A., Logue, D.E., & Noser, E.A. Jr. (1988). "The Total Cost of Transactions
          on the NYSE." Journal of Finance, 43(1), 97-112.
        - Shannon, B. (2023). "Maximum Trading Gains With Anchored VWAP." Alphatrends Publishing.

        Referenced against:
        - TA-Lib, VWAP: https://ta-lib.org/functions/vwap.html

        Shares similar logic:
        - pandas-ta-classic, vwap: https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/overlap/vwap.py#L18
        - finta, VWAP: https://github.com/peerchemist/finta/blob/1.3/finta/finta.py#L411

        Also known as: VWAP, anchored VWAP, AVWAP, session VWAP, cumulative VWAP.

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close", in which case the open, high and low prices are adjusted
                for dividends in the same way.
            window (int, optional): Number of periods to consider for the VWAP.
                The number of periods (time intervals) over which to calculate the VWAP, when there is
                no anchor. Defaults to 14.
            anchor (str | None, optional): Where the sums start. Options are: "all" (the first period),
                "daily" (the start of every day), "weekly" (the start of every week), "monthly" (the start of
                every month), "quarterly" (the start of every quarter), "yearly" (the start of every year), or a
                date such as "2024-08-05" for the VWAP from that date on (empty before it). Defaults to None,
                which takes the rolling `window`.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the VWAP.
                Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation.
                Defaults to 1.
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
            pd.DataFrame or pd.Series:
            Volume Weighted Average Price (VWAP) values.

        Notes:
        - By default the VWAP is a rolling one over the window. With an anchor the sums start at a fixed point
          instead: the first period ("all"), the start of every day, week, month, quarter or year (with intraday
          data and "daily" the session VWAP), or a date.
        - The VWAP is taken over a rolling `window` by default. TA-Lib's VWAP accumulates the
          typical price times volume from the first period on, which is the anchor of all periods here
          (equal to TA-Lib's VWAP), and pandas-ta-classic's vwap starts the sums at every calendar period
          of its anchor, which is the daily, weekly, monthly, quarterly or yearly anchor here.
        - The anchor of all periods starts on the first period of the price history the Toolkit loaded,
          which can be before `start_date`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["SPY"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
            benchmark_ticker=None,
        )

        toolkit.technicals.get_volume_weighted_average_price().tail(5)
        ```

        Which returns:

        | Date       |     SPY |
        |:-----------|--------:|
        | 2025-12-24 | 675.242 |
        | 2025-12-26 | 675.346 |
        | 2025-12-29 | 675.664 |
        | 2025-12-30 | 675.891 |
        | 2025-12-31 | 675.847 |
        """
        self._check_arguments(period, close_column, window=window)
        check_period(
            period, ["intraday", "daily", "weekly", "monthly", "quarterly", "yearly"]
        )
        if period == "intraday":
            if self._historical_data[period].empty:
                raise InvalidArgumentError(
                    "Please define the 'intraday_period' parameter when initializing the Toolkit."
                )
            close_column = "Close"

        historical_data = self._get_historical_data(period, close_column)

        volume_weighted_average_price = calculate_per_ticker(
            historical_data,
            ["High", "Low", close_column, "Volume"],
            overlap_model.get_volume_weighted_average_price,
            window,
            anchor,
        ).loc[self._start_date : self._end_date]
        return finalize_dataset(
            dataset=volume_weighted_average_price,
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
    def get_parabolic_sar(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        af_start: float = 0.02,
        af_increment: float = 0.02,
        af_max: float = 0.2,
        af_start_short: float | None = None,
        af_increment_short: float | None = None,
        af_max_short: float | None = None,
        start_value: float = 0.0,
        offset_on_reverse: float = 0.0,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the Parabolic Stop and Reverse (SAR): a trailing stop that speeds up as the trend extends and
        flips side when the price crosses it.

        The Parabolic SAR of J. Welles Wilder (1978) is a trend-following indicator that trails price action,
        flipping from below to above price (and vice versa) whenever the trend reverses. The acceleration factor
        increases as the trend extends, causing the SAR to converge towards price over time: the stop tightens the
        longer the trend runs, which gives the line its parabolic shape.

        The formula for the Parabolic Stop and Reverse is as follows:

        - Uptrend SAR = SAR(t-1) + AF * (Extreme Point - SAR(t-1))
        - Downtrend SAR = SAR(t-1) - AF * (SAR(t-1) - Extreme Point)

        Where the Extreme Point is the highest high of an uptrend or the lowest low of a downtrend, and AF, the
        acceleration factor, starts at a set value and rises by a fixed step with every new extreme point, up to a
        maximum (Wilder's 0.02, 0.02 and 0.2). On a reversal the SAR is the extreme point of the trade that ends.
        A close through the SAR flips the trend, and the SAR then serves as the stop of the new position.

        A Parabolic SAR below the price is an uptrend and one above it a downtrend, and the SAR value is the level of
        the trailing stop. The SAR closes in on the price the longer a trend runs, so a narrowing gap between the two
        means a long trend with the stop close to the price. In a sideways market the SAR flips often, so a flip is a
        weak signal there.

        For more information, see the following sources:

        - Wilder, J.W. Jr. (1978). "New Concepts in Technical Trading Systems." Trend Research.

        Referenced against:
        - TA-Lib, SAR: https://ta-lib.org/functions/sar.html
        - TA-Lib, SAREXT: https://ta-lib.org/functions/sarext.html

        Shares similar logic:
        - pandas-ta-classic, psar: https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/trend/psar.py#L73
        - pandas-ta-classic, sarext: https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/trend/sarext.py#L156

        Also known as: Parabolic SAR, stop and reverse, PSAR, SAREXT, extended parabolic SAR.

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close".
            af_start (float, optional): Initial acceleration factor. Defaults to 0.02.
            af_increment (float, optional): Amount by which the acceleration factor
                increases every time a new extreme point is reached. Defaults to 0.02.
            af_max (float, optional): Maximum value the acceleration factor can reach.
                Defaults to 0.2.
            af_start_short (float | None, optional): Initial acceleration factor of a short trade.
                Defaults to None, which takes `af_start` (so the same factor for both directions).
            af_increment_short (float | None, optional): Increment of the acceleration factor of a
                short trade. Defaults to None, which takes `af_increment`.
            af_max_short (float | None, optional): Maximum acceleration factor of a short trade.
                Defaults to None, which takes `af_max`.
            start_value (float, optional): The SAR of the first trade: a positive value starts a long
                trade at that SAR and a negative value a short trade at its absolute value. Defaults
                to 0, which derives the start from the first two periods.
            offset_on_reverse (float, optional): The share by which the SAR moves away from the price
                on a reversal, as a decimal (0.01 is 1%). Defaults to 0.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the Parabolic SAR.
                Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation.
                Defaults to 1.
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
            pd.DataFrame or pd.Series:
            Parabolic SAR values.

        Notes:
        - AF starts at `af_start` and rises by `af_increment` up to `af_max`, with `af_start_short`,
          `af_increment_short` and `af_max_short` for short trades; on a reversal the SAR is moved away from the
          price by `offset_on_reverse`. These extended parameters (separate acceleration factors for short trades,
          a start value and an offset on reverse) are those of TA-Lib's SAREXT; the defaults give Wilder's SAR.
        - The Parabolic SAR agrees with TA-Lib's SAR, which takes `af_increment` equal to `af_start`, and
          its SAREXT for any acceleration factors, start value and offset on reverse. TA-Lib's
          SAREXT returns the SAR negated during a short trade to mark the direction; here it is
          always the price level.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["CLUSD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_parabolic_sar().tail(5)
        ```

        Which returns:

        | Date       |   CLUSD |   Benchmark |
        |:-----------|--------:|------------:|
        | 2025-12-26 | 55.5988 |     666.32  |
        | 2025-12-28 | 55.8613 |             |
        | 2025-12-29 | 56.1028 |     667.918 |
        | 2025-12-30 | 56.325  |     669.389 |
        | 2025-12-31 | 56.5294 |     670.742 |
        """
        self._check_arguments(period, close_column)
        check_period(
            period, ["intraday", "daily", "weekly", "monthly", "quarterly", "yearly"]
        )
        if period == "intraday":
            if self._historical_data[period].empty:
                raise InvalidArgumentError(
                    "Please define the 'intraday_period' parameter when initializing the Toolkit."
                )
            close_column = "Close"

        historical_data = self._get_historical_data(period, close_column)

        parabolic_sar = calculate_per_ticker(
            historical_data,
            ["High", "Low"],
            overlap_model.get_parabolic_sar,
            af_start,
            af_increment,
            af_max,
            af_start_short,
            af_increment_short,
            af_max_short,
            start_value,
            offset_on_reverse,
        ).loc[self._start_date : self._end_date]
        return finalize_dataset(
            dataset=parabolic_sar,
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
    def get_pivot_points(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        method: Literal[
            "classic",
            "fibonacci",
            "camarilla",
            "woodie",
            "demark",
        ] = "classic",
        central_pivot_range: bool = False,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the Pivot Points: the levels of support and resistance derived from the previous period's high,
        low and close.

        Pivot points are price levels that floor traders worked out before the open from the high, low and close of
        the period before: a pivot point, the balance of the previous period, and levels of resistance above and
        support below it where the price is likely to stall or turn. Because everyone can calculate them the same way,
        every trader gets the same levels. The methods differ in which prices make up the
        pivot and how far apart they place the levels.

        The central pivot range adds a zone around the pivot point P of each method, from the middle of the previous
        period's high H and low L to its mirror image on the other side of P:

        - Bottom Central Pivot = (H + L) / 2
        - Top Central Pivot = 2 * P - Bottom Central Pivot

        A narrow range, after a quiet period, tends to come before a trending period and a wide one before a sideways
        period, and the price above (below) the range reads as bullish (bearish) (Ochoa, 2010).

        The Classic Pivot Points, also called the floor trader pivots, take the average of the previous period's high,
        low and close as the pivot and place three levels of resistance and support around it.

        The formula for the Classic Pivot Points starts from the pivot point P, the average of the previous period's
        high H, low L and close C:

        - P = (H + L + C) / 3

        The first levels mirror the previous low and high in the pivot:

        - R_1 = 2 * P - L
        - S_1 = 2 * P - H

        The second levels lie the previous period's range $$H - L$$ away from the pivot:

        - R_2 = P + (H - L)
        - S_2 = P - (H - L)

        The third levels lie twice the distance from the pivot to the previous low (high) beyond the previous high
        (low):

        - R_3 = H + 2 * (P - L)
        - S_3 = L - 2 * (H - P)

        A price above the pivot point reads as bullish for the period and below it as bearish; the resistance and
        support levels serve as targets and as places where a move may stall, and a break through one points to a
        move to the next (Person, 2004).

        The Fibonacci Pivot Points place three levels of resistance and support around the classic pivot point, at the
        Fibonacci ratios of the previous period's range.

        The formula for the Fibonacci Pivot Points starts from the pivot point P, the average of the previous period's
        high H, low L and close C:

        - P = (H + L + C) / 3

        The levels lie the fraction $$Ratio_n$$ of the previous period's range $$H - L$$ above and below it, where
        $$Ratio_n$$ is 0.382, 0.618 and 1.0 for $$n = 1$$, 2 and 3:

        - Fibonacci R_n = P + Ratio_n * (H - L)
        - Fibonacci S_n = P - Ratio_n * (H - L)

        They are read like the Classic Pivot Points, by traders who expect the price to turn at the Fibonacci ratios
        of a move.

        The Camarilla Pivot Points place four levels of resistance and support around the previous period's close
        rather than the pivot, at fixed fractions of the previous period's range, so they lie closer together than the
        Classic Pivot Points.

        The formula for the Camarilla Pivot Points takes the pivot point P, the average of the previous period's high
        H, low L and close C:

        - P = (H + L + C) / 3

        The levels lie 1.1 times the previous period's range $$H - L$$, divided by $$Divisor_n$$, above and below the
        previous close C, where $$Divisor_n$$ is 12, 6, 4 and 2 for $$n = 1$$, 2, 3 and 4:

        - Camarilla R_n = C + (H - L) * 1.1 / Divisor_n
        - Camarilla S_n = C - (H - L) * 1.1 / Divisor_n

        Ochoa (2010) reads the third levels as the levels where the price tends to reverse and the fourth as breakout
        levels: a price that moves beyond them is likely to keep going.

        The Woodie Pivot Points weight the previous close twice in the pivot, since the close is the price the period
        settled at, and place two levels of resistance and support around it.

        The formula for the Woodie Pivot Points starts from the pivot point, the average of the previous period's high
        H, low L and twice its close C:

        - Woodie P = (H + L + 2 * C) / 4

        The levels are those of the Classic Pivot Points around that pivot:

        - Woodie R_1 = 2 * Woodie P - L
        - Woodie S_1 = 2 * Woodie P - H
        - Woodie R_2 = Woodie P + (H - L)
        - Woodie S_2 = Woodie P - (H - L)

        They are read like the Classic Pivot Points; the pivot lies closer to the previous close.

        The DeMark Pivot Points of Tom DeMark (1994) weight the previous high, low or close twice depending on how the
        previous period closed relative to its open, and give a single level of resistance and support: the
        projected high and low of the period.

        The formula for the DeMark Pivot Points starts from the sum X of the previous period's high H, low L and close
        C, with the low counted twice after a close below the open O, the high twice after a close above it and the
        close twice otherwise:

        - DeMark X = H + 2 * L + C if C < O
        - DeMark X = 2 * H + L + C if C > O
        - DeMark X = H + L + 2 * C if C = O

        The pivot point is a quarter of X, and the levels mirror the previous low and high in half of X:

        - DeMark P = DeMark X / 4
        - DeMark R_1 = DeMark X / 2 - L
        - DeMark S_1 = DeMark X / 2 - H

        DeMark reads $$R_1$$ and $$S_1$$ as the projected high and low of the period: a period that moves beyond them
        breaks out of the range its predecessor implied.

        For more information, see the following sources:

        - Classic Pivot Points: Person, J.L. (2004). "A Complete Guide to Technical Trading Tactics." Wiley.
        - DeMark Pivot Points: DeMark, T.R. (1994). "The New Science of Technical Analysis." Wiley.
        - Classic Pivot Points, Camarilla Pivot Points: Ochoa, F. (2010). "Secrets of a Pivot Boss: Revealing Proven
        Methods for Profiting in the Market." 311 Publishing.

        Referenced against:
        - pandas-ta-classic, cpr (Classic Pivot Points, Fibonacci Pivot Points, Camarilla Pivot Points, Woodie Pivot Points): https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/trend/cpr.py#L76

        Shares similar logic:
        - finta, PIVOT (Classic Pivot Points): https://github.com/peerchemist/finta/blob/1.3/finta/finta.py#L1123
        - finta, PIVOT_FIB (Fibonacci Pivot Points): https://github.com/peerchemist/finta/blob/1.3/finta/finta.py#L1162

        Also known as:
        - Classic Pivot Points: pivot points, floor pivots, floor trader pivots, standard pivot points, central pivot
          range, CPR
        - Fibonacci Pivot Points: Fibonacci pivots
        - Camarilla Pivot Points: Camarilla pivots, Camarilla equation
        - Woodie Pivot Points: Woodie pivots, Woodie's pivot points
        - DeMark Pivot Points: DeMark pivots, Tom DeMark pivot points

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close", in which case the open, high and low prices are adjusted
                for dividends in the same way.
            method (str, optional): The pivots. Options are: "classic" (Classic Pivot Points),
                "fibonacci" (Fibonacci Pivot Points), "camarilla" (Camarilla Pivot Points), "woodie" (Woodie
                Pivot Points), "demark" (DeMark Pivot Points). Defaults to "classic".
            central_pivot_range (bool, optional): Whether to add the Top and Bottom Central Pivot.
                Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the Pivot Points.
                Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation.
                Defaults to 1.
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
            pd.Series or pd.DataFrame:
            Pivot Points: the pivot with resistance and support 1-3 (classic and Fibonacci), 1-4
            (Camarilla), 1-2 (Woodie) or 1 (DeMark), and the central pivots when asked for.

        Notes:
        - Every level comes from the previous period, so it is known at the open of the period.
        - The classic, Fibonacci, Camarilla and Woodie pivots and the central pivot range equal
          pandas-ta-classic's cpr; the classic and Fibonacci pivots also agree with finta's PIVOT and
          `PIVOT_FIB`, which add a fourth level. The Woodie pivot weights the previous close twice,
          as in pandas-ta-classic; some charting packages take the current open instead.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["EURUSD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        pivot_points = toolkit.technicals.get_pivot_points().xs("EURUSD", level=1, axis="columns")

        pivot_points.loc[:, ["Pivot Point", "Resistance 1", "Resistance 2", "Support 1", "Support 2"]].tail(5)
        ```

        Which returns:

        | Date       |   Pivot Point |   Resistance 1 |   Resistance 2 |   Support 1 |   Support 2 |
        |:-----------|--------------:|---------------:|---------------:|------------:|------------:|
        | 2025-12-26 |        1.1785 |         1.1793 |         1.1802 |      1.1777 |      1.1768 |
        | 2025-12-28 |        1.1776 |         1.1791 |         1.1812 |      1.1756 |      1.1741 |
        | 2025-12-29 |        1.1772 |         1.178  |         1.1794 |      1.1759 |      1.1751 |
        | 2025-12-30 |        1.177  |         1.1791 |         1.181  |      1.1752 |      1.1731 |
        | 2025-12-31 |        1.1757 |         1.1771 |         1.1793 |      1.1734 |      1.1721 |
        """
        self._check_arguments(period, close_column)
        check_period(
            period, ["intraday", "daily", "weekly", "monthly", "quarterly", "yearly"]
        )
        if period == "intraday":
            if self._historical_data[period].empty:
                raise InvalidArgumentError(
                    "Please define the 'intraday_period' parameter when initializing the Toolkit."
                )
            close_column = "Close"

        historical_data = self._get_historical_data(period, close_column)

        pivot_points = calculate_per_ticker(
            historical_data,
            ["High", "Low", close_column, "Open"],
            overlap_model.get_pivot_points,
            method=method,
            central_pivot_range=central_pivot_range,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=pivot_points,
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
    def get_support_resistance_levels(
        self,
        sensitivity: float = 0.05,
        period: str = "daily",
        close_column: str = "Adj Close",
        window: int = 14,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the support and resistance levels: the prices at which the prices repeatedly stopped falling
        (support) or rising (resistance).

        The Support and Resistance Levels are price levels where the price tends to stop and reverse. Support levels
        are the valleys where the price tends to stop going down and may start to go up: "floors" that the price has
        trouble falling below. Resistance levels are the peaks where the price tends to stop going up and may start
        to go down: "ceilings" that the price has trouble breaking through.

        The levels are found in two steps. The peaks (high points) and valleys (low points) of the closes are located
        over time, and since prices often stop at similar points several times, peaks and valleys close to each other
        are grouped into one level, which marks a key resistance or support level.

        The formula for the Support and Resistance Levels is as follows:

        - Peak = Close if Close > max(Close(t-i), Close(t+i))
        - Valley = Close if Close < min(Close(t-i), Close(t+i))
        - Distance = abs(Extreme - Existing Level) / abs(Existing Level)
        - Level = (Existing Level + Extreme) / 2 if Distance < Sensitivity
        - Level = Extreme if Distance >= Sensitivity

        Where a Peak is a close above every close within n periods before and after it, and a Valley a close below
        every one of them; the max and min run over i from 1 to n. Extreme is the Peak or Valley. An Extreme within
        the sensitivity of an Existing Level merges into it, otherwise it starts a new Level. $$Resistance(t)$$ is the
        most recent level from the peaks published up to t, and $$Support(t)$$ the same for the valleys, with each level
        published n periods after its peak or valley, when it is confirmed. Here Sensitivity is the `sensitivity`.

        Read a Resistance level above the price as a ceiling and a Support level below it as a floor: the nearer the
        price sits to a level, the more it is testing it. The value changes only when a new peak or valley is confirmed,
        and then only if that extreme starts a new level or merges into the current one. A higher sensitivity merges
        more peaks and valleys into one level, so it gives fewer levels.

        For more information, see the following sources:

        - Murphy, J.J. (1999). "Technical Analysis of the Financial Markets." New York Institute of Finance.

        Also known as: support and resistance zones, floors and ceilings.

        Args:
            sensitivity (float, optional): The sensitivity parameter to determine the significance of the peaks
                and valleys. A higher sensitivity value will result in fewer support and resistance levels
                being identified. Defaults to 0.05.
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close".
            window (int, optional): Number of periods for calculating support and resistance levels.
                The number of periods (time intervals) over which to calculate the support and resistance levels.
                Defaults to 14.
            rounding (int | None, optional): The number of decimals to round the results to.
                If None, the rounding value specified during the initialization of the Toolkit instance will be used.
                Defaults to None.
            growth (bool, optional): Whether to calculate the growth of the levels.
                Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation.
                Defaults to 1.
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
           pd.Series or pd.DataFrame: The support and resistance levels for each asset.

        Raises:
            ValueError: If the specified `period` is not one of the valid options.

        Notes:
        - Close is the `close_column`, the Adj Close by default (the Close for intraday data).
        - A level is only identified on the handful of dates where a new local maximum or minimum
          is confirmed. The result is forward-filled so every date shows the most recently
          confirmed level (NaN before the first level is confirmed for that asset).
        - Levels are identified with a centred pivot window, which cannot confirm an extreme
          until `window` further periods have printed without exceeding it. Every level is
          therefore published with a confirmation lag of exactly `window` periods, and the
          series is append-only: a value read at any date is exactly the value that was
          available at that date, so the output is safe to use in a backtest.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["GCUSD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_support_resistance_levels().xs("GCUSD", level=1, axis="columns").tail(5)
        ```

        Which returns:

        | Date       |   Resistance |   Support |
        |:-----------|-------------:|----------:|
        | 2025-12-26 |       4359.4 |    3960.5 |
        | 2025-12-28 |       4359.4 |    3960.5 |
        | 2025-12-29 |       4359.4 |    3960.5 |
        | 2025-12-30 |       4359.4 |    3960.5 |
        | 2025-12-31 |       4359.4 |    3960.5 |
        """
        self._check_arguments(period, close_column, window=window)
        check_period(
            period, ["intraday", "daily", "weekly", "monthly", "quarterly", "yearly"]
        )
        if period == "intraday":
            if self._historical_data[period].empty:
                raise InvalidArgumentError(
                    "Please define the 'intraday_period' parameter when initializing the Toolkit."
                )
            close_column = "Close"

        historical_data = self._historical_data[period]

        support_resistance_levels_df = calculate_per_ticker(
            historical_data,
            [close_column],
            overlap_model.get_support_resistance_levels,
            window=window,
            sensitivity=sensitivity,
        )

        return finalize_dataset(
            dataset=support_resistance_levels_df,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_fibonacci_retracement_levels(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        window: int = 14,
        levels: list[float] | None = None,
        trend: str = "uptrend",
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the Fibonacci Retracement Levels: the prices at the Fibonacci ratios of the range between the high
        and the low, where a pullback may find support or resistance.

        Fibonacci Retracement Levels are horizontal price levels, derived from ratios found in the Fibonacci
        sequence, that traders watch as potential support (during a pullback within an uptrend) or resistance (during
        a bounce within a downtrend) zones. They measure how much of a move the price gives back: a pullback that
        stops at one of the ratios is taken as a sign that the trend resumes.

        The formula for the Fibonacci Retracement Levels is as follows:

        - Uptrend Level = High - Ratio * (High - Low)
        - Downtrend Level = Low + Ratio * (High - Low)

        Where High and Low are the swing high and swing low, the highest high and the lowest low over the last n periods,
        14 by default, and Ratio a Fibonacci ratio: 0, 0.236, 0.382, 0.5, 0.618, 0.786 and 1 by default. The Uptrend Level
        retraces down from the high and the Downtrend Level up from the low. With the dividend-adjusted close, the high
        and the low are adjusted by the same factor.

        The ratios come from the Fibonacci sequence, in which each number is the sum of the two before it: the ratio of a
        number to the next tends to 0.618, to the one after to 0.382, and to the one after that to 0.236. A 38.2%
        retracement in an uptrend means the price gave back 38.2% of the rise from the swing low to the swing high, a
        shallow pullback; a retracement beyond 61.8% is read as a trend in doubt, and one through the low as the end of
        it. Murphy (1999) treats them alongside the percentage retracements of Dow Theory, which include the 50% level.

        The levels rest on the choice of the swing high and low, and a rolling window of the highest high and lowest low
        is only one such choice: a different window gives different levels, and the levels move whenever a new extreme
        enters or an old one leaves it. With seven levels spread across the range, the price is always close to one of
        them, so a reversal near a level is easy to find after the fact. There is no evidence in the sources cited here
        that the Fibonacci ratios hold better than any other fractions; the levels work to the extent that many traders
        watch them. The Pivot Points and the support and resistance levels are other ways to draw horizontal levels, and
        the Donchian Channels use the same extremes as a channel.

        For more information, see the following book:

        - Murphy, J.J. (1999). "Technical Analysis of the Financial Markets." New York Institute of Finance.

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close".
            window (int, optional): The number of periods over which the rolling swing high
                (maximum) and swing low (minimum) are determined. Defaults to 14.
            levels (list[float] | None, optional): The Fibonacci ratios to calculate levels for.
                Defaults to the standard [0.0, 0.236, 0.382, 0.5, 0.618, 0.786, 1.0].
            trend (str, optional): The direction of the prior move. Options are: "uptrend" (levels measured down
                from the high — the conventional direction, used when a prior move was up and price is now
                pulling back), "downtrend" (levels measured up from the low, used when a prior move was down and
                price is now bouncing). Defaults to "uptrend".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the retracement levels.
                Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation.
                Defaults to 1.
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
            pd.Series or pd.DataFrame: Fibonacci Retracement Levels, one column per ratio in
            `levels`, labelled by the ratio expressed as a percentage (e.g. "23.6%").

        Raises:
            ValueError: If the specified `period` is not one of the valid options, or if `trend`
                is not "uptrend" or "downtrend".

        Notes:
        - The 50% level is not actually a Fibonacci ratio. It is included purely by long-standing
          market convention, based on the Dow Theory observation that markets often retrace
          about half of a prior move.
        - The 78.6% level is the square root of 0.618, not a ratio drawn directly from the
          Fibonacci sequence itself (unlike 23.6%, 38.2% and 61.8%, which are).
        - The columns sort lexicographically by their label (so "100.0%" sorts right after
          "0.0%", ahead of "23.6%"), matching the sorting convention used by every other
          multi-column indicator in this module (e.g. Pivot Points' Resistance/Support levels).
        - There is no single canonical academic paper behind Fibonacci Retracement Levels — the
          indicator is a practitioner tool derived from the Fibonacci sequence's ratios rather
          than a published financial model. The standard textbook treatment is Murphy, J.J.
          (1999). "Technical Analysis of the Financial Markets." New York Institute of Finance.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["BTCUSD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_fibonacci_retracement_levels().xs("BTCUSD", level=1, axis="columns").tail(5)
        ```

        Which returns:

        | Date       |    0.0% |   100.0% |   23.6% |   38.2% |   50.0% |   61.8% |   78.6% |
        |:-----------|--------:|---------:|--------:|--------:|--------:|--------:|--------:|
        | 2025-12-27 | 90541.8 |    84400 | 89092.3 | 88195.6 | 87470.9 | 86746.2 | 85714.3 |
        | 2025-12-28 | 90541.8 |    84400 | 89092.3 | 88195.6 | 87470.9 | 86746.2 | 85714.3 |
        | 2025-12-29 | 90541.8 |    84400 | 89092.3 | 88195.6 | 87470.9 | 86746.2 | 85714.3 |
        | 2025-12-30 | 90541.8 |    84400 | 89092.3 | 88195.6 | 87470.9 | 86746.2 | 85714.3 |
        | 2025-12-31 | 90541.8 |    84400 | 89092.3 | 88195.6 | 87470.9 | 86746.2 | 85714.3 |
        """
        self._check_arguments(period, close_column, window=window)
        check_period(
            period, ["intraday", "daily", "weekly", "monthly", "quarterly", "yearly"]
        )
        if period == "intraday":
            if self._historical_data[period].empty:
                raise InvalidArgumentError(
                    "Please define the 'intraday_period' parameter when initializing the Toolkit."
                )
            close_column = "Close"

        historical_data = self._get_historical_data(period, close_column)

        fibonacci_retracement_levels = calculate_per_ticker(
            historical_data,
            ["High", "Low"],
            lambda high, low: overlap_model.get_fibonacci_retracement_levels(
                high.rolling(window=window).max(),
                low.rolling(window=window).min(),
                levels=levels,
                trend=trend,
            ),
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=fibonacci_retracement_levels,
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
    def get_guppy_multiple_moving_averages(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        short_windows: list[int] | None = None,
        long_windows: list[int] | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate Daryl Guppy's Multiple Moving Averages (GMMA), whose spread and order show the strength of the
        traders' and the investors' trend.

        The Guppy Multiple Moving Averages are two groups of Exponential Moving Averages: a short
        group of 3 to 15 periods that follows the traders, and a long group of 30 to 60 periods
        that follows the investors. A trend is up when the short group lies above the long group
        and down when it lies below, and a change of trend shows where the groups cross.

        The formula for the Guppy Multiple Moving Averages is as follows:

        - Short EMA_n = EMA(Close, n)
        - Long EMA_n = EMA(Close, n)
        - Short Group Spread = max(Short EMA_n) - min(Short EMA_n)
        - Long Group Spread = max(Long EMA_n) - min(Long EMA_n)
        - Group Spread = mean(Short EMA_n) - mean(Long EMA_n)

        Where $$Short EMA_n$$ runs for n in 3, 5, 8, 10, 12 and 15 and $$Long EMA_n$$ for n in 30, 35, 40, 45, 50 and 60;
        the max, min and mean run over the six EMAs of a group.

        Guppy reads the spread within each group as the conviction of that group: a long group
        that widens confirms the trend, one that compresses warns that the investors are changing
        their minds, and a short group that compresses near the long group marks a pause in which
        the traders test the trend. The Group Spread is positive when the short group lies above
        the long group, and its sign changes where the groups cross.

        For more information, see the following sources:

        - Guppy, D. (2004). "Trend Trading: A Seven-Step Approach to Success." Wiley.

        Referenced against:
        - TTR (R), GMMA: https://github.com/joshuaulrich/TTR/blob/v0.24.4/R/GMMA.R#L55

        Also known as: GMMA, Guppy multiple moving average, Guppy ribbons.

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close".
            short_windows (list[int] | None, optional): The windows of the short group. Defaults to
                None, which uses Guppy's 3, 5, 8, 10, 12 and 15.
            long_windows (list[int] | None, optional): The windows of the long group. Defaults to
                None, which uses Guppy's 30, 35, 40, 45, 50 and 60.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the indicator values.
                Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation.
                Defaults to 1.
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
            pd.Series or pd.DataFrame: The short EMAs ("Short EMA 3" and on), the long EMAs ("Long
            EMA 30" and on), the Short Group Spread, the Long Group Spread and the Group Spread, in
            price units.

        Notes:
        - The averages are exponential moving averages, seeded with the
          simple average of their first `n` prices, and equal TTR's GMMA. The spreads start once
          every average of their groups has started; TTR's GMMA returns the averages only.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        guppy = toolkit.technicals.get_guppy_multiple_moving_averages()

        guppy.xs("AAPL", level=1, axis="columns").iloc[:, [0, 11, 12, 13, 14]].tail(5)
        ```

        Which returns:

        | Date       |   Short EMA 3 |   Long EMA 60 |   Short Group Spread |   Long Group Spread |   Group Spread |
        |:-----------|--------------:|--------------:|---------------------:|--------------------:|---------------:|
        | 2025-12-24 |       272.079 |       265.43  |               1.4554 |              6.9689 |         3.2856 |
        | 2025-12-26 |       272.265 |       265.66  |               1.1666 |              6.742  |         3.1498 |
        | 2025-12-29 |       272.537 |       265.894 |               0.9006 |              6.5339 |         3.0817 |
        | 2025-12-30 |       272.335 |       266.099 |               0.8491 |              6.3103 |         2.8482 |
        | 2025-12-31 |       271.625 |       266.257 |               1.2684 |              6.056  |         2.4064 |
        """
        self._check_arguments(period, close_column)
        check_period(
            period, ["intraday", "daily", "weekly", "monthly", "quarterly", "yearly"]
        )
        if period == "intraday":
            if self._historical_data[period].empty:
                raise InvalidArgumentError(
                    "Please define the 'intraday_period' parameter when initializing the Toolkit."
                )
            close_column = "Close"

        historical_data = self._historical_data[period]

        guppy_multiple_moving_averages = calculate_per_ticker(
            historical_data,
            [close_column],
            overlap_model.get_guppy_multiple_moving_averages,
            short_windows,
            long_windows,
        ).loc[self._start_date : self._end_date]

        # The columns per ticker come back sorted by name, which puts "Short EMA 10" before
        # "Short EMA 3": the averages go back to the order of their windows.
        guppy_multiple_moving_averages = guppy_multiple_moving_averages[
            [
                f"Short EMA {window}"
                for window in short_windows or overlap_model.GUPPY_SHORT_WINDOWS
            ]
            + [
                f"Long EMA {window}"
                for window in long_windows or overlap_model.GUPPY_LONG_WINDOWS
            ]
            + ["Short Group Spread", "Long Group Spread", "Group Spread"]
        ]

        return finalize_dataset(
            dataset=guppy_multiple_moving_averages,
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
    def get_williams_alligator(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        jaw_window: int = 13,
        teeth_window: int = 8,
        lips_window: int = 5,
        jaw_shift: int = 8,
        teeth_shift: int = 5,
        lips_shift: int = 3,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate Bill Williams' Alligator and Gator Oscillator: three smoothed averages of the median price, shifted
        forward, whose order and spread show whether a trend is forming (the alligator eats) or not (it sleeps).

        The Alligator of Williams (1995) consists of three smoothed moving averages (Wilder's smoothing) of the median
        price, each moved forward by a number of periods: the Jaw (13 periods, shifted 8), the Teeth (8, shifted 5)
        and the Lips (5, shifted 3). When the lines are intertwined the market has no trend and the alligator
        sleeps; when they fan out in the order Lips, Teeth, Jaw, a trend is under way and it eats. The Gator
        Oscillator shows the same as two histograms: the distance between the Jaw and the Teeth above zero and the
        distance between the Teeth and the Lips below.

        The formula for the Alligator is as follows:

        - Median Price = (High + Low) / 2
        - Jaw = SMMA(Median Price, n_jaw)
        - Teeth = SMMA(Median Price, n_teeth)
        - Lips = SMMA(Median Price, n_lips)
        - Gator Upper = abs(Jaw - Teeth)
        - Gator Lower = -abs(Teeth - Lips)

        Where SMMA is Wilder's smoothed moving average, and the Jaw, Teeth and Lips are then each shifted forward by their
        own number of periods. Here $$n_jaw$$ is the `jaw_window`, $$n_teeth$$ the `teeth_window` and $$n_lips$$ the
        `lips_window`.

        The Jaw, Teeth and Lips read as a set: lines intertwined and close together mean no trend, and lines fanning out
        in the order Lips, Teeth, Jaw mean a trend is under way. Gator Upper bars growing above zero show the Jaw and
        Teeth opening up, and Gator Lower bars growing below zero show the Teeth and Lips opening up. Because each
        shifted line reflects the average some periods back, read the lines as a whole rather than as a crossover
        signal.

        For more information, see the following sources:

        - Williams, B. (1995). "Trading Chaos: Applying Expert Techniques to Maximize Your Profits." John Wiley &
          Sons.
        - Williams, B. & Gregory-Williams, J. (2004). "Trading Chaos." 2nd ed. John Wiley & Sons.

        Referenced against:
        - pandas-ta, alligator: https://github.com/twopirllc/pandas-ta/blob/0.4.71b0/pandas_ta/overlap/alligator.py#L11

        Also known as: Alligator, Williams Alligator, Gator Oscillator, jaw, teeth, lips.

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close", in which case the high and low prices are adjusted for dividends in the
                same way.
            jaw_window (int, optional): The number of periods of the Jaw. Defaults to 13.
            teeth_window (int, optional): The number of periods of the Teeth. Defaults to 8.
            lips_window (int, optional): The number of periods of the Lips. Defaults to 5.
            jaw_shift (int, optional): The number of periods the Jaw is shifted forward. Defaults to 8.
            teeth_shift (int, optional): The number of periods the Teeth are shifted forward. Defaults to 5.
            lips_shift (int, optional): The number of periods the Lips are shifted forward. Defaults to 3.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the Alligator.
                Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation.
                Defaults to 1.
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
            pd.DataFrame or pd.Series: The Jaw, Teeth and Lips in price units and the Gator Upper and Gator Lower
            histograms.

        Notes:
        - The shift moves each line forward in time, so the value on a date is the average up to that many periods
          before it: no later prices are used. Williams draws the lines that many periods into the future on a
          chart; the periods after the last price are left out.
        - Before the shift, the lines equal pandas-ta's alligator of the median price, which leaves the shift to the
          user and smooths the close by default.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_williams_alligator().xs("AAPL", level=1, axis="columns").tail(5)
        ```

        Which returns:

        | Date       |   Gator Lower |   Gator Upper |     Jaw |    Lips |   Teeth |
        |:-----------|--------------:|--------------:|--------:|--------:|--------:|
        | 2025-12-24 |       -1.8945 |        1.4677 | 274.112 | 273.685 | 275.579 |
        | 2025-12-26 |       -1.603  |        0.5797 | 274.221 | 273.198 | 274.801 |
        | 2025-12-29 |       -1.7878 |        0.2601 | 274.104 | 272.576 | 274.364 |
        | 2025-12-30 |       -1.3409 |        0.0403 | 274.015 | 272.634 | 273.975 |
        | 2025-12-31 |       -0.7493 |        0.1673 | 273.656 | 272.74  | 273.489 |
        """
        self._check_arguments(
            period,
            close_column,
            jaw_window=jaw_window,
            teeth_window=teeth_window,
            lips_window=lips_window,
        )
        for name, shift in (
            ("jaw_shift", jaw_shift),
            ("teeth_shift", teeth_shift),
            ("lips_shift", lips_shift),
        ):
            if shift < 0:
                raise InvalidArgumentError(
                    f"{name} must be at least 0, not {shift}. Please pass a shift of 0 or more periods."
                )
        check_period(
            period, ["intraday", "daily", "weekly", "monthly", "quarterly", "yearly"]
        )
        if period == "intraday":
            if self._historical_data[period].empty:
                raise InvalidArgumentError(
                    "Please define the 'intraday_period' parameter when initializing the Toolkit."
                )
            close_column = "Close"

        historical_data = self._get_historical_data(period, close_column)

        williams_alligator = calculate_per_ticker(
            historical_data,
            ["High", "Low"],
            overlap_model.get_williams_alligator,
            jaw_window,
            teeth_window,
            lips_window,
            jaw_shift,
            teeth_shift,
            lips_shift,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=williams_alligator,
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
