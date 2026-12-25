"""Cycle Module"""

__docformat__ = "google"

from typing import Literal

import pandas as pd

from financetoolkit.helpers import handle_portfolio
from financetoolkit.technicals.cycle import cycle_model
from financetoolkit.technicals.helpers import (
    calculate_per_ticker,
    report_missing_values,
)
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


@report_missing_values
@filter_shown_columns
@track_sources
class CycleTechnicals:
    """
    Cycle indicators of John Ehlers: those built on his Hilbert transform (the dominant cycle period and phase, the
    phasor components, the sine wave and the MESA Sine Wave, the trend vs cycle mode and the MESA adaptive moving
    average, MAMA and FAMA) and his filters and cycle oscillators (the Swiss Army Knife filters, the Even Better
    Sinewave, the Detrended Synthetic Price and the Center of Gravity Oscillator). His instantaneous trendline and
    SuperSmoother filter are methods of the moving average and his Laguerre RSI a method of the relative strength index,
    which the cycle indicators includes.

    The indicators are John Ehlers' (his books MESA and Trading Market Cycles, 1992, Rocket Science for Traders,
    2001, Cybernetic Analysis for Stocks and Futures, 2004, and Cycle Analytics for Traders, 2013, and his articles
    in Technical Analysis of Stocks & Commodities). The Hilbert transform indicators are referenced against TA-Lib's
    HT functions and MAMA (Mario Fortier), whose start and lookback they share, and the filters and oscillators
    against TA-Lib, pandas-ta-classic and Tulip Indicators.
    """

    @handle_errors
    def collect_cycle_indicators(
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
        Collect the cycle indicators of every ticker in one table: the length, phase and turning points of the
        cycles in the prices.

        Cycle indicators treat the price as a mix of a trend and of waves that repeat over a number of periods. Most
        of them come from John Ehlers, who applied digital signal processing to markets: they measure the length of
        the dominant cycle, where the price stands within it, whether the market trends or cycles, and filter the
        price so that only the cycles of interest remain. Ehlers designed them to adapt to the cycle actually
        present, so that they mark turning points with less lag than an oscillator with a fixed window.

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
            pd.Series or pd.DataFrame: Cycle indicators calculated based on the specified parameters.

        Notes:
        - The method calculates the cycle indicators for each asset in the Toolkit instance.
        - The Hilbert transform indicators adapt to the dominant cycle of the price and the filters and
          oscillators use their own default windows, so `window` is left unused.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.collect_cycle_indicators().xs("AAPL", level=1, axis="columns")
        ```

        Which returns:

        | Date       |   Hilbert Dominant Cycle Period |   Hilbert Dominant Cycle Phase |   Hilbert In Phase |   Hilbert Quadrature |   Hilbert Sine |   Hilbert Lead Sine |   Hilbert Trend Mode |   Hilbert Instantaneous Trendline |   MESA Adaptive Moving Average (MAMA) |   Following Adaptive Moving Average (FAMA) |   Swiss Army Knife Filter |   SuperSmoother Filter |   Even Better Sinewave |   Detrended Synthetic Price |   MESA Sine Wave Sine |   MESA Sine Wave Lead Sine |   Center of Gravity Oscillator |   Center of Gravity Trigger |   Laguerre RSI |
        |:-----------|--------------------------------:|-------------------------------:|-------------------:|---------------------:|---------------:|--------------------:|---------------------:|----------------------------------:|--------------------------------------:|-------------------------------------------:|--------------------------:|-----------------------:|-----------------------:|----------------------------:|----------------------:|---------------------------:|-------------------------------:|----------------------------:|---------------:|
        | 2025-12-17 |                         18.3901 |                       282.339  |            -2.1962 |               4.3125 |        -0.9769 |             -0.5397 |                    0 |                           276.437 |                               276.673 |                                    273.841 |                   -2.8349 |                274.241 |                -0.9054 |                     -1.3767 |               -0.7739 |                    -0.0994 |                        -5.5219 |                     -5.5285 |         0      |
        | 2025-12-18 |                         18.2309 |                       303.757  |            -0.8122 |               1.9647 |        -0.8314 |             -0.195  |                    1 |                           276.799 |                               276.073 |                                    273.964 |                   -2.5273 |                272.939 |                -0.9568 |                     -1.5143 |               -0.6032 |                     0.1375 |                        -5.5252 |                     -5.5219 |         0      |
        | 2025-12-19 |                         18.064  |                       -35.1903 |            -0.6121 |              -1.6204 |        -0.5763 |              0.1704 |                    1 |                           276.957 |                               274.397 |                                    274.072 |                   -2.0487 |                272.161 |                -0.9881 |                     -1.2741 |               -0.2922 |                     0.4696 |                        -5.5254 |                     -5.5252 |         0      |
        | 2025-12-22 |                         17.9853 |                       -17.9254 |            -2.3867 |              -3.8683 |        -0.3078 |              0.4551 |                    1 |                           276.873 |                               274.178 |                                    274.075 |                   -1.347  |                271.642 |                -0.9995 |                     -1.4735 |                0.1788 |                     0.8222 |                        -5.5263 |                     -5.5254 |         0      |
        | 2025-12-23 |                         18.0561 |                        -3.6741 |            -3.886  |              -1.9043 |        -0.0641 |              0.6603 |                    1 |                           276.637 |                               274.04  |                                    274.074 |                   -0.5972 |                271.196 |                -0.9999 |                     -1.2831 |                0.8774 |                     0.9597 |                        -5.5259 |                     -5.5263 |         0      |
        | 2025-12-24 |                         18.3028 |                         9.1698 |            -4.0015 |              -0.3152 |         0.1594 |              0.8108 |                    1 |                           276.361 |                               273.981 |                                    274.072 |                    0.2127 |                271.251 |                -0.9962 |                     -0.8825 |                0.6824 |                    -0.0344 |                        -5.519  |                     -5.5259 |         0.1145 |
        | 2025-12-26 |                         18.6492 |                        13.3466 |            -4.0726 |               2.8793 |         0.2308 |              0.8512 |                    0 |                           276.11  |                               273.904 |                                    274.067 |                    1.0468 |                271.629 |                -0.9816 |                     -0.6725 |                0.9729 |                     0.5244 |                        -5.5128 |                     -5.519  |         0.1222 |
        | 2025-12-29 |                         18.9902 |                        23.5747 |            -1.6754 |               4.2075 |         0.3999 |              0.9309 |                    0 |                           275.772 |                               273.85  |                                    274.062 |                    1.7167 |                272.038 |                -0.9626 |                     -0.4628 |                0.3714 |                    -0.3939 |                        -5.5043 |                     -5.5128 |         0.203  |
        | 2025-12-30 |                         19.3292 |                        29.9641 |            -1.2128 |               1.7906 |         0.4995 |              0.9658 |                    1 |                           275.284 |                               272.991 |                                    273.794 |                    2.1545 |                272.316 |                -0.9522 |                     -0.423  |               -0.6187 |                    -0.993  |                        -5.4973 |                     -5.5043 |         0.2628 |
        | 2025-12-31 |                         19.6066 |                        33.1911 |            -0.9892 |               3.5115 |         0.5474 |              0.9788 |                    1 |                           274.885 |                               272.887 |                                    273.772 |                    2.3417 |                272.229 |                -0.9772 |                     -0.5599 |               -0.7431 |                    -0.0523 |                        -5.4957 |                     -5.4973 |         0.3273 |
        """
        self._check_arguments(period, close_column, window=window)
        check_period(
            period, ["intraday", "daily", "weekly", "monthly", "quarterly", "yearly"]
        )
        if period == "intraday" and self._historical_data[period].empty:
            raise InvalidArgumentError(
                "Please define the 'intraday_period' parameter when initializing the Toolkit."
            )

        cycle_indicators: dict = {}

        cycle_indicators["Hilbert Dominant Cycle Period"] = (
            self.get_hilbert_dominant_cycle_period(
                period=period, close_column=close_column
            )
        )
        cycle_indicators["Hilbert Dominant Cycle Phase"] = (
            self.get_hilbert_dominant_cycle_phase(
                period=period, close_column=close_column
            )
        )

        phasor_components = self.get_hilbert_phasor_components(
            period=period, close_column=close_column
        )
        cycle_indicators["Hilbert In Phase"] = phasor_components["In Phase"]
        cycle_indicators["Hilbert Quadrature"] = phasor_components["Quadrature"]

        sine_wave = self.get_hilbert_sine_wave(period=period, close_column=close_column)
        cycle_indicators["Hilbert Sine"] = sine_wave["Sine"]
        cycle_indicators["Hilbert Lead Sine"] = sine_wave["Lead Sine"]

        cycle_indicators["Hilbert Trend Mode"] = self.get_hilbert_trend_mode(
            period=period, close_column=close_column
        )
        cycle_indicators["Hilbert Instantaneous Trendline"] = self.get_moving_average(
            period=period, close_column=close_column, method="hilbert_trendline"
        )

        mesa_adaptive_moving_average = self.get_mesa_adaptive_moving_average(
            period=period, close_column=close_column
        )
        cycle_indicators["MESA Adaptive Moving Average (MAMA)"] = (
            mesa_adaptive_moving_average["MAMA"]
        )
        cycle_indicators["Following Adaptive Moving Average (FAMA)"] = (
            mesa_adaptive_moving_average["FAMA"]
        )

        cycle_indicators["Swiss Army Knife Filter"] = self.get_swiss_army_knife_filter(
            period=period, close_column=close_column
        )
        cycle_indicators["SuperSmoother Filter"] = self.get_moving_average(
            period=period, close_column=close_column, method="super_smoother"
        )
        cycle_indicators["Even Better Sinewave"] = self.get_even_better_sinewave(
            period=period, close_column=close_column
        )
        cycle_indicators["Detrended Synthetic Price"] = (
            self.get_detrended_synthetic_price(period=period, close_column=close_column)
        )

        mesa_sine_wave = self.get_hilbert_sine_wave(
            period=period, close_column=close_column, method="mesa"
        )
        cycle_indicators["MESA Sine Wave Sine"] = mesa_sine_wave["Sine"]
        cycle_indicators["MESA Sine Wave Lead Sine"] = mesa_sine_wave["Lead Sine"]

        center_of_gravity = self.get_center_of_gravity_oscillator(
            period=period, close_column=close_column
        )
        cycle_indicators["Center of Gravity Oscillator"] = center_of_gravity[
            "Center of Gravity"
        ]
        cycle_indicators["Center of Gravity Trigger"] = center_of_gravity["Trigger"]

        cycle_indicators["Laguerre RSI"] = self.get_relative_strength_index(
            period=period, close_column=close_column, method="laguerre"
        )

        cycle_collection = pd.concat(cycle_indicators, axis=1)

        cycle_collection = apply_rounding(
            cycle_collection,
            rounding if rounding is not None else self._rounding,
        ).loc[self._start_date : self._end_date]

        if growth:
            cycle_collection = calculate_growth(
                dataset=cycle_collection,
                lag=lag,
                rounding=rounding if rounding is not None else self._rounding,
                axis="index",
            )

        if standardize:
            cycle_collection = calculate_standardization(
                dataset=cycle_collection,
                rounding=rounding if rounding is not None else self._rounding,
                axis="rows",
            )

        if len(self._tickers) == 1:
            return cycle_collection.xs(self._tickers[0], level=1, axis="columns")

        return cycle_collection

    @handle_portfolio
    @handle_errors
    def get_hilbert_dominant_cycle_period(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the Hilbert Transform Dominant Cycle Period (`HT_DCPERIOD`): the length, in periods, of the main
        cycle in the prices.

        The dominant cycle period is the length, in periods, of the cycle that dominates the price,
        measured with Ehlers' homodyne discriminator. The smoothed and detrended price is split by the
        Hilbert transform into an in-phase and a quadrature component, the two sides of an analytic
        signal whose angle advances 360 degrees per cycle. Multiplying the signal with that of the
        period before gives the change of the angle per period, and 360 degrees divided by that change
        is the period of the cycle. A short period means the price swings quickly, a long one that it
        moves in slow waves or trends.

        The formula for the Hilbert Transform Dominant Cycle Period is as follows:

        - Smooth = (4 * Price + 3 * Price(t-1) + 2 * Price(t-2) + Price(t-3)) / 10
        - H(x) = (0.0962 * x + 0.5769 * x(t-2) - 0.5769 * x(t-4) - 0.0962 * x(t-6)) *
          (0.075 * Period(t-1) + 0.54)
        - I_2 = 0.2 * (I_1 - H(Q_1)) + 0.8 * I_2(t-1)
        - Q_2 = 0.2 * (Q_1 + H(I_1)) + 0.8 * Q_2(t-1)
        - Re = 0.2 * (I_2 * I_2(t-1) + Q_2 * Q_2(t-1)) + 0.8 * Re(t-1)
        - Im = 0.2 * (I_2 * Q_2(t-1) - Q_2 * I_2(t-1)) + 0.8 * Im(t-1)
        - Raw Period = 360 / arctan(Im / Re)
        - Period = 0.2 * Bounded Period + 0.8 * Period(t-1)
        - Dominant Cycle Period = 0.33 * Period + 0.67 * Dominant Cycle Period(t-1)

        Where Price is the close, $$x(t-k)$$ the value of x k periods ago and H the Hilbert transform, whose bandwidth
        follows the Period of the period before. The Detrender is $$H(Smooth)$$, $$Q_1$$ is $$H(Detrender)$$ and $$I_1$$
        is the Detrender of three periods ago. Angles are in degrees. The Raw Period keeps the value of the period before
        while Im or Re is zero, and the Bounded Period is the Raw Period limited to between 0.67 and 1.5 times the Period
        of the period before and then to between 6 and 50.

        A short Dominant Cycle Period means the price swings quickly and a long one that it moves in slow waves or
        trends. The period follows the rhythm of the price rather than a setting, so compare it with the price's own
        swings. It is bounded between 6 and 50 periods, so a value that stays at either bound means the cycle lies
        outside the range the filter measures.

        For more information, see the following sources:

        - Ehlers, J.F. (2001). "Rocket Science for Traders: Digital Signal Processing Applications."
          John Wiley & Sons.

        Referenced against:
        - TA-Lib, HT_DCPERIOD: https://ta-lib.org/functions/ht_dcperiod.html

        Shares similar logic:
        - pandas-ta-classic, ht_dcperiod: https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/cycles/ht_dcperiod.py#L14

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the dominant cycle period.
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
            pd.DataFrame or pd.Series: The dominant cycle period in periods.

        Notes:
        - Equals TA-Lib's `HT_DCPERIOD` and pandas-ta-classic's `ht_dcperiod`.
        - The recursion starts from zero on the 12th period of each ticker's own history, as in TA-Lib,
          and the first 32 periods (TA-Lib's lookback) are NaN.
        - The Hilbert transform and the homodyne discriminator are shared with the other Hilbert Transform
          indicators and MAMA.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_hilbert_dominant_cycle_period().tail(5)
        ```

        Which returns:

        | Date       |    AAPL |    MSFT |   Benchmark |
        |:-----------|--------:|--------:|------------:|
        | 2025-12-24 | 18.3028 | 16.1896 |     18.5522 |
        | 2025-12-26 | 18.6492 | 15.902  |     19.001  |
        | 2025-12-29 | 18.9902 | 15.6336 |     19.0715 |
        | 2025-12-30 | 19.3292 | 15.4975 |     18.9697 |
        | 2025-12-31 | 19.6066 | 15.3876 |     18.9366 |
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

        dominant_cycle_period = calculate_per_ticker(
            historical_data,
            [close_column],
            cycle_model.get_hilbert_dominant_cycle_period,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=dominant_cycle_period,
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
    def get_hilbert_dominant_cycle_phase(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the Hilbert Transform Dominant Cycle Phase (`HT_DCPHASE`): where the prices are within their main
        cycle, in degrees.

        The dominant cycle phase is the position of the price within its dominant cycle, in degrees.
        It is the angle of the discrete Fourier transform of the smoothed price over exactly one dominant
        cycle period, corrected for the lag of the smoothing. The phase advances by about 360 degrees
        divided by the period each period while the price cycles, and barely moves (or moves backwards)
        while it trends. It runs from -45 to 315 degrees and wraps around once per cycle.

        The formula for the Hilbert Transform Dominant Cycle Phase is as follows:

        - Smooth = (4 * Price + 3 * Price(t-1) + 2 * Price(t-2) + Price(t-3)) / 10
        - Real = sum(i=0..N-1, sin(360 * i / N) * Smooth(t-i))
        - Imag = sum(i=0..N-1, cos(360 * i / N) * Smooth(t-i))
        - Angle = arctan(Real / Imag)
        - Dominant Cycle Phase = Angle + 90 + 360 / Dominant Cycle Period if Imag >= 0
        - Dominant Cycle Phase = Angle + 270 + 360 / Dominant Cycle Period if Imag < 0

        Where Price is the close and $$x(t-k)$$ the value of x k periods ago. The Dominant Cycle Period is the Hilbert
        Transform Dominant Cycle Period, measured from the Smooth price with Ehlers' homodyne discriminator in the steps
        of that indicator, and N is the Dominant Cycle Period rounded to the nearest whole period. Angles are in degrees.
        When Imag is zero the Angle is the Angle of the period before plus $$90 * sign(Real)$$, and the Dominant Cycle
        Phase is reduced by 360 when it is above 315.

        The sine of the phase is the Hilbert sine wave, so a phase near 90 degrees marks the top of the cycle and one
        near 270 (or -90) degrees its bottom. A phase that advances steadily shows a market in a cycle, where
        oscillators work; a phase that stalls or runs backwards shows the cycle giving way to a trend.

        For more information, see the following sources:

        - Ehlers, J.F. (2001). "Rocket Science for Traders: Digital Signal Processing Applications."
          John Wiley & Sons.

        Referenced against:
        - TA-Lib, HT_DCPHASE: https://ta-lib.org/functions/ht_dcphase.html

        Shares similar logic:
        - pandas-ta-classic, ht_dcphase: https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/cycles/ht_dcphase.py#L14

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the dominant cycle phase.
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
            pd.DataFrame or pd.Series: The dominant cycle phase in degrees.

        Notes:
        - Equals TA-Lib's `HT_DCPHASE` and pandas-ta-classic's `ht_dcphase`, in degrees as in TA-Lib and Ehlers
          (multiply by $$pi / 180$$ for radians).
        - The recursion starts from zero on the 37th period of each ticker's own history, as in TA-Lib,
          and the first 63 periods (TA-Lib's lookback) are NaN.
        - The phase is an angle that wraps from 315 to -45 degrees, so its growth and its standardized
          values jump at every new cycle.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_hilbert_dominant_cycle_phase().tail(5)
        ```

        Which returns:

        | Date       |    AAPL |     MSFT |   Benchmark |
        |:-----------|--------:|---------:|------------:|
        | 2025-12-24 |  9.1698 |  54.627  |    -17.3216 |
        | 2025-12-26 | 13.3466 |  80.4208 |     37.7222 |
        | 2025-12-29 | 23.5747 | 104.685  |     74.4394 |
        | 2025-12-30 | 29.9641 | 136.968  |     97.2947 |
        | 2025-12-31 | 33.1911 | 164.331  |    115.377  |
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

        dominant_cycle_phase = calculate_per_ticker(
            historical_data,
            [close_column],
            cycle_model.get_hilbert_dominant_cycle_phase,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=dominant_cycle_phase,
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
    def get_hilbert_phasor_components(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the Hilbert Transform Phasor Components (`HT_PHASOR`): the in-phase and quadrature parts of the
        prices' cycle, from which its phase and period follow.

        The phasor components are the in-phase component, the smoothed and detrended price lagged three
        periods, and the quadrature component, its Hilbert transform: the same cycle shifted by 90
        degrees. Together they form the analytic signal (the phasor) of the price cycle, whose angle is
        the phase of the cycle and whose length is its amplitude, in price units.

        The formula for the Hilbert Transform Phasor Components is as follows:

        - Smooth = (4 * Price + 3 * Price(t-1) + 2 * Price(t-2) + Price(t-3)) / 10
        - H(x) = (0.0962 * x + 0.5769 * x(t-2) - 0.5769 * x(t-4) - 0.0962 * x(t-6)) *
          (0.075 * Period(t-1) + 0.54)
        - Detrender = H(Smooth)
        - In Phase = Detrender(t-3)
        - Quadrature = H(Detrender)

        Where Price is the close, $$x(t-k)$$ the value of x k periods ago and H the Hilbert transform, whose bandwidth
        follows the Period of the period before: the period of the homodyne discriminator before its last smoothing, which
        the Hilbert Transform Dominant Cycle Period smooths and reports.

        The phasor is the building block of Ehlers' (2001) Hilbert transform indicators. A cycle can be written as a point
        that rotates around a circle: the in-phase component is its horizontal position and the quadrature component its
        vertical position. The angle of the point, the arctangent of the quadrature over the in-phase component, is the
        phase of the cycle, the measure of the Hilbert Transform Dominant Cycle Phase, and the speed at which it rotates
        gives the period, the Hilbert Transform Dominant Cycle Period. The length of the phasor, the square root of the
        sum of the squared components, is the amplitude of the cycle in price units. On their own, the components are
        mostly inputs to these measures rather than signals.

        The transform is an approximation with a few coefficients, tuned to cycles of about 6 to 50 periods; cycles
        outside that band are measured poorly. The detrending removes the trend only partly, so in a strong trend the
        components carry the trend rather than a cycle and the phase stops rotating, which the Hilbert Transform Trend
        Mode uses to call a trend. The first 32 periods of every ticker are missing while the recursion settles. The
        components are in price units, so they compare only within one ticker over a span without a large change in the
        price level. The Hilbert Transform Sine Wave turns the phase into two lines whose crossings mark the turns of the
        cycle.

        For more information, see the following sources:

        - Ehlers, J.F. (2001). "Rocket Science for Traders: Digital Signal Processing Applications."
          John Wiley & Sons.

        Referenced against:
        - TA-Lib, HT_PHASOR: https://ta-lib.org/functions/ht_phasor.html

        Shares similar logic:
        - pandas-ta-classic, ht_phasor: https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/cycles/ht_phasor.py#L14

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the phasor components.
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
            pd.DataFrame: The In Phase and Quadrature components in price units.

        Notes:
        - Equals TA-Lib's `HT_PHASOR` and pandas-ta-classic's `ht_phasor`.
        - The recursion starts from zero on the 12th period of each ticker's own history, as in TA-Lib,
          and the first 32 periods (TA-Lib's lookback) are NaN.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_hilbert_phasor_components().xs("AAPL", level=1, axis="columns").tail(5)
        ```

        Which returns:

        | Date       |   In Phase |   Quadrature |
        |:-----------|-----------:|-------------:|
        | 2025-12-24 |    -4.0015 |      -0.3152 |
        | 2025-12-26 |    -4.0726 |       2.8793 |
        | 2025-12-29 |    -1.6754 |       4.2075 |
        | 2025-12-30 |    -1.2128 |       1.7906 |
        | 2025-12-31 |    -0.9892 |       3.5115 |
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

        phasor_components = calculate_per_ticker(
            historical_data,
            [close_column],
            cycle_model.get_hilbert_phasor_components,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=phasor_components,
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
    def get_hilbert_sine_wave(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        method: Literal["standard", "mesa"] = "standard",
        median_price: bool = True,
        window: int = 5,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the Hilbert Transform SineWave (`HT_SINE`), or the MESA Sine Wave over a fixed window: the sine of
        the phase of the prices' main cycle and its lead, whose crossings mark the turning points of the cycle.

        A sine wave indicator measures where the price stands within its cycle, its phase, and plots the sine of that
        phase together with a lead sine, the sine of the phase advanced by 45 degrees. John Ehlers developed it to time
        the turns of a cycle without the lag of an oscillator: while the price cycles, the two lines cross shortly
        before the turning points of the cycle, the sine crossing above the lead sine at a low and below it at a high.
        While the price trends, the phase barely moves and the two lines run apart without crossing, which tells a
        cycle from a trend.

        The Hilbert Transform SineWave (`HT_SINE`) of John Ehlers (2001) takes the phase over the dominant cycle period,
        estimated from the price itself with the Hilbert transform, so the window follows the cycle as it lengthens or
        shortens.

        The formula for the Hilbert Transform SineWave first smooths the price with a four-period weighted moving
        average:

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

        Over that period, rounded to the nearest whole number of periods N, a discrete Fourier transform of the
        smoothed price gives a real and an imaginary part, whose angle is the phase within the cycle:

        - N = floor(Dominant Cycle Period + 0.5)
        - Real = sum(i=0..N-1, sin(360 * i / N) * Smooth(t-i))
        - Imag = sum(i=0..N-1, cos(360 * i / N) * Smooth(t-i))
        - Angle = arctan(Real / Imag)

        The Dominant Cycle Phase turns that angle a quarter cycle, corrects it for the lag of the smoothing and places
        it in the right half of the circle:

        - Dominant Cycle Phase = Angle + 90 + 360 / Dominant Cycle Period if Imag >= 0
        - Dominant Cycle Phase = Angle + 270 + 360 / Dominant Cycle Period if Imag < 0

        The sine and the lead sine are the sines of that phase and of the phase 45 degrees ahead:

        - Sine = sin(Dominant Cycle Phase)
        - Lead Sine = sin(Dominant Cycle Phase + 45)

        Where Price is the close and $$x(t-k)$$ the value of x k periods ago. Both lines run between
        -1 and 1. The sine crossing above the lead sine marks a cycle low and crossing below it a cycle high, a little
        before the turn; when the lines run apart without crossing, the market trends and the crossings give no signal
        (Ehlers, 2001). Angles are in degrees.

        The MESA Sine Wave (MSW), from Ehlers' MESA work (1992), measures the phase over a fixed window of n periods
        instead of the measured dominant cycle, without smoothing the price: it suits a market whose cycle length is
        known.

        The formula for the MESA Sine Wave first takes a discrete Fourier transform of the price over the last n
        periods, which gives a real and an imaginary part:

        - Real = sum(i=0..n-1, sin(360 * i / n) * Price(t-i))
        - Imaginary = sum(i=0..n-1, cos(360 * i / n) * Price(t-i))

        Their angle is the phase within the cycle, a quarter cycle in the direction of the real part when the
        imaginary part is almost zero:

        - Angle = arctan(Real / Imaginary) if abs(Imaginary) > 0.001
        - Angle = 90 * sign(Real) if abs(Imaginary) <= 0.001

        The Phase turns that angle a quarter cycle and places it in the right half of the circle:

        - Phase = Angle + 90 if Imaginary >= 0
        - Phase = Angle + 270 if Imaginary < 0

        The sine and the lead sine are the sines of that phase and of the phase 45 degrees ahead:

        - Sine = sin(Phase)
        - Lead Sine = sin(Phase + 45)

        Where Price(t-i) is the median price or the close i periods ago. It is read like the Hilbert Transform
        SineWave: the sine crossing above the lead sine marks a cycle low and crossing below it a cycle high. With a
        window that does not match the cycle of the market, the crossings come early or late, and in a trend they give
        false signals. Angles are in degrees.

        For more information, see the following sources:

        - Hilbert Transform SineWave: Ehlers, J.F. (2001). "Rocket Science for Traders: Digital Signal Processing
        Applications." John Wiley & Sons.
        - MESA Sine Wave: Ehlers, J.F. (1992). "MESA and Trading Market Cycles." John Wiley & Sons.

        Referenced against:
        - TA-Lib, HT_SINE (Hilbert Transform SineWave): https://ta-lib.org/functions/ht_sine.html
        - Tulip Indicators, msw (MESA Sine Wave): https://tulipindicators.org/msw
        - pandas-ta-classic, msw (MESA Sine Wave): https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/cycles/msw.py#L14

        Shares similar logic:
        - pandas-ta-classic, ht_sine (Hilbert Transform SineWave): https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/cycles/ht_sine.py#L14

        Also known as:
        - Hilbert Transform SineWave: sine wave, sinewave indicator, lead sine
        - MESA Sine Wave: MSW, MESA sinewave

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close", in which case the high and low of the median price are
                adjusted for dividends in the same way.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the sine wave.
                Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation.
                Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            method (str, optional): The sine wave. Options are: "standard" (Hilbert Transform SineWave), "mesa" (MESA
                Sine Wave, over a fixed window). Defaults to "standard".
            median_price (bool, optional): Whether to filter the median price (High + Low) / 2, as
                Ehlers does, or the close of `close_column`, as Tulip Indicators and
                pandas-ta-classic do. Only used when method="mesa". Defaults to True.
            window (int, optional): The number of periods of the cycle. Only used when
                method="mesa". Defaults to 5.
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
            pd.DataFrame: The Sine and Lead Sine, between -1 and 1.

        Notes:
        - Equals TA-Lib's `HT_SINE` and pandas-ta-classic's `ht_sine`.
        - The recursion starts from zero on the 37th period of each ticker's own history, as in TA-Lib,
          and the first 63 periods (TA-Lib's lookback) are NaN.
        - The Raw Period keeps the value of the period before while Im or Re is zero; when Imag is zero the Angle is
          the Angle of the period before plus $$90 * sign(Real)$$, and the Dominant Cycle Phase is reduced by 360 when it
          is above 315. The Hilbert Transform SineWave filters the close of `close_column`; `median_price` and
          `window` only serve the MESA Sine Wave.
        - MESA Sine Wave: equals pandas-ta-classic's msw on the close (not the median price), and Tulip
          Indicators' msw to 1e-4, as Tulip takes 3.1415926 for π. Both start one period later, on the
          period after the first full window. Without an imaginary part the phase is 90 degrees times
          the sign of the real part, as in Ehlers' sinewave indicator, where Tulip Indicators and
          pandas-ta-classic take 180 degrees.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_hilbert_sine_wave().xs("AAPL", level=1, axis="columns").tail(5)
        ```

        Which returns:

        | Date       |   Lead Sine |   Sine |
        |:-----------|------------:|-------:|
        | 2025-12-24 |      0.8108 | 0.1594 |
        | 2025-12-26 |      0.8512 | 0.2308 |
        | 2025-12-29 |      0.9309 | 0.3999 |
        | 2025-12-30 |      0.9658 | 0.4995 |
        | 2025-12-31 |      0.9788 | 0.5474 |
        """
        self._check_arguments(period, close_column, window=window)
        methods = ("standard", "mesa")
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

        historical_data = self._get_historical_data(period, close_column)

        if method == "mesa":
            # The median price (High + Low) / 2, or the close: the average of the price columns.
            sine_wave = calculate_per_ticker(
                historical_data,
                ["High", "Low"] if median_price else [close_column],
                lambda *prices: cycle_model.get_mesa_sine_wave(
                    sum(prices) / len(prices), window
                ),
            )
        else:
            sine_wave = calculate_per_ticker(
                historical_data,
                [close_column],
                cycle_model.get_hilbert_sine_wave,
            )
        sine_wave = sine_wave.loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=sine_wave,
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
    def get_hilbert_trend_mode(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the Hilbert Transform Trend vs Cycle Mode (`HT_TRENDMODE`): whether the prices are trending (1) or
        moving in a cycle (0).

        The trend mode is John Ehlers' classification of the market into a trend or a cycle. It matters for the
        choice of indicator: cycle indicators (oscillators) fit the cycle mode, trend-following indicators the trend
        mode. Ehlers' rules are that a crossing of the sine and the lead sine starts a cycle, which lasts at least
        half a dominant cycle period; that a phase that advances at the rate of the dominant cycle is a cycle; and
        that a smoothed price 1.5% or more away from the instantaneous trendline is always a trend.

        The formula for the Hilbert Transform Trend vs Cycle Mode is as follows:

        - Cycle Rate = 360 / Dominant Cycle Period
        - Phase Change = Dominant Cycle Phase - Dominant Cycle Phase(t-1)
        - Distance = abs(Smooth - Trendline) / Trendline
        - Trend = 1 if Distance >= 0.015

        Where the Trend is 0 (a cycle) on a bar where the Sine and the Lead Sine cross (see the Hilbert Transform
        SineWave), while the Days in Trend, the periods since that crossing, are fewer than half the Dominant Cycle
        Period, or when the Phase Change is between 0.67 and 1.5 times the Cycle Rate. Otherwise it is 1 (a trend),
        and it is always 1 when the smoothed price is at least 1.5% away from the Instantaneous Trendline.

        A value of 1 points to trend-following tools, such as moving averages and breakouts, and a value of 0 to
        oscillators that buy the lows and sell the highs of the cycle. In a market without a clear cycle the mode can
        switch often, so a run of the same value says more than a single period.

        For more information, see the following sources:

        - Ehlers, J.F. (2001). "Rocket Science for Traders: Digital Signal Processing Applications."
          John Wiley & Sons.

        Referenced against:
        - TA-Lib, HT_TRENDMODE: https://ta-lib.org/functions/ht_trendmode.html

        Shares similar logic:
        - pandas-ta-classic, ht_trendmode: https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/cycles/ht_trendmode.py#L14

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the trend mode.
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
            pd.DataFrame or pd.Series: 1 when the price trends and 0 when it cycles.

        Notes:
        - Equals TA-Lib's `HT_TRENDMODE` and pandas-ta-classic's `ht_trendmode` after the lookback.
        - The recursion starts from zero on the 37th period of each ticker's own history, as in TA-Lib,
          and the first 63 periods (TA-Lib's lookback) are NaN, where TA-Lib returns 0.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_hilbert_trend_mode().tail(5)
        ```

        Which returns:

        | Date       |   AAPL |   MSFT |   Benchmark |
        |:-----------|-------:|-------:|------------:|
        | 2025-12-24 |      1 |      0 |           0 |
        | 2025-12-26 |      0 |      0 |           0 |
        | 2025-12-29 |      0 |      0 |           0 |
        | 2025-12-30 |      1 |      0 |           0 |
        | 2025-12-31 |      1 |      0 |           0 |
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

        trend_mode = calculate_per_ticker(
            historical_data,
            [close_column],
            cycle_model.get_hilbert_trend_mode,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=trend_mode,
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
    def get_mesa_adaptive_moving_average(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        fast_limit: float = 0.5,
        slow_limit: float = 0.05,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the MESA Adaptive Moving Average (MAMA) and the Following Adaptive Moving Average (FAMA): averages
        that adapt to the speed of the prices' cycle, so they follow fast moves and stay flat in a range.

        MAMA is an exponential moving average whose smoothing factor follows the rate at which the phase
        of the price cycle changes, measured with the Hilbert transform. When the phase jumps, as at the
        start of a move, the smoothing factor is the fast limit and MAMA follows the price closely; when
        the phase advances slowly, the factor falls towards the slow limit and MAMA flattens. FAMA applies
        half the smoothing factor to MAMA, so that it follows MAMA, and Ehlers reads the crossings of the
        two lines as changes of direction.

        The formula for the MESA Adaptive Moving Average is as follows:

        - Smooth = (4 * Price + 3 * Price(t-1) + 2 * Price(t-2) + Price(t-3)) / 10
        - Phase = arctan(Q_1 / I_1)
        - Delta Phase = max(Phase(t-1) - Phase, 1)
        - Alpha = max(Fast Limit / Delta Phase, Slow Limit)
        - MAMA = Alpha * Price + (1 - Alpha) * MAMA(t-1)
        - FAMA = 0.5 * Alpha * MAMA + (1 - 0.5 * Alpha) * FAMA(t-1)

        Where $$I_1$$ and $$Q_1$$ are the In Phase and Quadrature components (see the Hilbert Transform Phasor
        Components), and the Fast Limit and Slow Limit bound the smoothing factor Alpha. Angles are in degrees.

        MAMA is read against the price and against FAMA, whose crossings Ehlers takes as changes of direction. The
        smoothing factor is the fast limit while the phase changes by one degree or less per period, falls as the phase
        changes faster, and stops at the slow limit once the change exceeds the ratio of the two limits in degrees. MAMA
        therefore follows the price closely when the phase changes slowly and flattens when it changes fast. Compare
        MAMA values only at the same limits.

        For more information, see the following sources:

        - Ehlers, J.F. (2001). "MESA Adaptive Moving Averages." Technical Analysis of Stocks & Commodities,
          September 2001.
        - Ehlers, J.F. (2001). "Rocket Science for Traders: Digital Signal Processing Applications."
          John Wiley & Sons.

        Referenced against:
        - TA-Lib, MAMA: https://ta-lib.org/functions/mama.html

        Shares similar logic:
        - pandas-ta-classic, mama: https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/overlap/mama.py#L248

        Also known as: MAMA, FAMA, MESA adaptive moving average.

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close".
            fast_limit (float, optional): The largest smoothing factor, used when the phase jumps.
                Defaults to 0.5, Ehlers' value.
            slow_limit (float, optional): The smallest smoothing factor, used when the phase advances
                slowly. Defaults to 0.05, Ehlers' value.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the MESA adaptive moving average.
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
            pd.DataFrame: The MAMA and FAMA in price units.

        Notes:
        - Equals TA-Lib's MAMA and pandas-ta-classic's mama on the close. Ehlers applies it to the median
          price $$(High + Low) / 2$$ in his article.
        - The recursion starts from zero on the 12th period of each ticker's own history, as in TA-Lib,
          and the first 32 periods (TA-Lib's lookback) are NaN. MAMA and FAMA also start from zero there, as in
          TA-Lib and Ehlers' article. MAMA has caught up with the price by the end of the lookback, but FAMA, at half
          the smoothing factor, is then still several percent below it and settles to within 0.1% after about
          80 periods. The Toolkit calculates the technical indicators from a year before `start_date`, so with
          daily data this warm-up falls before the dates shown.
        - With the default `close_column` of "Adj Close" the prices are adjusted for dividends.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_mesa_adaptive_moving_average().xs("AAPL", level=1, axis="columns").tail(5)
        ```

        Which returns:

        | Date       |    FAMA |    MAMA |
        |:-----------|--------:|--------:|
        | 2025-12-24 | 274.072 | 273.981 |
        | 2025-12-26 | 274.067 | 273.904 |
        | 2025-12-29 | 274.062 | 273.85  |
        | 2025-12-30 | 273.794 | 272.991 |
        | 2025-12-31 | 273.772 | 272.887 |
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

        mesa_adaptive_moving_average = calculate_per_ticker(
            historical_data,
            [close_column],
            cycle_model.get_mesa_adaptive_moving_average,
            fast_limit,
            slow_limit,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=mesa_adaptive_moving_average,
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
    def get_swiss_army_knife_filter(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        median_price: bool = True,
        window: int | None = None,
        method: str = "band_pass",
        delta: float = 0.1,
        smooth_window: int = 10,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate Ehlers' Swiss Army Knife filter, decycler or roofing filter: filters that remove the trend
        (high-pass), the noise (low-pass, decycler) or both (band-pass, roofing filter) from the prices.

        A filter in the sense of digital signal processing separates the movements of the price by their length: a
        high-pass filter keeps the short cycles and removes the trend, a low-pass filter keeps the trend and removes the
        short cycles (the noise), and a band-pass filter keeps only the cycles around one length. John Ehlers' Swiss
        Army Knife indicator (2006) writes them all as one second-order recursive filter, a weighted sum of the latest
        prices and the filter's own last two values, whose coefficients select its response; his decycler and roofing
        filter (2013) combine such filters. Each takes a cutoff period n: the cycle length that separates what the
        filter keeps from what it removes. Unlike a moving average, these filters remove what they are designed to
        remove with little lag, which is why Ehlers builds his cycle indicators on them.

        The Band-Pass Filter keeps only the cycles around a centre period n and removes both the trend and the shorter
        cycles, so it shows how strongly that cycle is present and where it turns.

        The formula for the Band-Pass Filter first sets its coefficients from the centre period n and the half
        bandwidth delta, the fraction of the centre frequency on either side that the filter passes:

        - beta = cos(360 / n)
        - gamma = 1 / cos(720 * delta / n)
        - alpha = gamma - sqrt(gamma^2 - 1)

        The filter then takes the change of the price over two periods and adds its own last two values:

        - Band Pass = (1 - alpha) / 2 * (Price - Price(t-2)) + beta * (1 + alpha) * Band Pass(t-1) - alpha * Band
          Pass(t-2)

        Where Price is the median price or the close and Price(t-2) the price two periods ago. Angles are in degrees.

        The Band-Pass Filter swings around zero like a sine wave: its sign shows which half of the cycle the price is
        in, and its size how strongly that cycle is present. Its size depends on how far the price moves over two
        periods, so read the swings against their own recent range rather than a fixed level. A narrower band, a smaller
        delta, isolates the cycle more sharply but takes longer to respond.

        The High-Pass Filter, the one-pole high-pass filter, removes the trend and keeps the cycles shorter than the
        cutoff period n.

        The formula for the High-Pass Filter first sets its coefficient $$alpha$$ from the cutoff period n:

        - alpha = (cos(360 / n) + sin(360 / n) - 1) / cos(360 / n)

        The filter then takes the change of the price over one period and adds its own last value:

        - High Pass = (1 - alpha / 2) * (Price - Price(t-1)) + (1 - alpha) * High Pass(t-1)

        Where Price is the median price or the close and Price(t-1) the price of the period before. Angles are in degrees.

        Above zero means the price is rising faster than its trend over the cutoff period, and below zero that it is
        falling behind it. With one pole some longer cycles stay in, so compare it with the Two-Pole High-Pass Filter,
        which removes them more completely, before reading a swing as a turn of the cycle.

        The Two-Pole High-Pass Filter removes the trend and keeps the cycles shorter than the cutoff period n, with a
        steeper cut than the one-pole High-Pass Filter.

        The formula for the Two-Pole High-Pass Filter first sets its coefficient $$alpha$$ from the cutoff period n:

        - beta = 2.415 * (1 - cos(360 / n))
        - alpha = -beta + sqrt(beta^2 + 2 * beta)

        The filter then takes the second difference of the price and adds its own last two values:

        - Two Pole High Pass = (1 - alpha / 2)^2 * (Price - 2 * Price(t-1) + Price(t-2)) + 2 * (1 - alpha) * Two Pole
          High Pass(t-1) - (1 - alpha)^2 * Two Pole High Pass(t-2)

        Where Price is the median price or the close and Price(t-1) and Price(t-2) the prices one and two periods ago. Angles are in degrees.

        The filter swings around zero, and because of the second difference a straight-line trend settles to zero, so a
        steady rise or fall reads near zero and the swings come from the cycles and bends of the price. Its steeper cut
        keeps fewer of the longer cycles than the one-pole High-Pass Filter, so the two differ at the same cutoff
        period.

        The Butterworth Filter, the two-pole Butterworth low-pass filter, smooths away the cycles shorter than the
        cutoff period n and keeps the trend, with a flat response below the cutoff.

        The formula for the Butterworth Filter first sets its coefficient $$alpha$$ from the cutoff period n:

        - beta = 2.415 * (1 - cos(360 / n))
        - alpha = -beta + sqrt(beta^2 + 2 * beta)

        The filter then averages the last three prices with weights 1, 2 and 1 and adds its own last two values:

        - Butterworth = alpha^2 / 4 * (Price + 2 * Price(t-1) + Price(t-2)) + 2 * (1 - alpha) * Butterworth(t-1) - (1 -
          alpha)^2 * Butterworth(t-2)

        Where Price is the median price or the close and Price(t-1) and Price(t-2) the prices one and two periods ago.
        It follows the price like a moving average; averaging the last three prices removes the two-period cycle
        completely. Angles are in degrees.

        The Gaussian Filter, the two-pole Gaussian low-pass filter, smooths away the cycles shorter than the cutoff
        period n and keeps the trend, with the least overshoot of the low-pass filters.

        The formula for the Gaussian Filter first sets its coefficient $$alpha$$ from the cutoff period n:

        - beta = 2.415 * (1 - cos(360 / n))
        - alpha = -beta + sqrt(beta^2 + 2 * beta)

        The filter then takes the latest price and adds its own last two values:

        - Gaussian = alpha^2 * Price + 2 * (1 - alpha) * Gaussian(t-1) - (1 - alpha)^2 * Gaussian(t-2)

        Where Price is the median price or the close. It equals two exponential moving averages with smoothing factor
        alpha applied in turn, and follows the price like a moving average. Angles are in degrees.

        The Decycler of John Ehlers (2013) is the price minus its one-pole High-Pass Filter: what is left when the
        cycles shorter than the cutoff period n are taken out, the trend, with almost no lag.

        The formula for the Decycler first sets the coefficient $$alpha$$ of the High-Pass Filter from the cutoff period
        n:

        - alpha = (cos(360 / n) + sin(360 / n) - 1) / cos(360 / n)

        The High-Pass Filter takes the change of the price over one period and adds its own last value:

        - High Pass = (1 - alpha / 2) * (Price - Price(t-1)) + (1 - alpha) * High Pass(t-1)

        The Decycler is the price without those cycles:

        - Decycler = Price - High Pass

        Where Price is the median price or the close and Price(t-1) the price of the period before. It follows the
        price like a moving average with almost no lag: a rising Decycler shows an uptrend and a falling one a
        downtrend. Angles are in degrees.

        The Roofing Filter of John Ehlers (2013) is a two-pole high-pass filter followed by a SuperSmoother, which
        keeps only the cycles between the shortest period m and the longest period n: it removes both the trend and
        the noise. Ehlers uses it as the input of most of his later cycle indicators.

        The formula for the Roofing Filter first sets the coefficient alpha of its two-pole high-pass filter from the
        longest period n, with the 0.707 of a Butterworth filter in the angle:

        - alpha = (cos(0.707 * 360 / n) + sin(0.707 * 360 / n) - 1) / cos(0.707 * 360 / n)

        The high-pass filter takes the second difference of the price and adds its own last two values, which removes
        the cycles longer than n:

        - High Pass = (1 - alpha / 2)^2 * (Price - 2 * Price(t-1) + Price(t-2)) + 2 * (1 - alpha) * High Pass(t-1) -
          (1 - alpha)^2 * High Pass(t-2)

        A two-pole SuperSmoother with critical period m then removes the cycles shorter than m, with its coefficients
        a and b set from m:

        - a = exp(-sqrt(2) * pi / m)
        - b = 2 * a * cos(sqrt(2) * 180 / m)
        - Roofing Filter = (1 - b + a^2) * (High Pass + High Pass(t-1)) / 2 + b * Roofing Filter(t-1) - a^2 * Roofing
          Filter(t-2)

        Where Price is the median price or the close and Price(t-1) and Price(t-2) the prices one and two periods ago. Angles are in degrees.

        The size of the Roofing Filter reflects the strength of the cycles between the shortest and the longest period,
        so its peaks and troughs mark the turns of those cycles without the drift of the trend. Compare values only for
        the same pair of periods, since moving either end of the band changes which cycles it keeps.

        For more information, see the following sources:

        - Band-Pass Filter, High-Pass Filter, Two-Pole High-Pass Filter, Butterworth Filter, Gaussian Filter: Ehlers,
        J.F. (2006). "Swiss Army Knife Indicator." Technical Analysis of Stocks & Commodities, 24(1), 28-31, 50-53.
        - Decycler, Roofing Filter: Ehlers, J.F. (2013). "Cycle Analytics for Traders: Advanced Technical Trading
        Concepts." John Wiley & Sons, chapters 4 (the decycler) and 7 (the roofing filter).

        Referenced against:
        - TA-Lib, SWAK_HP (High-Pass Filter): https://ta-lib.org/functions/swak_hp.html
        - TA-Lib, SWAK_2PHP (Two-Pole High-Pass Filter): https://ta-lib.org/functions/swak_2php.html
        - TA-Lib, SWAK_BP (Band-Pass Filter): https://ta-lib.org/functions/swak_bp.html
        - TA-Lib, SWAK_BUTTER (Butterworth Filter): https://ta-lib.org/functions/swak_butter.html
        - TA-Lib, SWAK_GAUSS (Gaussian Filter): https://ta-lib.org/functions/swak_gauss.html

        Also known as:
        - Band-Pass Filter: Swiss Army Knife band-pass filter, bandpass filter
        - High-Pass Filter: one-pole high-pass filter, highpass filter
        - Two-Pole High-Pass Filter: two-pole highpass filter
        - Butterworth Filter: two-pole Butterworth filter, Butterworth low-pass filter
        - Gaussian Filter: Gaussian low-pass filter
        - Decycler: Ehlers decycler, simple decycler
        - Roofing Filter: Ehlers roofing filter

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close", in which case the high and low prices are adjusted
                for dividends in the same way.
            median_price (bool, optional): Whether to filter the median price (High + Low) / 2, as Ehlers does,
                or the close of `close_column`, as TA-Lib's SWAK functions do. Defaults to True.
            window (int | None, optional): The cutoff period of the high-pass and low-pass filters, the decycler
                and the roofing filter (the longest cycle it keeps) and the centre period of the band-pass filter,
                at least 5. Defaults to None, which uses 48 for the roofing filter, 60 for the decycler and 20 for
                the others, as in Ehlers' listings.
            method (str, optional): The filter. Options are: "high_pass" (High-Pass Filter, one-pole),
                "two_pole_high_pass" (Two-Pole High-Pass Filter), "band_pass" (Band-Pass Filter),
                "butterworth" (Butterworth Filter, a two-pole low-pass filter), "gaussian" (Gaussian Filter, a
                low-pass filter), "decycler" (Decycler), "roofing" (Roofing Filter). Defaults to "band_pass", the
                default of Ehlers' listing.
            delta (float, optional): The half bandwidth of the band-pass filter as a fraction of its centre
                frequency, above 0 and at most 0.5. Defaults to 0.1.
            smooth_window (int, optional): The critical period of the SuperSmoother of the roofing filter, the
                shortest cycle it keeps. Only used when method="roofing". Defaults to 10.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the Swiss Army Knife filter.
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
            pd.DataFrame or pd.Series: The filtered prices, in price units for the Butterworth and Gaussian filters
            and the decycler and centred on zero for the high-pass, band-pass and roofing filters.

        Notes:
        - Equals TA-Lib's SWAK functions on the close (not the median price), from the first period on.
        - The filter starts in the steady state of a constant price equal to the first price of each ticker's own
          history: the low-pass filters on that price, the high-pass and band-pass filters on zero, as in TA-Lib.
          Ehlers' listing starts every filter from zero, which keeps the low-pass filters far below the price for
          many periods. The SuperSmoother of the roofing filter starts on its first two values.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_swiss_army_knife_filter().tail(5)
        ```

        Which returns:

        | Date       |   AAPL |   MSFT |   Benchmark |
        |:-----------|-------:|-------:|------------:|
        | 2025-12-24 | 0.2127 | 1.3624 |     -0.207  |
        | 2025-12-26 | 1.0468 | 2.0027 |      1.5323 |
        | 2025-12-29 | 1.7167 | 2.3917 |      2.9695 |
        | 2025-12-30 | 2.1545 | 2.5467 |      3.9497 |
        | 2025-12-31 | 2.3417 | 2.4341 |      4.4016 |
        """
        self._check_arguments(
            period, close_column, window=window, smooth_window=smooth_window
        )
        if window is None:
            window = {"roofing": 48, "decycler": 60}.get(method, 20)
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

        # The median price (High + Low) / 2, or the close: the average of the price columns.
        price_columns = ["High", "Low"] if median_price else [close_column]

        swiss_army_knife_filter = calculate_per_ticker(
            historical_data,
            price_columns,
            lambda *prices: cycle_model.get_swiss_army_knife_filter(
                sum(prices) / len(prices), window, method, delta, smooth_window
            ),
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=swiss_army_knife_filter,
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
    def get_even_better_sinewave(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        window: int = 40,
        smooth_window: int = 10,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate Ehlers' Even Better Sinewave: an oscillator between -1 and 1 that shows whether the prices move in
        a cycle or a trend and where they are in the cycle.

        The Even Better Sinewave of Ehlers (2013) removes the trend with a one-pole high-pass filter, smooths the
        remaining cycles with a SuperSmoother and divides their average over three periods by the square root of
        their power over the same periods. The result swings between -1 and 1 like a sine wave while the price
        cycles and stays near 1 (or -1) while it trends up (or down), so it tells a cycle from a trend and marks
        the turns of the cycle.

        The formula for the Even Better Sinewave is as follows:

        - alpha = (1 - sin(360 / Window)) / cos(360 / Window)
        - HP = 0.5 * (1 + alpha) * (Price - Price(t-1)) + alpha * HP(t-1)
        - a = exp(-sqrt(2) * pi / Smoothing Window)
        - c_2 = 2 * a * cos(sqrt(2) * 180 / Smoothing Window)
        - Filter = (1 - c_2 + a^2) * (HP + HP(t-1)) / 2 + c_2 * Filter(t-1) - a^2 * Filter(t-2)
        - Even Better Sinewave = Wave / sqrt(Power)

        Where Window is the cutoff period of the high-pass filter, the longest cycle kept, 40 periods by default,
        Smoothing Window the critical period of the SuperSmoother, the shortest cycle kept, 10 periods by default, and
        Price(t-1) the price of the period before; Price is the close. The Wave is the average of the Filter over the last
        three periods and the Power the average of its square over the same periods. Angles are in degrees.

        The division by the square root of the power is an automatic gain control: whatever the amplitude of the cycle,
        the wave is scaled to about -1 to 1, so it compares across tickers and over time. While the price moves in a cycle
        between the two windows, the wave swings between the extremes; in a trend the filtered price keeps moving in one
        direction, the three-period average and the square root of the power become nearly equal, and the wave stays near
        1 or -1. Ehlers (2013) uses exactly that: a wave pinned near an extreme means trend mode, a trade with the trend,
        and a wave that turns away from an extreme marks a cycle turn.

        The gain control also amplifies noise: in a quiet period, small wiggles of the filtered price are scaled up to
        full swings, so the wave can look like a cycle where there is none. The windows decide which cycles pass, and a
        cycle outside them is either removed or smoothed away. The first periods of every ticker are missing while the
        filters settle, and the start of the recursion fades only gradually. The Hilbert Transform Sine Wave and the
        Hilbert Transform Trend Mode separate cycle from trend from the phase of the cycle, and the Cyber Cycle is an
        earlier filter of the same kind without the gain control.

        For more information, see the following sources:

        - Ehlers, J.F. (2013). "Cycle Analytics for Traders: Advanced Technical Trading Concepts." John Wiley & Sons.

        Referenced against:
        - pandas-ta-classic, ebsw: https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/cycles/ebsw.py#L63

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close".
            window (int, optional): The cutoff period of the high-pass filter, the longest cycle kept. Defaults to 40.
            smooth_window (int, optional): The critical period of the SuperSmoother. Defaults to 10.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the Even Better Sinewave.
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
            pd.DataFrame or pd.Series: The Even Better Sinewave, between -1 and 1.

        Notes:
        - The filters start from zero on the first period of each ticker's own history, as in Ehlers' listing, and
          the first `window` periods are NaN while they settle. pandas-ta-classic starts them on the 12th period;
          the two converge as the start fades and are equal on prices that do not move before it.
        - A period without power (three filter values of zero) is NaN, where pandas-ta-classic gives 0.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_even_better_sinewave().tail(5)
        ```

        Which returns:

        | Date       |    AAPL |   MSFT |   Benchmark |
        |:-----------|--------:|-------:|------------:|
        | 2025-12-24 | -0.9962 | 0.6793 |      0.5028 |
        | 2025-12-26 | -0.9816 | 0.9452 |      0.8897 |
        | 2025-12-29 | -0.9626 | 0.9932 |      0.9801 |
        | 2025-12-30 | -0.9522 | 0.9992 |      0.9989 |
        | 2025-12-31 | -0.9772 | 0.9868 |      0.9863 |
        """
        self._check_arguments(
            period, close_column, window=window, smooth_window=smooth_window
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

        even_better_sinewave = calculate_per_ticker(
            historical_data,
            [close_column],
            cycle_model.get_even_better_sinewave,
            window,
            smooth_window,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=even_better_sinewave,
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
    def get_detrended_synthetic_price(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        window: int = 20,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate Ehlers' Detrended Synthetic Price: the difference between a fast and a slow average tuned to the
        prices' cycle, which shows the cycle without the trend.

        The Detrended Synthetic Price of Ehlers (1992) is the difference between an exponential moving average over
        a quarter of the dominant cycle and one over half of it. The difference removes the trend and leaves a
        wave in phase with the dominant cycle of the price: above zero in the rising half of the cycle and below
        zero in the falling half.

        The formula for the Detrended Synthetic Price is as follows:

        - Detrended Synthetic Price = EMA(Price, Window / 4) - EMA(Price, Window / 2)

        Where Price is the close, $$EMA(x, n)$$ the exponential moving average of x over n periods, and Window the period
        of the dominant cycle, 20 periods by default, a fixed number that the user sets rather than one measured from the
        data. The averages span a quarter and a half of it, rounded down.

        The two averages work as a band-pass filter: the slow one follows the trend and the cycles longer than the window,
        the fast one also follows the cycle of the window, so their difference keeps that cycle and drops the trend. With
        a quarter and a half of the cycle, as Ehlers (1992) sets them, the difference stays roughly in phase with the
        cycle itself: it peaks near the cycle's top and crosses zero near its midpoints. Above zero the price is in the
        rising half of the cycle and below zero in the falling half. The wave is in price units, so its height is the
        amplitude of the cycle and grows with the price level.

        The filter works only as well as the window matches the cycle in the data. Market cycles change their length, and
        with a fixed window a cycle that lengthened or shortened is shifted out of phase and damped; the Hilbert Transform
        Dominant Cycle Period estimates the current period, which can then set the window. When the market trends
        strongly, the difference of the averages picks up the trend's acceleration as well, and a sustained move shows as
        a wave that stays on one side of zero. Exponential averages pass short cycles too, so the wave is noisier than a
        narrow band-pass filter would be. The Detrended Price Oscillator takes out the trend with a centred average at the
        cost of a lag, and the Cyber Cycle and the Even Better Sinewave are Ehlers' later cycle filters.

        For more information, see the following sources:

        - Ehlers, J.F. (1992). "MESA and Trading Market Cycles." John Wiley & Sons.

        Referenced against:
        - pandas-ta-classic, dsp: https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/cycles/dsp.py#L12

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close".
            window (int, optional): The period of the dominant cycle, at least 4. Defaults to 20.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the Detrended Synthetic Price.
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
            pd.DataFrame or pd.Series: The Detrended Synthetic Price in price units.

        Notes:
        - The averages span a quarter and a half of the window, rounded down, and are seeded with their simple
          average as every exponential moving average of the Toolkit; they agree with pandas-ta-classic's ema.
        - pandas-ta-classic's dsp subtracts one exponential moving average from the price, Price - EMA(Price, 14),
          a simpler detrender that also keeps the shorter cycles.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_detrended_synthetic_price().tail(5)
        ```

        Which returns:

        | Date       |    AAPL |   MSFT |   Benchmark |
        |:-----------|--------:|-------:|------------:|
        | 2025-12-24 | -0.8825 | 1.3797 |      2.6009 |
        | 2025-12-26 | -0.6725 | 1.4629 |      2.902  |
        | 2025-12-29 | -0.4628 | 1.328  |      2.5204 |
        | 2025-12-30 | -0.423  | 1.231  |      2.0333 |
        | 2025-12-31 | -0.5599 | 0.5235 |      0.8791 |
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

        detrended_synthetic_price = calculate_per_ticker(
            historical_data,
            [close_column],
            cycle_model.get_detrended_synthetic_price,
            window,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=detrended_synthetic_price,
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
    def get_center_of_gravity_oscillator(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        median_price: bool = True,
        window: int = 10,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate Ehlers' Center of Gravity (CG) Oscillator: the weighted position of the prices within a window,
        which marks the turning points of the cycle with little lag.

        The Center of Gravity Oscillator of Ehlers (2002) is the balance point of the prices in the window, with the
        latest price at position 1, turned negative. When prices rise, the weight shifts to the latest prices and
        the balance point moves towards them, so the oscillator rises with the price, smoothed and with almost no
        lag. The trigger is the previous value, and a crossing of the two marks a turn. Ehlers sets the window to
        half the dominant cycle.

        The formula for the Center of Gravity Oscillator is as follows:

        - Center of Gravity = -sum(i=0..Window-1, (i + 1) * Price(t-i)) / sum(i=0..Window-1, Price(t-i))
        - Trigger = Center of Gravity(t-1)

        Where Window is the number of periods, 10 by default, Price(t-i) the price i periods ago, the median price (High +
        Low) / 2 by default or the close, and the latest price weighted 1, the one before 2 and so on. With the
        dividend-adjusted close, the high and the low are adjusted by the same factor.

        The oscillator is minus the average position of the prices in the window, weighted by the prices themselves,
        counting back from the latest one. For flat prices it is -(Window + 1) / 2, -5.5 with the default window; when the
        latest prices are higher, they pull the balance point towards position 1 and the oscillator rises above that
        level. Ehlers (2002) designed it as a smoothed oscillator with essentially no lag, and its turns, the oscillator
        crossing its trigger, mark the turns of the cycle. Ehlers sets the window to half the dominant cycle.

        The movements of the oscillator around its flat level are tiny in absolute terms, as they depend on the price
        changes relative to the price level, so the level means nothing across tickers and the crossings of the trigger
        carry the information. Its turns follow the cycle only when a cycle exists and the window matches half of it; in a
        trend, the oscillator stays above or below its flat level and the crossings of the trigger come from noise. The
        trigger is the oscillator one period earlier, so every change in direction counts as a crossing and many of them
        are small. The Hilbert Transform Dominant Cycle Period sets the window, and the Cyber Cycle and the Even Better
        Sinewave are Ehlers' other cycle oscillators.

        For more information, see the following sources:

        - Ehlers, J.F. (2002). "The Center Of Gravity Oscillator." Technical Analysis of Stocks & Commodities,
          20(5), 20-24.

        Referenced against:
        - TA-Lib, CG: https://ta-lib.org/functions/cg.html
        - pandas-ta-classic, cg: https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/momentum/cg.py#L12

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close", in which case the high and low prices are adjusted
                for dividends in the same way.
            median_price (bool, optional): Whether to filter the median price (High + Low) / 2, as Ehlers does,
                or the close of `close_column`, as TA-Lib and pandas-ta-classic do. Defaults to True.
            window (int, optional): The number of periods, ideally half the dominant cycle. Defaults to 10.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the Center of Gravity Oscillator.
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
            pd.DataFrame: The Center of Gravity and its Trigger.

        Notes:
        - Equals TA-Lib's CG and pandas-ta-classic's cg on the close (not the median price).
        - The oscillator is not centred on zero: for flat prices it is -(Window + 1) / 2.
        - A window whose prices sum to zero is NaN, where Ehlers' listing keeps the value before.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_center_of_gravity_oscillator().xs("AAPL", level=1, axis="columns").tail(5)
        ```

        Which returns:

        | Date       |   Center of Gravity |   Trigger |
        |:-----------|--------------------:|----------:|
        | 2025-12-24 |             -5.519  |   -5.5259 |
        | 2025-12-26 |             -5.5128 |   -5.519  |
        | 2025-12-29 |             -5.5043 |   -5.5128 |
        | 2025-12-30 |             -5.4973 |   -5.5043 |
        | 2025-12-31 |             -5.4957 |   -5.4973 |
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

        # The median price (High + Low) / 2, or the close: the average of the price columns.
        price_columns = ["High", "Low"] if median_price else [close_column]

        center_of_gravity = calculate_per_ticker(
            historical_data,
            price_columns,
            lambda *prices: cycle_model.get_center_of_gravity_oscillator(
                sum(prices) / len(prices), window
            ),
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=center_of_gravity,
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
    def get_reflex_oscillator(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        window: int = 20,
        method: Literal["reflex", "trendflex"] = "reflex",
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate Ehlers' Reflex or Trendflex: zero-lag oscillators that show the cycle (Reflex) or the trend
        (Trendflex) of the prices in units of their own recent size.

        John Ehlers (2020) designed the Reflex and Trendflex as oscillators without the lag of a moving average: both
        smooth the price with a SuperSmoother, compare the latest smoothed price with each smoothed price of the last n
        periods, and divide the result by its own recent size, so that they swing around zero in standard units
        whatever the price level or volatility. The Reflex shows the cycle of the price and the Trendflex its trend.

        The Reflex takes out the straight line from the smoothed price n periods ago to the latest one, which leaves
        only the curvature of the path the price took: the cycle, without the lag of a moving average.

        The formula for the Reflex first smooths the price with a two-pole SuperSmoother whose critical period is half
        the window of n periods, and takes the slope of the straight line from the smoothed price n periods ago to the
        latest one:

        - Filter = SuperSmoother(Price, n / 2)
        - Slope = (Filter(t-n) - Filter) / n

        It sums how far each smoothed price of the window lies from that line:

        - Reflex Sum = sum(k=1..n, Filter + k * Slope - Filter(t-k)) / n

        It divides that sum by the root of its exponentially weighted mean square, its recent size:

        - Mean Square = 0.04 * Reflex Sum^2 + 0.96 * Mean Square(t-1)
        - Reflex = Reflex Sum / sqrt(Mean Square)

        Where Price is the close, Filter(t-k) the smoothed price k periods ago and $$SuperSmoother(x, k)$$ Ehlers' two-
        pole low-pass filter that removes the cycles shorter than k periods.

        The Reflex is read against zero and its own swings, since it is in standard units: a peak or trough marks a turn
        of the cycle, and the Reflex shows it at about the time it happens rather than after. The window n sets the
        cycle length the SuperSmoother lets through, so compare Reflex values only for the same window.

        The Trendflex sums the differences between the latest smoothed price and each smoothed price of the window
        without adjusting them, so it measures how far the price has moved away from its recent path: the trend.

        The formula for the Trendflex first smooths the price with a two-pole SuperSmoother whose critical period is
        half the window of n periods:

        - Filter = SuperSmoother(Price, n / 2)

        It sums how far the latest smoothed price lies from each smoothed price of the window:

        - Trendflex Sum = sum(k=1..n, Filter - Filter(t-k)) / n

        It divides that sum by the root of its exponentially weighted mean square, its recent size:

        - Mean Square = 0.04 * Trendflex Sum^2 + 0.96 * Mean Square(t-1)
        - Trendflex = Trendflex Sum / sqrt(Mean Square)

        Where Price is the close, Filter(t-k) the smoothed price k periods ago and $$SuperSmoother(x, k)$$ Ehlers'
        two-pole low-pass filter that removes the cycles shorter than k periods. A Trendflex above zero shows an uptrend
        and below zero a downtrend, and the further from zero, the stronger the trend relative to the recent moves.

        For more information, see the following sources:

        - Reflex, Trendflex: Ehlers, J.F. (2020). "Reflex: A New Zero-Lag Indicator." Technical Analysis of Stocks &
        Commodities, 38(2), 12-17.

        Referenced against:
        - pandas-ta, reflex (Reflex): https://github.com/twopirllc/pandas-ta/blob/0.4.71b0/pandas_ta/cycle/reflex.py#L13

        Shares similar logic:
        - pandas-ta, trendflex (Trendflex): https://github.com/twopirllc/pandas-ta/blob/0.4.71b0/pandas_ta/trend/trendflex.py#L13

        Also known as:
        - Reflex: Ehlers Reflex, Reflex indicator, zero-lag indicator
        - Trendflex: Ehlers Trendflex, Trendflex indicator

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close".
            window (int, optional): The number of periods of the sum, twice the critical period of the SuperSmoother.
                Defaults to 20, as in Ehlers' listing.
            method (str, optional): The oscillator. Options are: "reflex" (Reflex, the cycle), "trendflex"
                (Trendflex, the trend). Defaults to "reflex".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the Reflex or Trendflex.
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
            pd.DataFrame or pd.Series: The Reflex or Trendflex in standard units, around zero.

        Notes:
        - The SuperSmoother starts on the first prices of each ticker's own history and the mean square from zero
          on the first sum. Ehlers' listing and pandas-ta start the SuperSmoother from zero, which the mean square
          remembers for a few hundred periods; after that the Reflex equals pandas-ta's reflex within 1e-6.
        - pandas-ta takes the cosine of its SuperSmoother in radians where Ehlers' listing takes it in degrees; the
          comparison passes pandas-ta pi=180 and sqrt2=√2 * π / 180, which gives Ehlers' coefficients.
        - pandas-ta's trendflex sums k from 1 to Window - 1, where Ehlers' listing includes $$k = Window$$, so the two
          differ by design.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_reflex_oscillator().tail(5)
        ```

        Which returns:

        | Date       |    AAPL |    MSFT |   Benchmark |
        |:-----------|--------:|--------:|------------:|
        | 2025-12-24 | -1.2806 | -0.2552 |     -1.0548 |
        | 2025-12-26 | -0.9533 | -0.2594 |     -0.579  |
        | 2025-12-29 | -0.6465 |  0.0101 |     -0.1283 |
        | 2025-12-30 | -0.3233 |  0.351  |      0.1589 |
        | 2025-12-31 |  0.047  |  0.5758 |      0.2087 |
        """
        self._check_arguments(period, close_column, window=window)
        check_option("method", method, ("reflex", "trendflex"))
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

        reflex_oscillator = calculate_per_ticker(
            historical_data,
            [close_column],
            cycle_model.get_reflex_oscillator,
            window,
            method,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=reflex_oscillator,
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
    def get_cyber_cycle(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        median_price: bool = True,
        alpha: float = 0.07,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate Ehlers' Cyber Cycle: the cycle of the prices with the trend taken out by a two-pole high-pass
        filter, and its trigger line, whose crossings mark the turns of the cycle.

        The Cyber Cycle of Ehlers (2004) first smooths the prices with a four-period triangular filter, which removes
        the two- and three-period cycles, and then takes out the trend with a two-pole high-pass filter. What is left
        is the cycle component, centred on zero, which turns with little lag. The trigger is the cycle one period
        before: the cycle crossing above its trigger is a turn up, crossing below a turn down.

        The formula for the Cyber Cycle is as follows:

        - Smooth = (Price + 2 * Price(t-1) + 2 * Price(t-2) + Price(t-3)) / 6
        - Cycle = (1 - Alpha / 2)^2 * (Smooth - 2 * Smooth(t-1) + Smooth(t-2)) + 2 * (1 - Alpha) * Cycle(t-1) -
          (1 - Alpha)^2 * Cycle(t-2)
        - Cycle = (Price - 2 * Price(t-1) + Price(t-2)) / 4 if t <= 7
        - Trigger = Cycle(t-1)

        Where Alpha is the smoothing factor of the high-pass filter, 0.07 by default, Price the median price (High + Low)
        / 2 by default or the close, and Smooth the four-period triangular average of the price. The first seven periods
        (t counted from 1) use the second difference of the price itself. With the dividend-adjusted close, the high and
        the low are adjusted by the same factor.

        The high-pass filter removes the cycles longer than its cutoff, which Alpha sets: the smaller Alpha, the longer
        the cycles that pass. The four-period smoothing removes the shortest cycles, so what remains is a band of cycles,
        centred on zero, in price units. Ehlers (2004) trades the crossings of the cycle and its trigger, the cycle one
        period earlier, as turns, and a cycle above zero is in the upper half of its swing and one below zero in the lower
        half.

        The cycle is in price units, so its amplitude grows with the price level and compares only within one ticker over
        a span without a large change in the price. A strong trend is not fully removed by a two-pole filter with a small
        Alpha, and the cycle then leans to one side of zero for long stretches. The trigger crosses the cycle at every
        small change in its direction, so many crossings are noise. The first periods depend on how the recursion starts.
        The Detrended Synthetic Price and the Even Better Sinewave are related filters, and the Center of Gravity
        Oscillator turns with the cycle without a recursion.

        For more information, see the following sources:

        - Ehlers, J.F. (2004). "Cybernetic Analysis for Stocks and Futures." John Wiley & Sons, chapter 4, "Trading
          the Cycle."

        Also known as: Cyber Cycle, Ehlers Cyber Cycle, cybernetic cycle.

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close", in which case the high and low prices are adjusted for dividends in the
                same way.
            median_price (bool, optional): Whether to filter the median price (High + Low) / 2, as Ehlers does, or
                the close of `close_column`. Defaults to True.
            alpha (float, optional): The smoothing factor of the high-pass filter, above 0 and below 1: a lower
                value keeps longer cycles. Defaults to 0.07, as in Ehlers' listing.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the Cyber Cycle.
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
            pd.DataFrame or pd.Series: The Cyber Cycle and its Trigger, centred on zero in price units.

        Notes:
        - The first two periods of each ticker's own history have no second difference and are NaN; Ehlers'
          listing starts the cycle from zero there.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_cyber_cycle().xs("AAPL", level=1, axis="columns").tail(5)
        ```

        Which returns:

        | Date       |   Cyber Cycle |   Trigger |
        |:-----------|--------------:|----------:|
        | 2025-12-24 |       -6.4233 |   -7.4555 |
        | 2025-12-26 |       -5.3165 |   -6.4233 |
        | 2025-12-29 |       -4.2157 |   -5.3165 |
        | 2025-12-30 |       -3.6381 |   -4.2157 |
        | 2025-12-31 |       -3.6969 |   -3.6381 |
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

        # The median price (High + Low) / 2, or the close: the average of the price columns.
        price_columns = ["High", "Low"] if median_price else [close_column]

        cyber_cycle = calculate_per_ticker(
            historical_data,
            price_columns,
            lambda *prices: cycle_model.get_cyber_cycle(
                sum(prices) / len(prices), alpha
            ),
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=cyber_cycle,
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
