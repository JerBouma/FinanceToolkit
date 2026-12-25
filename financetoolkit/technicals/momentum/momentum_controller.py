"""Momentum Module"""

__docformat__ = "google"

from typing import Literal

import pandas as pd

from financetoolkit.helpers import handle_portfolio
from financetoolkit.technicals.breadth import breadth_model
from financetoolkit.technicals.cycle import cycle_model
from financetoolkit.technicals.helpers import (
    calculate_per_ticker,
    report_missing_values,
)
from financetoolkit.technicals.momentum import momentum_model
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
    calculate_growth,
    calculate_standardization,
    finalize_dataset,
)

# The examples' output tables are wider than the line length.
# ruff: noqa: E501


@report_missing_values
@filter_shown_columns
@track_sources
class MomentumTechnicals:
    """
    Momentum indicators: oscillators such as the RSI, ConnorsRSI, MACD (also volume weighted), stochastic, Williams %R, Aroon, ADX and the directional movement system, CCI, money flow index, Ichimoku Cloud, rate of change, momentum, Know Sure Thing, the Coppock curve, the indicators built on a linear regression (the Correlation Trend Indicator and the Forecast and Projection Oscillators), Pee's Trend Detection Index, Varadi's DV Intermediate Oscillator and trend flags such as the TTM Trend.
    """

    @handle_errors
    def collect_momentum_indicators(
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
        Collect the momentum indicators of every ticker in one table: how fast and how strongly the prices move, and
        whether they are overbought or oversold.

        Momentum indicators measure the speed and strength of the moves of the price. Most are oscillators that swing
        between fixed bounds or around zero, such as the Relative Strength Index, the Stochastic Oscillator and the
        MACD, and are read for overbought and oversold levels, crossings of a signal line and divergences from the
        price. Others, such as the Average Directional Index, measure how strong a trend is whatever its direction.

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
            window (int, optional): The window size for calculating indicators, at least 2 as
                the Commodity Channel Index and the Choppiness Index need two periods.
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
            pd.Series or pd.DataFrame: Momentum indicators calculated based on the specified parameters.

        Notes:
        - The method calculates various momentum indicators for each asset in the Toolkit instance.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL", "MSFT"],
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.collect_momentum_indicators().xs("AAPL", level=1, axis="columns")
        ```

        Which returns:

        | Date       |   Money Flow Index |   Williams %R |   Aroon Indicator Up |   Aroon Indicator Down |   Aroon Oscillator |   Commodity Channel Index |   Relative Vigor Index |   Relative Vigor Index Signal Line |       Force Index |   Ultimate Oscillator |   Percentage Price Oscillator |   Percentage Price Oscillator Signal Line |   Percentage Price Oscillator Histogram |   Absolute Price Oscillator |   Percentage Volume Oscillator |   Percentage Volume Oscillator Signal Line |   Percentage Volume Oscillator Histogram |   Detrended Price Oscillator |   Average Directional Index |   Plus Directional Movement |   Minus Directional Movement |   Plus Directional Indicator |   Minus Directional Indicator |   Directional Movement Index |   Average Directional Index Rating |   Chande Momentum Oscillator |   Intraday Momentum Index |   Ichimoku Conversion Line |   Ichimoku Base Line |   Ichimoku Leading Span A |   Ichimoku Leading Span B |   Stochastic %K |   Stochastic %D |   MACD Line |   MACD Signal Line |   MACD Histogram |   Relative Strength Index |   Stochastic RSI %K |   Stochastic RSI %D |   True Strength Index |   True Strength Index Signal Line |   Balance of Power |   Internal Bar Strength |   Qstick |   Awesome Oscillator |   Accelerator Oscillator |   Vortex Indicator VI+ |   Vortex Indicator VI- |   Elder Ray Bull Power |   Elder Ray Bear Power |   Rate of Change |   Momentum |   Choppiness Index |   Efficiency Ratio |   Vertical Horizontal Filter |   Know Sure Thing |   Know Sure Thing Signal Line |   Coppock Curve |   Fisher Transform |   Fisher Transform Trigger |   Inverse Fisher Transform RSI |   KDJ K |   KDJ D |   KDJ J |   Premier Stochastic Oscillator |   Stochastic Momentum Index |   Stochastic Momentum Index Signal Line |   SMI Ergodic Indicator |   SMI Ergodic Signal Line |   SMI Ergodic Oscillator |   Schaff Trend Cycle |   WaveTrend |   WaveTrend Signal Line |   Derivative Oscillator |   Swing Index |   Accumulative Swing Index |     QQE |   QQE RSI Moving Average |   Dynamic Momentum Index |   Price Zone Oscillator |   Connors RSI |   Inertia |    Bias |   BRAR AR |   BRAR BR |   Pretty Good Oscillator |   Psychological Line |   Volatility-Based Momentum |   AMAT Long Run |   AMAT Short Run |   TTM Trend |   Correlation Trend Indicator |   Forecast Oscillator |   Projection Oscillator |
        |:-----------|-------------------:|--------------:|---------------------:|-----------------------:|-------------------:|--------------------------:|-----------------------:|-----------------------------------:|------------------:|----------------------:|------------------------------:|------------------------------------------:|----------------------------------------:|----------------------------:|-------------------------------:|-------------------------------------------:|-----------------------------------------:|-----------------------------:|----------------------------:|----------------------------:|-----------------------------:|-----------------------------:|------------------------------:|-----------------------------:|-----------------------------------:|-----------------------------:|--------------------------:|---------------------------:|---------------------:|--------------------------:|--------------------------:|----------------:|----------------:|------------:|-------------------:|-----------------:|--------------------------:|--------------------:|--------------------:|----------------------:|----------------------------------:|-------------------:|------------------------:|---------:|---------------------:|-------------------------:|-----------------------:|-----------------------:|-----------------------:|-----------------------:|-----------------:|-----------:|-------------------:|-------------------:|-----------------------------:|------------------:|------------------------------:|----------------:|-------------------:|---------------------------:|-------------------------------:|--------:|--------:|--------:|--------------------------------:|----------------------------:|----------------------------------------:|------------------------:|--------------------------:|-------------------------:|---------------------:|------------:|------------------------:|------------------------:|--------------:|---------------------------:|--------:|-------------------------:|-------------------------:|------------------------:|--------------:|----------:|--------:|----------:|----------:|-------------------------:|---------------------:|----------------------------:|----------------:|-----------------:|------------:|------------------------------:|----------------------:|------------------------:|
        | 2025-12-17 |            39.7393 |      -98.8222 |              28.5714 |               100      |           -71.4286 |                 -139.905  |                -0.2262 |                            -0.0758 |      -3.27416e+07 |               44.5331 |                        0.0063 |                                    0.0116 |                                 -0.0053 |                      1.7262 |                        -0.0329 |                                    -0.0509 |                                   0.018  |                       0.0306 |                     24.6713 |                     12.185  |                      13.7577 |                      17.868  |                       20.1742 |                       6.0622 |                            27.6362 |                     -20.6209 |                   41.1264 |                    275.43  |              276.008 |                   265.041 |                   250.519 |          1.1778 |          8.6605 |      1.7262 |             3.1596 |          -1.4334 |                   45.1866 |              0      |              1.2037 |               12.3225 |                           19.7487 |            -0.7013 |                  0.0442 |  -0.4015 |               1.2653 |                  -1.836  |                 0.9211 |                 1.0533 |                -0.1328 |                -4.6371 |          -0.0206 |    -5.6902 |            49.8427 |             0.2062 |                       0.5182 |            0.3638 |                        0.5107 |          0.0029 |            -2.2385 |                    -1.8906 |                        -0.8927 | 15.8397 | 25.2454 | -2.9718 |                         -0.84   |                      9.1395 |                                 26.1148 |                 -6.2668 |                    4.4051 |                 -10.6719 |               1.3165 |     -2.5415 |                 12.0151 |                 -6.9465 |      -38.8013 |                    5877.92 | 57.4732 |                  50.8734 |                  13.8158 |                -14.5643 |       20.1105 |   51.7715 | -0.014  |  131.997  |  121.214  |                  -1.3452 |              33.3333 |                     -2.243  |               0 |                1 |          -1 |                       -0.8216 |               -0.013  |                  0.2466 |
        | 2025-12-18 |            34.4002 |      -75.8192 |              21.4286 |               100      |           -78.5714 |                 -162.428  |                -0.2832 |                            -0.1659 |      -2.59752e+07 |               50.9808 |                        0.0047 |                                    0.0102 |                                 -0.0055 |                      1.2731 |                        -0.0132 |                                    -0.0434 |                                   0.0302 |                      -0.3822 |                     24.4324 |                     11.3147 |                      17.4488 |                      16.1683 |                       24.9338 |                      21.3261 |                            28.0928 |                     -24.9064 |                   36.3175 |                    272.6   |              276.008 |                   265.041 |                   250.519 |         24.1808 |         14.0381 |      1.2731 |             2.7823 |          -1.5092 |                   45.9182 |              2.4336 |              2.0149 |                9.3441 |                           17.1476 |            -0.2126 |                  0.7844 |  -0.6157 |               0.0099 |                  -2.1487 |                 0.865  |                 1.0802 |                -2.0699 |                -8.7267 |          -0.0239 |    -6.6369 |            42.7375 |             0.2491 |                       0.5366 |            0.311  |                        0.4834 |         -0.014  |            -2.6249 |                    -2.2385 |                        -0.9368 | 23.7921 | 24.761  | 21.8543 |                         -0.8426 |                      3.2693 |                                 21.5457 |                -10.1477 |                   -0.4458 |                  -9.7019 |               0.6582 |    -12.4226 |                  2.2173 |                 -7.2145 |      -12.5266 |                    5865.39 | 55.8771 |                  49.2217 |                  15.5532 |                  0.5149 |       46.5574 |   50.526  | -0.0123 |  108.702  |  105.088  |                  -1.1882 |              33.3333 |                     -2.7539 |               0 |                1 |          -1 |                       -0.9297 |               -0.003  |                  0.5333 |
        | 2025-12-19 |            43.3299 |      -68.989  |              14.2857 |                92.8571 |           -78.5714 |                 -103.239  |                -0.2694 |                            -0.2349 |       5.93143e+06 |               51.5414 |                        0.0037 |                                    0.0089 |                                 -0.0052 |                      1.0212 |                         0.1453 |                                    -0.0056 |                                   0.1509 |                      -0.4186 |                     23.9078 |                     11.4732 |                      16.2024 |                      16.469  |                       23.2575 |                      17.0882 |                            28.6043 |                     -39.3401 |                   28.2097 |                    272.6   |              276.008 |                   265.041 |                   250.519 |         31.011  |         18.7898 |      1.0212 |             2.4301 |          -1.4089 |                   49.0174 |             12.7427 |              5.0588 |                7.6467 |                           14.7723 |             0.3234 |                  0.8021 |  -0.8698 |              -1.1188 |                  -2.2692 |                 0.903  |                 1.137  |                -0.8132 |                -5.4969 |          -0.0333 |    -9.3972 |            41.2482 |             0.3934 |                       0.5987 |            0.2645 |                        0.4504 |         -0.0269 |            -2.3555 |                    -2.6249 |                        -0.9292 | 32.8313 | 27.4511 | 43.5917 |                         -0.7977 |                     -0.9462 |                                 17.0473 |                 -9.7979 |                   -3.5632 |                  -6.2347 |               0.3291 |    -16.4302 |                 -6.2154 |                 -6.63   |       14.9273 |                    5880.32 | 55.8245 |                  49.1536 |                  57.0396 |                 13.6936 |       64.4303 |   49.4718 | -0.007  |  113.263  |  110.127  |                  -0.7701 |              41.6667 |                     -2.0674 |               0 |                1 |          -1 |                       -0.9192 |                0.0092 |                  0.7123 |
        | 2025-12-22 |            36.4312 |      -81.4487 |               7.1429 |                85.7143 |           -78.5714 |                 -104.733  |                -0.2367 |                            -0.2614 |      -7.97965e+06 |               45.7604 |                        0.0022 |                                    0.0076 |                                 -0.0054 |                      0.5976 |                         0.1018 |                                     0.0158 |                                   0.0859 |                       2.2593 |                     23.4207 |                     10.6537 |                      15.0451 |                      15.6562 |                       22.1097 |                      17.0882 |                            29.1456 |                     -64.5455 |                   17.6515 |                    272.6   |              276.008 |                   264.954 |                   250.519 |         18.5513 |         24.581  |      0.5976 |             2.0636 |          -1.466  |                   44.0574 |              0      |              5.0588 |                4.6682 |                           12.2463 |            -0.5608 |                  0.1365 |  -1.2314 |              -2.0902 |                  -2.1525 |                 0.8075 |                 1.2147 |                -0.8978 |                -4.2561 |          -0.0532 |   -15.1671 |            40.4149 |             0.6455 |                       0.5589 |            0.2055 |                        0.4111 |         -0.0418 |            -2.0419 |                    -2.3555 |                        -0.9498 | 32.0392 | 28.9805 | 38.1567 |                         -0.7692 |                     -4.8407 |                                 12.6697 |                -13.7773 |                   -6.9679 |                  -6.8094 |               0.1646 |    -20.9318 |                -13.0815 |                 -6.456  |      -45.6961 |                    5834.63 | 54.1419 |                  47.4549 |                  37.2576 |                 -1.2512 |       20.8244 |   48.1033 | -0.0165 |  110.181  |  102.622  |                  -1.0926 |              41.6667 |                     -1.9446 |               0 |                1 |          -1 |                       -0.9246 |                0.0011 |                  0.5069 |
        | 2025-12-23 |            37.2984 |      -69.5725 |               0      |                78.5714 |           -78.5714 |                  -97.9344 |                -0.205  |                            -0.2501 |      -1.44128e+06 |               49.1967 |                        0.0014 |                                    0.0063 |                                 -0.005  |                      0.3694 |                         0.0548 |                                     0.0236 |                                   0.0311 |                       2.351  |                     23.1944 |                      9.8927 |                      14.9172 |                      14.9624 |                       22.5619 |                      20.2521 |                            28.9735 |                     -51.4169 |                   23.8077 |                    272.6   |              276.008 |                   265.083 |                   250.519 |         30.4275 |         26.6632 |      0.3694 |             1.7248 |          -1.3553 |                   47.029  |             15.5282 |              9.4236 |                3.0048 |                            9.9359 |             0.517  |                  0.9524 |  -0.9773 |              -2.6623 |                  -1.7431 |                 0.7732 |                 1.2661 |                -1.9284 |                -4.8582 |          -0.0415 |   -11.7491 |            46.4518 |             0.5142 |                       0.4243 |            0.1522 |                        0.3663 |         -0.0501 |            -1.9612 |                    -2.0419 |                        -0.9406 | 35.0211 | 30.994  | 43.0753 |                         -0.727  |                     -6.7949 |                                  8.7768 |                -13.4496 |                   -9.1285 |                  -4.3211 |               0.0823 |    -24.6243 |                -18.6022 |                 -5.7342 |       12.4911 |                    5847.12 | 53.9827 |                  47.3129 |                  56.8024 |                 12.1426 |       57.2709 |   47.6333 | -0.0114 |  105.311  |  103.415  |                  -0.6584 |              50      |                     -1.3037 |               0 |                1 |          -1 |                       -0.9141 |                0.0076 |                  0.7178 |
        | 2025-12-24 |            41.6581 |      -51.6561 |               0      |                71.4286 |           -71.4286 |                  -34.6705 |                -0.1841 |                            -0.2228 |       2.20161e+06 |               54.4448 |                        0.0011 |                                    0.0053 |                                 -0.0042 |                      0.3017 |                        -0.0045 |                                     0.018  |                                  -0.0225 |                       3.0907 |                     22.018  |                     12.1059 |                      13.8517 |                      18.736  |                       21.4379 |                       6.7256 |                            28.2487 |                     -32.919  |                   31.7545 |                    272.6   |              276.008 |                   265.063 |                   250.519 |         48.3439 |         32.4409 |      0.3017 |             1.4402 |          -1.1385 |                   50.0121 |             38.5455 |             18.0246 |                2.4525 |                            8.0651 |             0.4551 |                  0.4985 |  -0.6307 |              -2.8188 |                  -1.0827 |                 0.8892 |                 1.1613 |                 1.0804 |                -2.1383 |          -0.0245 |    -6.8661 |            53.1324 |             0.3292 |                       0.3731 |            0.1033 |                        0.3168 |         -0.0518 |            -1.5593 |                    -1.9612 |                        -0.8894 | 40.6707 | 34.2196 | 53.573  |                         -0.6448 |                     -7.0164 |                                  5.6181 |                -10.3613 |                   -9.5394 |                  -0.8219 |               0.0411 |    -22.4462 |                -21.1081 |                 -4.3189 |       36.2295 |                    5883.35 | 53.9827 |                  48.2126 |                  42.5356 |                 23.8305 |       67.2632 |   47.9699 | -0.0071 |  112.863  |  120.363  |                  -0.2751 |              58.3333 |                     -0.8397 |               0 |                1 |           1 |                       -0.852  |                0.0123 |                  0.8331 |
        | 2025-12-26 |            46.9441 |      -51.1363 |               0      |                64.2857 |           -64.2857 |                  -25.6932 |                -0.1697 |                            -0.1974 |  735552           |               51.2159 |                        0.0008 |                                    0.0044 |                                 -0.0036 |                      0.2126 |                        -0.0488 |                                     0.0046 |                                  -0.0534 |                      -0.6819 |                     20.9257 |                     11.2412 |                      12.8623 |                      17.9861 |                       20.58   |                       6.7256 |                            27.2889 |                     -27.7033 |                   33.1185 |                    272.6   |              276.098 |                   264.961 |                   250.519 |         48.8637 |         42.545  |      0.2126 |             1.1946 |          -0.982  |                   49.1689 |             34.6217 |             29.5651 |                1.7619 |                            6.4893 |            -0.3028 |                  0.2151 |  -0.5595 |              -2.1658 |                   0.0054 |                 0.9091 |                 1.1011 |                 1.1553 |                -1.346  |          -0.0193 |    -5.3614 |            55.49   |             0.277  |                       0.4022 |            0.0564 |                        0.2631 |         -0.0522 |            -1.1484 |                    -1.5593 |                        -0.8224 | 43.4017 | 37.2803 | 55.6445 |                         -0.4625 |                     -6.9074 |                                  3.113  |                 -9.0825 |                   -9.3871 |                   0.3046 |               0.0206 |    -20.284  |                -22.0716 |                 -2.8918 |       -3.8045 |                    5879.54 | 53.9827 |                  48.5314 |                  33.7903 |                  7.3734 |       39.8837 |   48.2486 | -0.0094 |  120.453  |  119.909  |                  -0.284  |              58.3333 |                     -0.7927 |               1 |                0 |           1 |                       -0.7986 |                0.0095 |                  0.7973 |
        | 2025-12-29 |            48.1203 |      -48.4089 |              35.7143 |                57.1429 |           -21.4286 |                  -30.5671 |                -0.1563 |                            -0.1782 |       1.7719e+06  |               57.3149 |                        0.0006 |                                    0.0036 |                                 -0.003  |                      0.169  |                        -0.0817 |                                    -0.0126 |                                  -0.0691 |                       0.1103 |                     20.0593 |                     10.4382 |                      12.4518 |                      17.3861 |                       20.7398 |                       8.7965 |                            26.5057 |                     -21.8633 |                   36.4164 |                    270.612 |              276.183 |                   265.068 |                   250.519 |         51.5911 |         49.5995 |      0.169  |             0.9895 |          -0.8205 |                   49.9666 |             40.0245 |             37.7306 |                1.4003 |                            5.217  |             0.5323 |                  0.7015 |  -0.4662 |              -2.0654 |                   0.2951 |                 0.9316 |                 1.0955 |                 0.2129 |                -1.7901 |          -0.0149 |    -4.1157 |            54.4742 |             0.2186 |                       0.4134 |            0.0118 |                        0.2104 |         -0.0496 |            -0.8195 |                    -1.1484 |                        -0.6882 | 53.5816 | 42.714  | 75.3166 |                         -0.1913 |                     -6.4822 |                                  1.194  |                 -7.5042 |                   -8.7594 |                   1.2553 |               0.0103 |    -19.6328 |                -21.7468 |                 -1.5792 |        5.5886 |                    5885.13 | 53.9827 |                  49.0098 |                  34.5775 |                 19.7029 |       57.1631 |   49.2247 | -0.0088 |  110.988  |  114.995  |                  -0.1531 |              58.3333 |                     -1.0766 |               1 |                0 |           1 |                       -0.7244 |                0.0103 |                  0.854  |
        | 2025-12-30 |            43.4593 |      -53.5607 |              28.5714 |                50      |           -21.4286 |                  -35.5284 |                -0.1288 |                            -0.1608 | -464807           |               54.1042 |                        0.0003 |                                    0.003  |                                 -0.0027 |                      0.0788 |                        -0.1122 |                                    -0.0325 |                                  -0.0797 |                      -2.3582 |                     19.2762 |                      9.6926 |                      11.6321 |                      16.8441 |                       20.2146 |                       9.095  |                            25.712  |                     -21.7389 |                   38.6752 |                    270.612 |              276.183 |                   265.068 |                   250.519 |         46.4393 |         48.9647 |      0.0788 |             0.8074 |          -0.7285 |                   48.4209 |             29.5551 |             34.7338 |                0.6843 |                            4.0838 |             0.15   |                  0.4444 |  -0.3773 |              -1.9448 |                   0.3866 |                 0.9145 |                 1.1096 |                 0.0857 |                -1.708  |          -0.0148 |    -4.0858 |            53.5704 |             0.2174 |                       0.4141 |           -0.0182 |                        0.1612 |         -0.0465 |            -0.4022 |                    -0.8195 |                        -0.6065 | 57.9069 | 47.7783 | 78.1641 |                          0.0877 |                     -6.3714 |                                 -0.3191 |                 -7.7102 |                   -8.4097 |                   0.6995 |               0.0051 |    -20.2725 |                -20.6589 |                 -0.7486 |       -3.2998 |                    5881.83 | 53.9827 |                  48.8135 |                  50.5959 |                  3.8001 |       36.7617 |   50.4639 | -0.0122 |  113.905  |  105.452  |                  -0.2379 |              58.3333 |                     -1.0873 |               0 |                1 |           1 |                       -0.6718 |                0.0069 |                  0.7814 |
        | 2025-12-31 |            38.2003 |      -62.8029 |              21.4286 |                42.8571 |           -21.4286 |                  -56.9136 |                -0.0887 |                            -0.1381 |      -4.82705e+06 |               46.4079 |                       -0.0003 |                                    0.0023 |                                 -0.0026 |                     -0.0897 |                        -0.1258 |                                    -0.0512 |                                  -0.0746 |                      -1.5169 |                     18.7176 |                      9.0003 |                      11.3294 |                      16.2589 |                       20.4663 |                      11.4565 |                            24.6539 |                     -37.4456 |                   34.0262 |                    270.248 |              276.821 |                   265.6   |                   250.867 |         37.1971 |         45.0758 |     -0.0897 |             0.628  |          -0.7176 |                   45.6902 |             12.0094 |             27.1964 |               -0.6702 |                            2.8953 |            -0.6218 |                  0.057  |  -0.536  |              -1.6049 |                   0.515  |                 0.9113 |                 1.1148 |                -0.0091 |                -1.9324 |          -0.0248 |    -6.896  |            52.5944 |             0.3745 |                       0.3956 |           -0.0452 |                        0.1157 |         -0.0431 |            -0.1073 |                    -0.4022 |                        -0.6548 | 57.905  | 51.1539 | 71.4071 |                          0.1423 |                     -7.1079 |                                 -1.6769 |                -10.1732 |                   -8.9975 |                  -1.1757 |               0.0026 |    -23.361  |                -20.8876 |                 -0.6816 |      -19.3794 |                    5862.45 | 53.9827 |                  47.7724 |                  43.3308 |                 -9.9432 |       24.882  |   52.0466 | -0.0166 |   99.0847 |   92.3301 |                  -0.3998 |              50      |                     -1.4421 |               0 |                1 |          -1 |                       -0.6071 |                0.0023 |                  0.6255 |
        """
        self._check_arguments(period, close_column, window=window)
        validate_window("window", window, 2)
        check_period(
            period, ["intraday", "daily", "weekly", "monthly", "quarterly", "yearly"]
        )
        if period == "intraday" and self._historical_data[period].empty:
            raise InvalidArgumentError(
                "Please define the 'intraday_period' parameter when initializing the Toolkit."
            )

        momentum_indicators: dict = {}

        momentum_indicators["Money Flow Index"] = self.get_money_flow_index(
            period=period, close_column=close_column, window=window
        )

        momentum_indicators["Williams %R"] = self.get_williams_percent_r(
            period=period, close_column=close_column, window=window
        )

        aroon_indicator = self.get_aroon_indicator(period=period, window=window)

        momentum_indicators["Aroon Indicator Up"] = aroon_indicator["Aroon Up"]
        momentum_indicators["Aroon Indicator Down"] = aroon_indicator["Aroon Down"]
        momentum_indicators["Aroon Oscillator"] = aroon_indicator["Aroon Oscillator"]

        momentum_indicators["Commodity Channel Index"] = (
            self.get_commodity_channel_index(
                period=period, close_column=close_column, window=window
            )
        )

        relative_vigor_index = self.get_relative_vigor_index(
            period=period, close_column=close_column
        )

        momentum_indicators["Relative Vigor Index"] = relative_vigor_index[
            "Relative Vigor Index"
        ]
        momentum_indicators["Relative Vigor Index Signal Line"] = relative_vigor_index[
            "Signal Line"
        ]

        momentum_indicators["Force Index"] = self.get_force_index(
            period=period, close_column=close_column, window=window
        )
        momentum_indicators["Ultimate Oscillator"] = self.get_ultimate_oscillator(
            period=period, close_column=close_column
        )
        percentage_price_oscillator = self.get_moving_average_convergence_divergence(
            period=period, close_column=close_column, method="percentage"
        )

        momentum_indicators["Percentage Price Oscillator"] = (
            percentage_price_oscillator["Percentage Price Oscillator"]
        )
        momentum_indicators["Percentage Price Oscillator Signal Line"] = (
            percentage_price_oscillator["Signal Line"]
        )
        momentum_indicators["Percentage Price Oscillator Histogram"] = (
            percentage_price_oscillator["Histogram"]
        )
        # The MACD line, in the order of the tickers of the single-output indicators.
        momentum_indicators["Absolute Price Oscillator"] = (
            self.get_moving_average_convergence_divergence(
                period=period, close_column=close_column
            )["MACD Line"].reindex(
                columns=self._historical_data[period]["Close"].columns
            )
        )

        percentage_volume_oscillator = self.get_percentage_volume_oscillator(
            period=period
        )

        momentum_indicators["Percentage Volume Oscillator"] = (
            percentage_volume_oscillator["Percentage Volume Oscillator"]
        )
        momentum_indicators["Percentage Volume Oscillator Signal Line"] = (
            percentage_volume_oscillator["Signal Line"]
        )
        momentum_indicators["Percentage Volume Oscillator Histogram"] = (
            percentage_volume_oscillator["Histogram"]
        )

        momentum_indicators["Detrended Price Oscillator"] = (
            self.get_detrended_price_oscillator(
                period=period, close_column=close_column, window=window
            )
        )
        momentum_indicators["Average Directional Index"] = (
            self.get_average_directional_index(
                period=period, close_column=close_column, window=window
            )
        )

        directional_movement_index = self.get_directional_movement_index(
            period=period, close_column=close_column, window=window
        )

        momentum_indicators["Plus Directional Movement"] = directional_movement_index[
            "+DM"
        ]
        momentum_indicators["Minus Directional Movement"] = directional_movement_index[
            "-DM"
        ]
        momentum_indicators["Plus Directional Indicator"] = directional_movement_index[
            "+DI"
        ]
        momentum_indicators["Minus Directional Indicator"] = directional_movement_index[
            "-DI"
        ]
        momentum_indicators["Directional Movement Index"] = directional_movement_index[
            "DX"
        ]
        momentum_indicators["Average Directional Index Rating"] = (
            self.get_average_directional_index(
                period=period, close_column=close_column, window=window, method="rating"
            )
        )
        momentum_indicators["Chande Momentum Oscillator"] = (
            self.get_chande_momentum_oscillator(
                period=period, close_column=close_column, window=window
            )
        )
        momentum_indicators["Intraday Momentum Index"] = (
            self.get_relative_strength_index(
                period=period,
                close_column=close_column,
                window=window,
                method="intraday",
            )
        )

        ichimoku_cloud = self.get_ichimoku_cloud(period=period)

        momentum_indicators["Ichimoku Conversion Line"] = ichimoku_cloud[
            "Conversion Line"
        ]
        momentum_indicators["Ichimoku Base Line"] = ichimoku_cloud["Base Line"]
        momentum_indicators["Ichimoku Leading Span A"] = ichimoku_cloud[
            "Leading Span A"
        ]
        momentum_indicators["Ichimoku Leading Span B"] = ichimoku_cloud[
            "Leading Span B"
        ]

        stochastic_oscillator = self.get_stochastic_oscillator(
            period=period, close_column=close_column, window=window
        )

        momentum_indicators["Stochastic %K"] = stochastic_oscillator["Stochastic %K"]
        momentum_indicators["Stochastic %D"] = stochastic_oscillator["Stochastic %D"]

        macd = self.get_moving_average_convergence_divergence(
            period=period, close_column=close_column
        )

        momentum_indicators["MACD Line"] = macd["MACD Line"]
        momentum_indicators["MACD Signal Line"] = macd["Signal Line"]
        momentum_indicators["MACD Histogram"] = macd["Histogram"]

        momentum_indicators["Relative Strength Index"] = (
            self.get_relative_strength_index(
                period=period, close_column=close_column, window=window
            )
        )

        stochastic_rsi = self.get_stochastic_oscillator(
            period=period, close_column=close_column, window=window, method="rsi"
        )

        momentum_indicators["Stochastic RSI %K"] = stochastic_rsi["Stochastic RSI %K"]
        momentum_indicators["Stochastic RSI %D"] = stochastic_rsi["Stochastic RSI %D"]

        true_strength_index = self.get_true_strength_index(
            period=period, close_column=close_column
        )

        momentum_indicators["True Strength Index"] = true_strength_index[
            "True Strength Index"
        ]
        momentum_indicators["True Strength Index Signal Line"] = true_strength_index[
            "Signal Line"
        ]
        momentum_indicators["Balance of Power"] = self.get_balance_of_power(
            period=period, close_column=close_column
        )
        momentum_indicators["Internal Bar Strength"] = self.get_internal_bar_strength(
            period=period, close_column=close_column
        )
        momentum_indicators["Qstick"] = self.get_qstick(
            period=period, close_column=close_column, window=window
        )

        momentum_indicators["Awesome Oscillator"] = self.get_awesome_oscillator(
            period=period, close_column=close_column
        )
        momentum_indicators["Accelerator Oscillator"] = self.get_awesome_oscillator(
            period=period, close_column=close_column, method="accelerator"
        )

        vortex_indicator = self.get_vortex_indicator(
            period=period, close_column=close_column, window=window
        )

        momentum_indicators["Vortex Indicator VI+"] = vortex_indicator["VI+"]
        momentum_indicators["Vortex Indicator VI-"] = vortex_indicator["VI-"]

        elder_ray_index = self.get_elder_ray_index(
            period=period, close_column=close_column
        )

        momentum_indicators["Elder Ray Bull Power"] = elder_ray_index["Bull Power"]
        momentum_indicators["Elder Ray Bear Power"] = elder_ray_index["Bear Power"]

        momentum_indicators["Rate of Change"] = self.get_rate_of_change(
            period=period, close_column=close_column, window=window
        )
        momentum_indicators["Momentum"] = self.get_rate_of_change(
            period=period, close_column=close_column, window=window, method="absolute"
        )

        momentum_indicators["Choppiness Index"] = self.get_choppiness_index(
            period=period, close_column=close_column, window=window
        )
        momentum_indicators["Efficiency Ratio"] = self.get_efficiency_ratio(
            period=period, close_column=close_column, window=window
        )
        momentum_indicators["Vertical Horizontal Filter"] = (
            self.get_vertical_horizontal_filter(
                period=period, close_column=close_column, window=window
            )
        )

        know_sure_thing = self.get_know_sure_thing(
            period=period, close_column=close_column
        )

        momentum_indicators["Know Sure Thing"] = know_sure_thing["KST"]
        momentum_indicators["Know Sure Thing Signal Line"] = know_sure_thing[
            "Signal Line"
        ]

        momentum_indicators["Coppock Curve"] = self.get_coppock_curve(
            period=period, close_column=close_column
        )

        fisher_transform = self.get_fisher_transform(
            period=period, close_column=close_column
        )

        momentum_indicators["Fisher Transform"] = fisher_transform["Fisher Transform"]
        momentum_indicators["Fisher Transform Trigger"] = fisher_transform["Trigger"]
        momentum_indicators["Inverse Fisher Transform RSI"] = (
            self.get_inverse_fisher_transform_rsi(
                period=period, close_column=close_column
            )
        )

        kdj_indicator = self.get_kdj_indicator(period=period, close_column=close_column)

        momentum_indicators["KDJ K"] = kdj_indicator["K"]
        momentum_indicators["KDJ D"] = kdj_indicator["D"]
        momentum_indicators["KDJ J"] = kdj_indicator["J"]
        momentum_indicators["Premier Stochastic Oscillator"] = (
            self.get_premier_stochastic_oscillator(
                period=period, close_column=close_column
            )
        )

        stochastic_momentum_index = self.get_stochastic_momentum_index(
            period=period, close_column=close_column
        )

        momentum_indicators["Stochastic Momentum Index"] = stochastic_momentum_index[
            "Stochastic Momentum Index"
        ]
        momentum_indicators["Stochastic Momentum Index Signal Line"] = (
            stochastic_momentum_index["Signal Line"]
        )

        smi_ergodic_indicator = self.get_true_strength_index(
            period=period, close_column=close_column, method="ergodic"
        )

        momentum_indicators["SMI Ergodic Indicator"] = smi_ergodic_indicator[
            "SMI Ergodic Indicator"
        ]
        momentum_indicators["SMI Ergodic Signal Line"] = smi_ergodic_indicator[
            "Signal Line"
        ]
        momentum_indicators["SMI Ergodic Oscillator"] = smi_ergodic_indicator[
            "Histogram"
        ]
        momentum_indicators["Schaff Trend Cycle"] = self.get_schaff_trend_cycle(
            period=period, close_column=close_column
        )

        wavetrend_oscillator = self.get_wavetrend_oscillator(
            period=period, close_column=close_column
        )

        momentum_indicators["WaveTrend"] = wavetrend_oscillator["WaveTrend"]
        momentum_indicators["WaveTrend Signal Line"] = wavetrend_oscillator[
            "Signal Line"
        ]
        momentum_indicators["Derivative Oscillator"] = self.get_derivative_oscillator(
            period=period, close_column=close_column
        )

        swing_index = self.get_swing_index(period=period, close_column=close_column)

        momentum_indicators["Swing Index"] = swing_index["Swing Index"]
        momentum_indicators["Accumulative Swing Index"] = swing_index[
            "Accumulative Swing Index"
        ]

        quantitative_qualitative_estimation = (
            self.get_quantitative_qualitative_estimation(
                period=period, close_column=close_column
            )
        )

        momentum_indicators["QQE"] = quantitative_qualitative_estimation["QQE"]
        momentum_indicators["QQE RSI Moving Average"] = (
            quantitative_qualitative_estimation["RSI Moving Average"]
        )
        momentum_indicators["Dynamic Momentum Index"] = (
            self.get_relative_strength_index(
                period=period, close_column=close_column, method="dynamic"
            )
        )
        momentum_indicators["Price Zone Oscillator"] = self.get_price_zone_oscillator(
            period=period, close_column=close_column
        )
        momentum_indicators["Connors RSI"] = self.get_relative_strength_index(
            period=period, close_column=close_column, method="connors"
        )
        momentum_indicators["Inertia"] = self.get_inertia(
            period=period, close_column=close_column
        )
        momentum_indicators["Bias"] = self.get_bias(
            period=period, close_column=close_column
        )

        brar = self.get_brar(period=period, close_column=close_column)

        momentum_indicators["BRAR AR"] = brar["AR"]
        momentum_indicators["BRAR BR"] = brar["BR"]
        momentum_indicators["Pretty Good Oscillator"] = self.get_pretty_good_oscillator(
            period=period, close_column=close_column
        )
        momentum_indicators["Psychological Line"] = self.get_psychological_line(
            period=period, close_column=close_column
        )
        momentum_indicators["Volatility-Based Momentum"] = (
            self.get_volatility_based_momentum(period=period, close_column=close_column)
        )

        archer_moving_average_trends = self.get_archer_moving_average_trends(
            period=period, close_column=close_column
        )

        momentum_indicators["AMAT Long Run"] = archer_moving_average_trends["Long Run"]
        momentum_indicators["AMAT Short Run"] = archer_moving_average_trends[
            "Short Run"
        ]
        momentum_indicators["TTM Trend"] = self.get_ttm_trend(
            period=period, close_column=close_column
        )
        momentum_indicators["Correlation Trend Indicator"] = (
            self.get_correlation_trend_indicator(
                period=period, close_column=close_column, window=window
            )
        )
        momentum_indicators["Forecast Oscillator"] = self.get_forecast_oscillator(
            period=period, close_column=close_column, window=window
        )
        momentum_indicators["Projection Oscillator"] = self.get_projection_oscillator(
            period=period, close_column=close_column, window=window
        )

        trend_detection_index = self.get_trend_detection_index(
            period=period, close_column=close_column
        )

        momentum_indicators["Trend Detection Index"] = trend_detection_index["TDI"]
        momentum_indicators["TDI Direction Indicator"] = trend_detection_index[
            "Direction Indicator"
        ]
        momentum_indicators["DV Intermediate Oscillator"] = (
            self.get_dv_intermediate_oscillator(
                period=period, close_column=close_column
            )["DVI"]
        )

        self._momentum_indicators = pd.concat(momentum_indicators, axis=1)

        self._momentum_indicators = apply_rounding(
            self._momentum_indicators,
            rounding if rounding is not None else self._rounding,
        ).loc[self._start_date : self._end_date]

        if growth:
            self._momentum_indicators_growth = calculate_growth(
                dataset=self._momentum_indicators,
                lag=lag,
                rounding=rounding if rounding is not None else self._rounding,
                axis="index",
            )

        if standardize:
            standardize_rounding = rounding if rounding is not None else self._rounding
            if growth:
                self._momentum_indicators_growth = calculate_standardization(
                    dataset=self._momentum_indicators_growth,
                    rounding=standardize_rounding,
                    axis="rows",
                )
            else:
                self._momentum_indicators = calculate_standardization(
                    dataset=self._momentum_indicators,
                    rounding=standardize_rounding,
                    axis="rows",
                )

        if len(self._tickers) == 1:
            return (
                self._momentum_indicators_growth.xs(
                    self._tickers[0], level=1, axis="columns"
                )
                if growth
                else self._momentum_indicators.xs(
                    self._tickers[0], level=1, axis="columns"
                )
            )

        return self._momentum_indicators_growth if growth else self._momentum_indicators

    @handle_portfolio
    @handle_errors
    def get_money_flow_index(
        self,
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
        Calculate the Money Flow Index (MFI): how strongly money flows into or out of a security, using price and
        volume.

        The Money Flow Index of Gene Quong and Avrum Soudack (1989) is a momentum indicator that measures the
        strength and direction of money flowing in and out of a security by considering both price and volume. It is
        built like the Relative Strength Index, with the money flow of each period in place of the price change, and
        is also called the volume-weighted RSI.

        The formula for the Money Flow Index is as follows:

        - MFI = 100 - (100 / (1 + Positive Money Flow / Negative Money Flow))

        Where the Typical Price is $$(High + Low + Close) / 3$$, the money flow of a period its Typical Price times its
        Volume, and the Positive Money Flow and Negative Money Flow the sums of the money flow over the last n periods, 14
        by default, on the periods the Typical Price rose and fell. A period whose Typical Price did not change counts in
        neither sum. With the dividend-adjusted close, the high and the low are adjusted by the same factor, while the
        volume is the number of shares traded. The MFI runs from 0 to 100: high readings show money flowing in, which can
        mark an overbought market, low readings money flowing out.

        An MFI of 80 means four fifths of the money flow of the window came on rising days. Because the volume weighs each
        day, a rise on heavy volume counts for more than a rise on light volume, which is the difference with the Relative
        Strength Index: the MFI asks whether the trading itself backs the move. A divergence between the MFI and the
        price, such as a new price high with a lower MFI peak, is read as a warning that the move is not carried by
        volume.

        The money flow is classified by the direction of the typical price only, so a day that rose by a cent on record
        volume counts its whole volume as positive, and the size of the move does not matter. A window without a single
        falling day gives 100 and one without a rising day 0, so the extremes come easily over a short window. Volume
        spikes from index rebalancing, option expiries or block trades dominate the sums without saying anything about
        demand, and volume data differ between sources and venues. The MFI is bounded and comparable across tickers in its
        level, unlike the On-Balance Volume and the Accumulation/Distribution Line, which accumulate the volume into a
        running total, and the Chaikin Money Flow, which weighs the volume by the close's position in the range.

        For more information, see the following sources:

        - Quong, G. & Soudack, A. (1989). "Volume-Weighted RSI: Money Flow." Technical Analysis of Stocks &
          Commodities, 7(3), 76-77.

        Referenced against:
        - TA-Lib, MFI: https://ta-lib.org/functions/mfi.html

        Also known as: MFI, volume-weighted RSI.

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The name of the column containing the close prices.
                Defaults to "Adj Close", in which case the open, high and low prices are adjusted
                for dividends in the same way.
            window (int, optional): The number of periods for calculating the MFI.
                Defaults to 14.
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
            pd.Series or pd.DataFrame: Money Flow Index (MFI) values.

        Notes:
        - The MFI agrees with TA-Lib's MFI.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["^IXIC"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_money_flow_index().tail(5)
        ```

        Which returns:

        | Date       |   ^IXIC |   Benchmark |
        |:-----------|--------:|------------:|
        | 2025-12-24 | 49.2154 |     53.8187 |
        | 2025-12-26 | 47.7867 |     52.3146 |
        | 2025-12-29 | 48.6922 |     51.9588 |
        | 2025-12-30 | 48.8975 |     52.4467 |
        | 2025-12-31 | 42.2704 |     45.3999 |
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

        money_flow_index = calculate_per_ticker(
            historical_data,
            ["High", "Low", close_column, "Volume"],
            momentum_model.get_money_flow_index,
            window,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=money_flow_index,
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
    def get_williams_percent_r(
        self,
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
        Calculate the Williams Percent R (Williams %R): where the close lies within the high-low range of a window,
        from 0 (at the high) to -100 (at the low), to show overbought and oversold levels.

        The Williams %R of Larry Williams (1973) is a momentum indicator that measures the level of the close price
        relative to the high-low range over a certain number of periods.

        The formula for the Williams %R is as follows:

        - Williams R = (Highest High - Close) / (Highest High - Lowest Low) * -100

        Where the Highest High and the Lowest Low are the highest high and the lowest low of the last n periods, the
        current one included, and Close the close of the current period. With the dividend-adjusted close, the high and
        the low are adjusted by the same factor, so the close cannot fall outside the range around an ex-dividend day. A
        window without any range, where the highest high equals the lowest low, leaves the value undefined.

        Williams %R answers where the latest close stands within the recent range: -50 is the middle, 0 a close at the
        highest high of the window and -100 a close at the lowest low. It is the Fast Stochastic %K of George Lane shifted
        down by 100 and on an inverted scale, so both carry the same information; Williams (1973) presented it upside
        down, with the top of the range at 0. Readings near 0 show a market closing near its highs, which is read as
        overbought, and readings near -100 one closing near its lows, read as oversold.

        Because it is unsmoothed and depends only on the latest close and two extremes, it jumps from one end of the scale
        to the other within a few periods and gives many signals in a sideways market. In a strong uptrend the close keeps
        finishing near the top of the range, so the %R stays near 0 for long stretches and an overbought reading says the
        trend is intact rather than that it is about to turn; the reverse holds in a downtrend. A new high or low that
        enters or leaves the window shifts the whole scale, so the %R can move sharply without any change in the close.
        The window sets its horizon: a short window reacts to the last few days, a long one to the swing of a month or
        more. The Stochastic Oscillator smooths the same ratio with a signal line, and the Ultimate Oscillator, also by
        Williams, combines three windows to reduce the false signals of a single one.

        For more information, see the following sources:

        - Williams, L.R. (1973). "How I Made One Million Dollars Last Year Trading Commodities." Windsor Books.

        Referenced against:
        - TA-Lib, WILLR: https://ta-lib.org/functions/willr.html

        Also known as: Williams percent R, overbought oversold oscillator.

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The name of the column containing the close prices.
                Defaults to "Adj Close", in which case the open, high and low prices are adjusted
                for dividends in the same way.
            window (int, optional): The number of periods for calculating the Williams %R.
                Defaults to 14.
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
            pd.Series or pd.DataFrame: Williams %R values.

        Notes:
        - Williams %R agrees with TA-Lib's WILLR.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["EURUSD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_williams_percent_r().tail(5)
        ```

        Which returns:

        | Date       |   EURUSD |   Benchmark |
        |:-----------|---------:|------------:|
        | 2025-12-26 | -29.4352 |     -6.0166 |
        | 2025-12-28 | -39.9621 |             |
        | 2025-12-29 | -33.5227 |    -16.9802 |
        | 2025-12-30 | -56.8182 |    -20.7239 |
        | 2025-12-31 | -58.8068 |    -43.4088 |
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

        williams_percent_r = calculate_per_ticker(
            historical_data,
            ["High", "Low", close_column],
            momentum_model.get_williams_percent_r,
            window,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=williams_percent_r,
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
    def get_aroon_indicator(
        self,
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
        Calculate the Aroon Indicator: how many periods ago the highest high and the lowest low of a window were,
        which shows whether a trend is starting and how strong it is.

        The Aroon Indicator of Tushar Chande (1995) is an oscillator that measures the strength of a trend and the
        likelihood of its continuation or reversal. It looks at time rather than price: in an uptrend new highs come
        often, so the latest high is recent, and in a downtrend the latest low is.

        The formula for the Aroon Indicator is as follows:

        - Aroon Up = (n - Periods Since High) / n * 100
        - Aroon Down = (n - Periods Since Low) / n * 100
        - Aroon Oscillator = Aroon Up - Aroon Down

        Where the Periods Since High and Periods Since Low count back from the current period to the highest high and the
        lowest low over the current period and the previous n periods, 14 by default; when the extreme occurs twice, the
        most recent one counts. With the dividend-adjusted close, the high and the low are adjusted by the same factor. An
        Aroon Up of 100 means the high of the window was set today, 0 that it was set n periods ago and not exceeded
        since. Here $$n$$ is the `window`.

        The Aroon Oscillator runs from -100 to 100: above zero the latest high is more recent than the latest low, which
        reads as an uptrend, and a reading near 100 or -100 as a strong trend.

        Chande (1995) designed the Aroon, Sanskrit for the light of dawn, to show early whether a trend is starting: in a
        range, highs and lows lose their freshness and both lines drift lower together, and a new trend shows up as one of
        the lines jumping to 100 while the other stays low. Because it counts time and not price, the size of the new high
        does not matter: a high one cent above the old one counts as much as a breakout.

        That same property is its main weakness. A single spike that sets the high of the window holds Aroon Up at a high
        level for n periods and then makes it drop to zero at once when it leaves the window, without any change in the
        current price. In a range, both lines move up and down in steps, and the oscillator crosses zero often. The window
        defines what a trend is: a 14-period window reacts to a few weeks of daily data and misses longer trends. The
        Average Directional Index measures trend strength from the size of the moves, and the Donchian Channels use the
        same highest high and lowest low as price levels.

        For more information, see the following sources:

        - Chande, T.S. (1995). "The Time Price Oscillator." Technical Analysis of Stocks & Commodities, 13(9),
          369-374.

        Referenced against:
        - TA-Lib, AROON: https://ta-lib.org/functions/aroon.html
        - TA-Lib, AROONOSC: https://ta-lib.org/functions/aroonosc.html

        Also known as: Aroon Up, Aroon Down, Aroon Oscillator, AROONOSC, trend strength.

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close".
            window (int, optional): The number of periods for calculating the Aroon Indicator.
                Defaults to 14.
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
            pd.Series or pd.DataFrame:
            Aroon Indicator values for the upward and downward trends and the Aroon Oscillator.

        Notes:
        - Aroon Up and Aroon Down agree with TA-Lib's AROON, and the Aroon Oscillator TA-Lib's AROONOSC.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["GCUSD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_aroon_indicator().xs("GCUSD", level=1, axis="columns").tail(5)
        ```

        Which returns:

        | Date       |   Aroon Down |   Aroon Oscillator |   Aroon Up |
        |:-----------|-------------:|-------------------:|-----------:|
        | 2025-12-26 |       0      |           100      |   100      |
        | 2025-12-28 |       0      |            92.8571 |    92.8571 |
        | 2025-12-29 |       0      |            85.7143 |    85.7143 |
        | 2025-12-30 |      14.2857 |            64.2857 |    78.5714 |
        | 2025-12-31 |     100      |           -28.5714 |    71.4286 |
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

        aroon_indicator = calculate_per_ticker(
            historical_data, ["High", "Low"], momentum_model.get_aroon_indicator, window
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=aroon_indicator,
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
    def get_commodity_channel_index(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        window: int = 14,
        constant: float = 0.015,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the Commodity Channel Index (CCI): how far the typical price lies from its average, in units of
        its mean deviation, to show cyclical turns and overbought and oversold levels.

        The Commodity Channel Index of Donald Lambert (1980) is an oscillator that measures the current price level
        relative to an average price level over a specified period. Lambert designed it to find the cyclical turns
        of commodities.

        The formula for the Commodity Channel Index is as follows:

        - CCI = (Typical Price - SMA(Typical Price)) / (Constant * Mean Deviation)

        Where the Typical Price is $$(High + Low + Close) / 3$$ of every period, SMA(Typical Price) its simple moving
        average over the window, the Mean Deviation the mean absolute deviation of the typical prices of the window from
        that same average, and the constant Lambert's 0.015. With the dividend-adjusted close, the high and the low are
        adjusted by the same factor, so the typical price stays consistent around ex-dividend days. Here Constant is the
        `constant`.

        The CCI is a deviation in units of the mean deviation, scaled up by 1 / 0.015: a reading of 100 means the typical
        price sits 1.5 mean deviations above its average and -100 that far below it. Lambert (1980) chose the constant so
        that most readings, by his account about 70% to 80%, fall between -100 and 100, which makes the readings outside
        that band the unusual ones. He used them to time the start of a cyclical move rather than to fade it: a rise above
        100 marked the start of an up-cycle, closed when the CCI fell back below 100, and a fall below -100 the start of a
        down-cycle. Readings far above 100 show an unusually high price, read as an overbought market by some and as a
        strong uptrend by others, and readings below -100 the reverse.

        The CCI has no fixed bounds, and the readings it can reach grow with the window, as one extreme price weighs less
        in the average of a long window than of a short one; 100 on a short window is therefore a different event from 100
        on a long one, and the share of readings outside the band depends on the window and the asset. In a sustained
        trend the CCI can stay beyond 100 for a long time, so an overbought reading is no reversal signal on its own. The
        mean deviation reacts less to a single large move than a standard deviation does, which makes the CCI more extreme
        after a shock than a z-score of the price would be. Close relatives are the Bollinger %B, which measures the same
        distance in standard deviations, and the Stochastic Oscillator and Williams %R, which place the close within the
        high-low range instead of around an average.

        For more information, see the following sources:

        - Lambert, D.R. (1980). "Commodity Channel Index: Tool for Trading Cyclic Trends." Commodities, October
          1980; reprinted in Technical Analysis of Stocks & Commodities, 1(5), 120-122.

        Referenced against:
        - TA-Lib, CCI: https://ta-lib.org/functions/cci.html

        Also known as: CCI, cyclical trend indicator.

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column in the historical data that represents
                Defaults to "Adj Close", in which case the open, high and low prices are adjusted
                for dividends in the same way.
            window (int, optional): The number of periods for calculating the CCI, at least 2.
                Defaults to 14.
            constant (float, optional): Constant multiplier used in the CCI calculation.
                Defaults to 0.015.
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
            pd.Series or pd.DataFrame: Commodity Channel Index (CCI) values.

        Notes:
        - With the default `constant` of 0.015, the CCI agrees with TA-Lib's CCI.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["CLUSD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_commodity_channel_index().tail(5)
        ```

        Which returns:

        | Date       |   CLUSD |   Benchmark |
        |:-----------|--------:|------------:|
        | 2025-12-26 | 15.2689 |    144.032  |
        | 2025-12-28 | -1.512  |             |
        | 2025-12-29 | 51.2665 |     82.3342 |
        | 2025-12-30 | 69.184  |     67.1731 |
        | 2025-12-31 | 38.1997 |     13.3141 |
        """
        self._check_arguments(period, close_column, window=window)
        # The mean deviation of the typical price needs two periods.
        validate_window("window", window, 2)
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

        commodity_channel_index = calculate_per_ticker(
            historical_data,
            ["High", "Low", close_column],
            momentum_model.get_commodity_channel_index,
            window,
            constant,
        ).loc[self._start_date : self._end_date]
        return finalize_dataset(
            dataset=commodity_channel_index,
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
    def get_relative_vigor_index(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        window: int = 10,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the Relative Vigor Index (RVI): how strongly the close ends above the open relative to the range,
        which shows the conviction behind a move.

        The Relative Vigor Index of John Ehlers (2002) measures the conviction behind a move by comparing where each
        period closes relative to its open with the period's full high-low range: in an uptrend prices tend to close
        above their open, in a downtrend below it.

        The formula for the Relative Vigor Index is as follows:

        - Numerator = ((Close - Open) + 2 * (Close(t-1) - Open(t-1)) + 2 * (Close(t-2) - Open(t-2)) + (Close(t-3) -
          Open(t-3))) / 6
        - Denominator = ((High - Low) + 2 * (High(t-1) - Low(t-1)) + 2 * (High(t-2) - Low(t-2)) + (High(t-3) -
          Low(t-3))) / 6
        - RVI = SMA(Numerator, n) / SMA(Denominator, n)
        - Signal Line = (RVI + 2 * RVI(t-1) + 2 * RVI(t-2) + RVI(t-3)) / 6

        Where the Numerator and the Denominator smooth the body and the range with the symmetric weights 1, 2, 2, 1 over
        the current and three prior periods, and the Signal Line smooths the RVI the same way. Here $$n$$ is the `window`.

        The RVI usually lies between -1 and 1 and is positive when closes sit above opens.
        Crossovers of the RVI and its signal line serve as the trigger, and a divergence from
        price warns that a move lacks conviction.

        For more information, see the following sources:

        - Ehlers, J.F. (2002). "Relative Vigor Index." Technical Analysis of Stocks & Commodities, 20(1), 16-20.

        Also known as: RVGI, vigor index.

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column in the historical data that represents
                the closing prices. Defaults to "Adj Close", in which case the open, high and
                low prices are adjusted for dividends in the same way.
            window (int, optional): The number of periods for the averages of the numerator
                and denominator. Defaults to 10, Ehlers' setting.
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
            pd.Series or pd.DataFrame: Relative Vigor Index and Signal Line values.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["^HSI"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_relative_vigor_index().xs("^HSI", level=1, axis="columns").tail(5)
        ```

        Which returns:

        | Date       |   Relative Vigor Index |   Signal Line |
        |:-----------|-----------------------:|--------------:|
        | 2025-12-24 |                -0.0322 |       -0.0822 |
        | 2025-12-26 |                        |               |
        | 2025-12-29 |                -0.0004 |       -0.0522 |
        | 2025-12-30 |                -0.0074 |       -0.0247 |
        | 2025-12-31 |                -0.03   |       -0.013  |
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

        relative_vigor_index = calculate_per_ticker(
            historical_data,
            ["Open", "High", "Low", close_column],
            momentum_model.get_relative_vigor_index,
            window,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=relative_vigor_index,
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
    def get_force_index(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        window: int | None = None,
        method: Literal["standard", "cumulative"] = "standard",
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the Force Index or the Cumulative Force Index (CFI): the price change times the volume, smoothed
        (and added up over time for the CFI), which shows the force of the buyers or sellers behind a move.

        The Force Index measures the force behind a price move by combining its direction, its size and the volume
        traded on it. Alexander Elder introduced it to answer a question that neither price nor volume answers alone:
        how much conviction is there behind a move? A large change on heavy volume shows strong force, a large change
        on thin volume or a small change on heavy volume shows little. Where On-Balance Volume adds the whole volume
        of an up close however small the move, the Force Index weights the volume with the size of the move.

        The formula for the Force Index starts from the raw force of each period, the change of the close times the
        volume:

        - Raw Force Index = (Close - Close(t-1)) * Volume

        The Force Index smooths the raw force with an exponential moving average over the last n periods:

        - Force Index = EMA(Raw Force Index, n)

        Elder uses $$n = 13$$ to follow the trend and $$n = 2$$ to time entries. A positive Force Index means the buyers
        had the upper hand, a negative one the sellers. Elder reads the 13-period Force Index crossing zero as a change of
        trend and a new peak in it as a confirmation of the trend, while divergences between its peaks and the price warn
        of a reversal; he buys the dips of the 2-period Force Index below zero in an uptrend and sells its rises above
        zero in a downtrend. Since it multiplies by the volume, its level depends on the number of shares traded and
        cannot be compared between assets.

        The Cumulative Force Index (CFI) is the running total of the Force Index: it adds up the smoothed force of the
        buyers and sellers over time, as On-Balance Volume adds up the volume, but weighted with the size of each
        move. A heavy session that barely moves the price adds little to it.

        The formula for the Cumulative Force Index starts from the force of each period, the change of the close times
        the volume:

        - Force = (Close - Close(t-1)) * Volume

        The CFI adds the exponential moving average of that force over the last n periods to its value of the period
        before:

        - CFI = CFI(t-1) + EMA(Force, n)

        With $$n = 1$$ there is no smoothing and the Cumulative Force Index is the Weighted On-Balance Volume. As with
        On-Balance Volume, the level of the Cumulative Force Index depends on where the running total starts and on
        the number of shares traded; only its direction and its divergences from the price carry meaning: a CFI that
        rises while the price falls shows that the heavy volume comes with the up moves.

        For more information, see the following sources:

        - Force Index: Elder, A. (1993). "Trading for a Living: Psychology, Trading Tactics, Money Management." John
          Wiley & Sons.

        Referenced against:
        - TA-Lib, EFI (Force Index): https://ta-lib.org/functions/efi.html
        - finta, CFI (Cumulative Force Index): https://github.com/peerchemist/finta/blob/1.3/finta/finta.py#L1585
        - finta, WOBV (Cumulative Force Index): https://github.com/peerchemist/finta/blob/1.3/finta/finta.py#L1506

        Also known as:
        - Force Index: FI, Elder's Force Index, EFI
        - Cumulative Force Index: CFI, Weighted On-Balance Volume, WOBV

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column in the historical data that represents
                the closing prices. Defaults to "Adj Close".
            window (int | None, optional): The number of periods of the EMA that smooths the raw
                Force Index. Defaults to None, which is 13 with method="standard", Elder's setting
                for the trend (2 is his setting for timing entries), and 10 with
                method="cumulative"; 1 gives the Weighted On-Balance Volume.
            method (str, optional): The index. Options are: "standard" (Force Index), "cumulative" (Cumulative Force
                Index, its running total from the start date). Defaults to "standard".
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
            pd.Series or pd.DataFrame: Force Index or Cumulative Force Index values, in price times
            volume.

        Notes:
        - The Force Index agrees with TA-Lib's EFI.
        - The Cumulative Force Index with a window of 1 agrees with finta's WOBV. With a larger window
          every change agrees with that of finta's CFI once the EMAs have converged (after about
          200 periods), but the EMA starts from the simple average of its first `window` values
          while finta's averages from the first value, and the running total keeps the difference
          of the warm-up as a constant offset.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["TLT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_force_index().tail(5)
        ```

        Which returns:

        | Date       |               TLT |    Benchmark |
        |:-----------|------------------:|-------------:|
        | 2025-12-24 |  946514           |  8.27837e+07 |
        | 2025-12-26 | -287501           |  7.05413e+07 |
        | 2025-12-29 |       1.09756e+06 |  3.86575e+07 |
        | 2025-12-30 |  223430           |  2.75431e+07 |
        | 2025-12-31 |      -3.35421e+06 | -2.98818e+07 |
        """
        self._check_arguments(period, close_column, window=window)
        check_option("method", method, ("standard", "cumulative"))
        check_period(
            period, ["intraday", "daily", "weekly", "monthly", "quarterly", "yearly"]
        )
        if period == "intraday":
            if self._historical_data[period].empty:
                raise InvalidArgumentError(
                    "Please define the 'intraday_period' parameter when initializing the Toolkit."
                )
            close_column = "Close"

        if method == "cumulative":
            # A running total starts at the start date, not at the earlier prices.
            force_index = calculate_per_ticker(
                self._historical_data[period].loc[self._start_date :],
                [close_column, "Volume"],
                breadth_model.get_cumulative_force_index,
                window if window is not None else 10,
            )
        else:
            force_index = calculate_per_ticker(
                self._historical_data[period],
                [close_column, "Volume"],
                momentum_model.get_force_index,
                window if window is not None else 13,
            )

        return finalize_dataset(
            dataset=force_index.loc[self._start_date : self._end_date],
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
    def get_ultimate_oscillator(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        window_1: int = 7,
        window_2: int = 14,
        window_3: int = 28,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the Ultimate Oscillator: the buying pressure over three windows combined into one value from 0 to
        100, to show overbought and oversold levels with fewer false signals.

        The Ultimate Oscillator of Larry Williams (1985) is a momentum oscillator that combines short-term, mid-term,
        and long-term price momentum into a single value. Single-window oscillators give false divergences when the
        window does not fit the market; weighting three windows reduces them.

        The formula for the Ultimate Oscillator is as follows:

        - Buying Pressure = Close - min(Low, Close(t-1))
        - Average_i = Sum(Buying Pressure, n_i) / Sum(True Range, n_i)
        - Ultimate Oscillator = 100 * (4 * Average_1 + 2 * Average_2 + Average_3) / 7

        Where the Buying Pressure is the distance of the close above the true low, the lower of the period's low and the
        previous close, the True Range the largest of the period's range and the distances of its high and low from the
        previous close, and i runs over the short, medium and long window (7, 14 and 28 periods by default). Each
        $$Average_i$$ is the share of the true ranges of its window that closed above the true low, a number from 0 to 1.
        The oscillator runs from 0 to 100, with the shortest window weighted four times and the medium window twice as
        much as the longest. With the dividend-adjusted close, the high and the low are adjusted by the same factor. Here
        $$n_i$$ is the `window_i`.

        A reading of 50 means that over the three windows the closes sat, on balance, halfway up the true ranges; readings
        above 50 show closes in the upper part of the ranges, buying pressure, and readings below 50 closes in the lower
        part. Williams (1985) designed it for divergences rather than for levels alone: a buy signal is a bullish
        divergence, a lower low in the price against a higher low in the oscillator with that low below 30, followed by
        the oscillator rising above the high it reached between the two lows; a sell signal mirrors this with a bearish
        divergence above 70. The three windows answer the problem he set out to solve, that a single window gives
        divergences that fail when the market's swing is longer or shorter than the window.

        The weighting makes the oscillator react mostly to the last week of a daily series, so it still turns quickly. As
        a ratio of sums, it ignores how large the ranges are: a quiet week and a violent one with the same closing pattern
        give the same value. Divergences can persist through a strong trend, and the divergence rules need patience: the
        confirmation comes only after the oscillator breaks its intermediate high, often well after the price turned. Gaps
        count through the true low and the true range, so a gap up that closes near its low still counts as buying
        pressure relative to the previous close. Williams %R uses one window and the range alone, and the Stochastic
        Oscillator smooths that ratio; the Average True Range uses the same true ranges as a measure of volatility.

        For more information, see the following sources:

        - Williams, L.R. (1985). "The Ultimate Oscillator." Technical Analysis of Stocks & Commodities, 3(4), 140-141.

        Referenced against:
        - TA-Lib, ULTOSC: https://ta-lib.org/functions/ultosc.html

        Also known as: UO, ultimate momentum oscillator.

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column in the historical data that represents
                Defaults to "Adj Close", in which case the open, high and low prices are adjusted
                for dividends in the same way.
            window_1 (int, optional): The number of periods for the first short-term window.
                Defaults to 7.
            window_2 (int, optional): The number of periods for the second mid-term window.
                Defaults to 14.
            window_3 (int, optional): The number of periods for the third long-term window.
                Defaults to 28.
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
            pd.Series or pd.DataFrame: Ultimate Oscillator values.

        Notes:
        - The Ultimate Oscillator agrees with TA-Lib's ULTOSC. The first period counts with its High —
          Low range and its close minus its low, so the oscillator starts on period `window_3`, one
          period before TA-Lib's.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["^GDAXI"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_ultimate_oscillator().tail(5)
        ```

        Which returns:

        | Date       |   ^GDAXI |   Benchmark |
        |:-----------|---------:|------------:|
        | 2025-12-24 |          |     57.7084 |
        | 2025-12-26 |          |     56.8787 |
        | 2025-12-29 |  56.2772 |     64.508  |
        | 2025-12-30 |  61.9948 |     66.0178 |
        | 2025-12-31 |          |     52.8916 |
        """
        self._check_arguments(
            period,
            close_column,
            window_1=window_1,
            window_2=window_2,
            window_3=window_3,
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

        ultimate_oscillator = calculate_per_ticker(
            historical_data,
            ["High", "Low", close_column],
            momentum_model.get_ultimate_oscillator,
            window_1,
            window_2,
            window_3,
        ).loc[self._start_date : self._end_date]
        return finalize_dataset(
            dataset=ultimate_oscillator,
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
    def get_percentage_volume_oscillator(
        self,
        period: str = "daily",
        short_window: int = 12,
        long_window: int = 26,
        signal_window: int = 9,
        moving_average: str = "exponential",
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the Percentage Volume Oscillator (PVO): the difference between a fast and a slow average of the
        volume as a share of the slow one, which shows whether volume is rising or falling.

        The Percentage Volume Oscillator is the Percentage Price Oscillator applied to volume: the
        difference between a short-term and a long-term EMA of volume as a share of the long-term
        EMA, with a signal line and a histogram as for the MACD.

        The formula for the Percentage Volume Oscillator is as follows:

        - PVO = (MA(Volume, n_short) - MA(Volume, n_long)) / MA(Volume, n_long)
        - Signal Line = EMA(PVO, n_signal)
        - Histogram = PVO - Signal Line

        Where MA is the Exponential Moving Average. With the Simple Moving Average it is the Volume Oscillator (VOSC).
        Here $$n_short$$ is the `short_window`, $$n_long$$ the `long_window` and $$n_signal$$ the `signal_window`.

        A positive PVO means recent volume runs above its longer-term average, which gives weight to
        a breakout or a trend in price; a PVO below zero in a rising market says the move happens on
        thinning volume. Because it is a share of the average volume, the PVO can be compared across
        stocks whatever the number of shares they trade. It says nothing about the direction of
        price.

        For more information, see the following sources:

        - Appel, G. (1979). "The Moving Average Convergence-Divergence Trading Method." Signalert Corp., the
          MACD of which the PVO is the volume counterpart in percent.

        Referenced against:
        - TA-Lib, PVO: https://ta-lib.org/functions/pvo.html
        - pandas-ta-classic, vosc: https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/volume/vosc.py#L12
        - Tulip Indicators, vosc: https://tulipindicators.org/vosc

        Also known as: PVO, volume oscillator, VOSC.

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            short_window (int, optional): The number of periods for the short-term moving average.
                Defaults to 12, as for the PPO and MACD.
            long_window (int, optional): The number of periods for the long-term moving average.
                Defaults to 26, as for the PPO and MACD.
            signal_window (int, optional): The number of periods for the signal line.
                Defaults to 9.
            moving_average (str, optional): The moving average of the volume. Options are:
                "exponential" (Exponential Moving Average), "simple" (Simple Moving Average, which gives the
                Volume Oscillator). The signal line is always an EMA. Defaults to "exponential".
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
            pd.Series or pd.DataFrame: The Percentage Volume Oscillator, Signal Line and Histogram
            as decimals (0.02 is 2%), as the Percentage Price Oscillator.

        Notes:
        - The method retrieves the volumes of the specified `period` and calculates the PVO for each
          asset in the Toolkit instance. Every EMA is seeded with the simple average of its first
          values, so the PVO starts on the `long_window`-th period and the signal line and histogram
          `signal_window` - 1 periods later.
        - A ticker without volume, such as an index or a currency pair, has no PVO.
        - The PVO is a decimal, like the Percentage Price Oscillator, and NaN for a ticker without
          volume. It agrees with TA-Lib's PVO (with its default EMA) divided by 100: TA-Lib's PVO is in
          percent, returns 0 without volume and has no signal line or histogram. With the
          Simple Moving Average it agrees with TA-Lib's PVO with that moving average and the `vosc` of
          pandas-ta-classic and Tulip Indicators, divided by 100.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["NVDA"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_percentage_volume_oscillator().xs("NVDA", level=1, axis="columns").tail(5)
        ```

        Which returns:

        | Date       |   Histogram |   Percentage Volume Oscillator |   Signal Line |
        |:-----------|------------:|-------------------------------:|--------------:|
        | 2025-12-24 |     -0.0392 |                        -0.0687 |       -0.0295 |
        | 2025-12-26 |     -0.0393 |                        -0.0786 |       -0.0393 |
        | 2025-12-29 |     -0.0451 |                        -0.0957 |       -0.0506 |
        | 2025-12-30 |     -0.0559 |                        -0.1205 |       -0.0646 |
        | 2025-12-31 |     -0.0509 |                        -0.1282 |       -0.0773 |
        """
        self._check_arguments(
            period,
            short_window=short_window,
            long_window=long_window,
            signal_window=signal_window,
        )
        check_period(
            period, ["intraday", "daily", "weekly", "monthly", "quarterly", "yearly"]
        )
        if period == "intraday" and self._historical_data[period].empty:
            raise InvalidArgumentError(
                "Please define the 'intraday_period' parameter when initializing the Toolkit."
            )

        historical_data = self._historical_data[period]

        percentage_volume_oscillator = calculate_per_ticker(
            historical_data,
            ["Volume"],
            momentum_model.get_percentage_volume_oscillator,
            short_window,
            long_window,
            signal_window,
            moving_average,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=percentage_volume_oscillator,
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
    def get_detrended_price_oscillator(
        self,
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
        Calculate the Detrended Price Oscillator (DPO): the price minus a moving average shifted back in time, which
        removes the trend to show the cycles.

        The Detrended Price Oscillator (DPO) is an indicator that helps identify short-term cycles
        by removing longer-term trends from prices. It compares a past close with a moving average centred on it, so
        the trend drops out and the swings around it remain.

        The formula for the Detrended Price Oscillator is as follows:

        - Displacement = floor(n / 2) + 1
        - DPO = Close(t-Displacement) - SMA(Close, n)

        Where Close(t-Displacement) is the close $$floor(n / 2) + 1$$ periods back, with n the window (14 by default), and
        SMA(Close, n) the simple moving average of the last n closes up to the current period. The moving average itself
        is not shifted: only the close used for the comparison is looked up further back in time, so the close sits near
        the middle of the window that the average covers and the average is centred on it. Here $$n$$ is the `window`.

        A trend lifts the close and its centred average alike, so their difference holds what is left: the swings around
        the trend. A positive DPO means the close of half a window ago stood above the average of the periods around it, a
        cycle high in the making, and a negative DPO a close below it. Peaks and troughs of the DPO mark the cycle's highs
        and lows, and the distance between successive peaks or troughs its length, which is what the indicator is for; it
        is a tool to measure cycles rather than a timing signal. The window acts as a filter: cycles much longer than the
        window pass into the moving average and drop out, while cycles shorter than it remain, so a window near the cycle
        length sought shows that cycle most clearly.

        The value at each date describes the close of $$floor(n / 2) + 1$$ periods earlier, so the DPO always lags the
        price by that displacement; a peak in the DPO today is a cycle top that happened days ago, and reading it as a
        signal of the current price is the most common mistake. The DPO is in price units, so it does not compare across
        tickers or across a long history of a ticker whose price level changed a lot. It uses the close of the chosen
        column only. The Ehlers cycle indicators, such as the Cyber Cycle and the Hilbert transform measures of the
        dominant cycle period, estimate cycles without the lag of a centred average.

        For more information, see the following sources:

        - Murphy, J.J. (1999). "Technical Analysis of the Financial Markets." New York Institute of Finance.

        Referenced against:
        - TA-Lib, DPO: https://ta-lib.org/functions/dpo.html

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column in the historical data that represents
                the closing prices. Defaults to "Adj Close".
            window (int, optional): The number of periods to consider for the DPO calculation.
                Defaults to 14.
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
            pd.Series or pd.DataFrame: Detrended Price Oscillator (DPO) values.

        Notes:
        - The DPO agrees with TA-Lib's DPO.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["NGUSD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_detrended_price_oscillator().tail(5)
        ```

        Which returns:

        | Date       |   NGUSD |   Benchmark |
        |:-----------|--------:|------------:|
        | 2025-12-26 | -0.0656 |     -3.2958 |
        | 2025-12-28 | -0.1575 |             |
        | 2025-12-29 | -0.0724 |     -5.5778 |
        | 2025-12-30 | -0.001  |    -13.3921 |
        | 2025-12-31 | -0.0537 |     -8.1194 |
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

        detrended_price_oscillator = calculate_per_ticker(
            historical_data,
            [close_column],
            momentum_model.get_detrended_price_oscillator,
            window,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=detrended_price_oscillator,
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
    def get_average_directional_index(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        window: int = 14,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        method: Literal["standard", "rating"] = "standard",
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the Average Directional Index (ADX) or its rating (ADXR): how strong a trend is, whatever its
        direction, from the smoothed difference between upward and downward movement.

        The Average Directional Index (ADX) measures how strong a trend is, whether prices rise or fall. J. Welles
        Wilder introduced it in 1978 as part of his Directional Movement System, to tell trending markets, where his
        trend-following systems work, apart from ranging ones, where they lose. It builds on the directional movement:
        the part of each period's range that lies beyond the range of the period before, upwards or downwards. When
        one direction dominates the recent ranges, the market trends; when both are about equal, it moves sideways.

        The formula for the Average Directional Index starts from the upward and downward move of each period, the rise of the high and the
        fall of the low against the period before:

        - Up Move = High - High(t-1)
        - Down Move = Low(t-1) - Low

        Only the larger of the two counts as directional movement, and only when it is positive; the other is zero:

        - Plus DM = Up Move if Up Move > max(Down Move, 0)
        - Plus DM = 0 if Up Move <= max(Down Move, 0)
        - Minus DM = Down Move if Down Move > max(Up Move, 0)
        - Minus DM = 0 if Down Move <= max(Up Move, 0)

        The directional indicators divide Wilder's moving averages of the directional movement over the last n periods
        by that of the True Range, the largest of the period's range and its distances from the previous close, so
        they give the share of the recent range that moved up and down. Wilder's moving average is an exponential
        moving average with a smoothing factor of $$1 / n$$:

        - True Range = max(High - Low, abs(High - Close(t-1)), abs(Low - Close(t-1)))
        - Plus DI = 100 * Wilder MA(Plus DM, n) / Wilder MA(True Range, n)
        - Minus DI = 100 * Wilder MA(Minus DM, n) / Wilder MA(True Range, n)

        The directional movement index DX is the difference between the two indicators as a share of their sum, high
        when one direction dominates and low when both are alike, and the ADX is its Wilder's moving average over the
        same n periods:

        - DX = 100 * abs(Plus DI - Minus DI) / (Plus DI + Minus DI)
        - ADX = Wilder MA(DX, n)

        Wilder used $$n = 14$$. The ADX measures trend strength, not direction: a high reading marks a trending market and
        a low one a range, whether prices are rising or falling. A rising ADX means the trend gains strength, a falling
        one that it weakens, even while prices still move in its direction. The +DI and -DI lines, or the price itself,
        give the direction. With Wilder's smoothing it reacts slowly and needs a few times the window of history before
        its values settle.

        The Average Directional Movement Index Rating (ADXR) is Wilder's smoothed ADX: the average of the current ADX
        and the ADX a window earlier. Wilder used it to rate markets on how strongly they trend, to choose the ones to
        trade with his trend-following systems. It moves more slowly than the ADX and lags it.

        The formula for the Average Directional Movement Index Rating starts from the Average Directional Index (ADX)
        of the last n periods: Wilder's moving average of the directional movement index DX, which compares the
        smoothed upward and downward movement of the high and the low with the smoothed True Range:

        - ADX = Wilder MA(DX, n)

        The ADXR averages that ADX with the ADX of $$n - 1$$ periods earlier:

        - ADXR = (ADX + ADX(t-n+1)) / 2

        The ADXR is read like the ADX, high for a trending market and low for a range, but since it averages
        two ADX values it changes direction later and filters out short bursts of trend strength.

        For more information, see the following sources:

        - Average Directional Index, Average Directional Movement Index Rating: Wilder, J.W. Jr. (1978). "New Concepts in Technical Trading Systems." Trend Research.

        Referenced against:
        - TA-Lib, ADX (ADX): https://ta-lib.org/functions/adx.html
        - TA-Lib, ADXR (ADXR): https://ta-lib.org/functions/adxr.html

        Also known as:
        - Average Directional Index: ADX, Average Directional Movement Index
        - Average Directional Movement Index Rating: Average Directional Movement Rating, ADXR

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column in the historical data that represents
                Defaults to "Adj Close", in which case the open, high and low prices are adjusted
                for dividends in the same way.
            window (int, optional): The number of periods to consider for the ADX calculation.
                Defaults to 14. With method="rating" also the lag of the rating.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the indicator values.
                Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation.
                Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            method (str, optional): Options are: "standard" (Average Directional Index), "rating" (Average
                Directional Movement Index Rating). Defaults to
                "standard".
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
            pd.DataFrame or pd.Series: Average Directional Index (ADX) or Average Directional
            Movement Index Rating (ADXR) values, between 0 and 100.

        Notes:
        - The +DI, -DI and DX the ADX is built from are returned by the directional movement index.
          `window` is n of every Wilder's moving average and of the ADXR's lag.
        - Wilder's smoothing is seeded with the average of the first `window` values, while TA-Lib's
          ADX seeds its running sums with `window` - 1 values, so the first values differ from
          TA-Lib's until the two converge (within 0.01% after about 120 periods with the default
          window).
        - Average Directional Movement Index Rating: the ADXR starts 3 * `window` — 2 periods after the first price, as in TA-Lib,
          and its first values differ from TA-Lib's ADXR in the same way until the two converge
          (within 0.01% after about 100 to 125 periods with the default window).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["USDJPY"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_average_directional_index().tail(5)
        ```

        Which returns:

        | Date       |   USDJPY |   Benchmark |
        |:-----------|---------:|------------:|
        | 2025-12-26 |  12.9436 |     14.8316 |
        | 2025-12-28 |  12.0867 |             |
        | 2025-12-29 |  11.4583 |     14.7623 |
        | 2025-12-30 |  11.0975 |     14.698  |
        | 2025-12-31 |  10.4608 |     13.7116 |
        """
        self._check_arguments(period, close_column, window=window)
        methods = ("standard", "rating")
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

        average_directional_index = calculate_per_ticker(
            historical_data,
            ["High", "Low", close_column],
            (
                momentum_model.get_average_directional_index_rating
                if method == "rating"
                else momentum_model.get_average_directional_index
            ),
            window,
        ).loc[self._start_date : self._end_date]
        return finalize_dataset(
            dataset=average_directional_index,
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
    def get_directional_movement_index(
        self,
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
        Calculate Wilder's Directional Movement System: the smoothed Plus and Minus Directional Movement (+DM, -DM),
        the Directional Indicators (+DI, -DI) and the Directional Movement Index (DX).

        The Directional Movement is the part of a period's range outside the previous period's range:
        upward when the high rises above the previous high by more than the low falls below the previous
        low, downward the other way around. Wilder sums each over the window with his smoothing and
        divides it by the smoothed True Range, which gives the Directional Indicators: the share of the
        recent range that moved up (+DI) and down (-DI). The DX is their difference as a share of their
        sum, high in a trend in either direction and low in a range; its Wilder average is the ADX.

        The formula for the Directional Movement System is as follows:

        - Plus DM_1 = Up Move if Up Move > max(Down Move, 0)
        - Minus DM_1 = Down Move if Down Move > max(Up Move, 0)
        - Plus DI = 100 * Plus DM / True Range Sum
        - Minus DI = 100 * Minus DM / True Range Sum
        - DX = 100 * abs(Plus DI - Minus DI) / (Plus DI + Minus DI)

        Where the Up Move is the High less the High of the period before and the Down Move the Low of the period before
        less the Low, and each one-period movement is 0 when its condition does not hold. Plus DM and Minus DM are
        Wilder's running sums of the one-period movements over the window of n periods,
        Sum(t) = Sum(t-1) - Sum(t-1) / n + Value, and the True Range Sum is the same running sum of the True Range.

        +DI crossing above -DI is Wilder's buy signal and crossing below it his sell signal, which he only
        took when the ADX showed a trend. The DX itself is jumpy; the ADX and the ADXR smooth it.

        For more information, see the following sources:

        - Wilder, J.W. Jr. (1978). "New Concepts in Technical Trading Systems." Trend Research.

        Referenced against:
        - TA-Lib, PLUS_DM: https://ta-lib.org/functions/plus_dm.html
        - TA-Lib, MINUS_DM: https://ta-lib.org/functions/minus_dm.html
        - TA-Lib, PLUS_DI: https://ta-lib.org/functions/plus_di.html
        - TA-Lib, MINUS_DI: https://ta-lib.org/functions/minus_di.html
        - TA-Lib, DX: https://ta-lib.org/functions/dx.html

        Also known as: DMI, Directional Movement System, +DM, -DM, +DI, -DI, DX, directional indicators.

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close", in which case the open, high and low prices are adjusted
                for dividends in the same way.
            window (int, optional): The number of periods of Wilder's smoothing. Defaults to 14.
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
            pd.Series or pd.DataFrame: +DM and -DM (Wilder's smoothed sums, in price units), +DI and -DI and the DX
            (between 0 and 100).

        Notes:
        - Related measures: the average directional index for the ADX and the ADXR.
        - The columns are the inputs of the average directional index, whose ADX is Wilder's
          average of this DX, so the two are consistent. Wilder's smoothing is seeded with the sum of
          the first `window` values (from the second period, the first with a previous one), so every
          column starts `window` periods after the first price and the ADX 2 * `window` — 1 periods
          after it.
        - TA-Lib seeds its running sums with `window` - 1 values and starts `PLUS_DM` and `MINUS_DM` one
          period earlier, so the first values differ from TA-Lib's `PLUS_DM`, `MINUS_DM`, `PLUS_DI`, `MINUS_DI`
          and DX and converge as the seed decays by a factor 1 — 1 / `window` per period: with the default
          window within 0.01% after about 100 periods for the +DM, -DM, +DI and -DI and 150 for the DX,
          and to 1e-8 after about 260.
        - A window without any directional movement (+DI and -DI both 0) has no DX.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_directional_movement_index().xs("AAPL", level=1, axis="columns").tail(5)
        ```

        Which returns:

        | Date       |     +DI |     +DM |     -DI |     -DM |      DX |
        |:-----------|--------:|--------:|--------:|--------:|--------:|
        | 2025-12-24 | 18.7359 | 12.1058 | 21.4378 | 13.8516 |  6.7255 |
        | 2025-12-26 | 17.9861 | 11.2411 | 20.5798 | 12.8622 |  6.7255 |
        | 2025-12-29 | 17.386  | 10.4382 | 20.7397 | 12.4517 |  8.7965 |
        | 2025-12-30 | 16.844  |  9.6926 | 20.2144 | 11.6321 |  9.0948 |
        | 2025-12-31 | 16.2588 |  9.0003 | 20.4662 | 11.3294 | 11.4565 |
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

        directional_movement_index = calculate_per_ticker(
            historical_data,
            ["High", "Low", close_column],
            momentum_model.get_directional_movement_index,
            window,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=directional_movement_index,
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
    def get_chande_momentum_oscillator(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        window: int = 14,
        smoothed: bool = False,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the Chande Momentum Oscillator (CMO): the gains minus the losses over a window as a share of their
        sum, from -100 to 100, to show momentum and overbought and oversold levels.

        The Chande Momentum Oscillator of Tushar Chande and Stanley Kroll (1994) is an indicator that measures the
        momentum of a price series and identifies overbought and oversold conditions. It sets the gains of the close
        against its losses over a window, bounded between -100 and 100.

        The formula for the Chande Momentum Oscillator is as follows:

        - CMO = 100 * (Sum(Upward Change, n) - Sum(Downward Change, n)) / (Sum(Upward Change, n) +
          Sum(Downward Change, n))
        - Smoothed CMO = 100 * (Wilder MA(Upward Change, n) - Wilder MA(Downward Change, n)) / (Wilder
          MA(Upward Change, n) + Wilder MA(Downward Change, n))

        Where the Upward Change and Downward Change are the gains and losses of the close from period to period. Chande
        sums the changes over the window, so every change in the window counts equally and the CMO jumps when a large
        change leaves the window. The Smoothed CMO averages the changes with Wilder's moving average (Wilder MA), as in
        the RSI, which gives a smoother line that equals $$2 * RSI - 100$$. Chande reads readings above 50 as overbought
        and below -50 as oversold. Here $$n$$ is the `window`.

        For more information, see the following sources:

        - Chande, T.S. & Kroll, S. (1994). "The New Technical Trader." Wiley.

        Referenced against:
        - TA-Lib, CMOU: https://ta-lib.org/functions/cmou.html
        - TA-Lib, CMO: https://ta-lib.org/functions/cmo.html

        Also known as: CMO, CMOU, Chande momentum.

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column in the historical data that represents
                the closing prices. Defaults to "Adj Close".
            window (int, optional): The number of periods to consider for the CMO calculation.
                Defaults to 14.
            smoothed (bool, optional): Whether to smooth the gains and losses with Wilder's method
                (TA-Lib's CMO) instead of summing them (Chande's CMO, TA-Lib's CMOU). Defaults to False.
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
            pd.Series or pd.DataFrame: Chande Momentum Oscillator values.

        Notes:
        - By default the gains and losses are summed over the window, as Chande defines the CMO and as
          on StockCharts, which agrees with TA-Lib's CMOU. TA-Lib's CMO smooths them with Wilder's method
          instead, as in its RSI, so the two differ throughout (by up to about 55 points on daily data);
          the smoothed CMO gives TA-Lib's CMO, from the same period on.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["SIUSD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_chande_momentum_oscillator().tail(5)
        ```

        Which returns:

        | Date       |   SIUSD |   Benchmark |
        |:-----------|--------:|------------:|
        | 2025-12-26 | 59.7384 |     13.98   |
        | 2025-12-28 | 57.585  |             |
        | 2025-12-29 | 26.3917 |     13.0139 |
        | 2025-12-30 | 38.9776 |     12.4231 |
        | 2025-12-31 | 15.5101 |     -7.4365 |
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

        chande_momentum_oscillator = calculate_per_ticker(
            historical_data,
            [close_column],
            momentum_model.get_chande_momentum_oscillator,
            window,
            smoothed,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=chande_momentum_oscillator,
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
    def get_ichimoku_cloud(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        conversion_window: int = 9,
        base_window: int = 26,
        lead_span_b_window: int = 52,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the Ichimoku Cloud: the midpoints of the highs and lows over three windows, which show the trend,
        the momentum and the support and resistance of the prices at a glance.

        The Ichimoku Cloud, also known as the Ichimoku Kinko Hyo, of Goichi Hosoda (1969) draws the balance points of
        the price over a short, a medium and a long window, from which a chart reads the trend, its momentum and the
        levels of support and resistance.

        The formula for the Ichimoku Cloud is as follows:

        - Conversion Line = (Max(High, n_conversion) + Min(Low, n_conversion)) / 2
        - Base Line = (Max(High, n_base) + Min(Low, n_base)) / 2
        - Leading Span A = (Conversion Line + Base Line) / 2
        - Leading Span B = (Max(High, n_{Span B}) + Min(Low, n_{Span B})) / 2

        Where Max and Min are the highest high and lowest low over each window, by default Hosoda's original 9, 26 and 52
        periods. Both Leading Spans are shifted forward by the base (Kijun-sen) window, so the cloud value shown on a date
        was calculated that many periods (26 by default) earlier from the data then available. Here $$n_conversion$$ is
        the `conversion_window`, $$n_base$$ the `base_window` and $$n_{Span B}$$ the `lead_span_b_window`.

        Price above the cloud is read as an uptrend and below it as a downtrend, with the cloud itself
        as support or resistance; a thick cloud is stronger support than a thin one.

        The Conversion Line (Tenkan-sen) is the short-term balance point and the Base Line (Kijun-sen) the
        medium-term one: the Conversion Line crossing above the Base Line is read as a buy signal and crossing below
        it as a sell signal, strongest when it happens on the side of the cloud that agrees with it. The two Leading
        Spans (Senkou Span A and B) are the edges of the cloud (Kumo); Span A above Span B makes a rising cloud and
        the reverse a falling one, and a crossing of the two spans is an early sign that the trend turns. The fifth
        line of an Ichimoku chart, the Lagging Span (Chikou Span), is the close plotted 26 periods back; it adds no
        new value, so it is not part of the result.

        For more information, see the following sources:

        - Hosoda, G. (1969). "Ichimoku Kinko Hyo." Published under the pen name Ichimoku Sanjin.
        - Elliott, N. (2007). "Ichimoku Charts." Harriman House.

        Referenced against:
        - TA-Lib, ICHIMOKU: https://ta-lib.org/functions/ichimoku.html

        Also known as: Ichimoku Kinko Hyo, cloud indicator.

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close".
            conversion_window (int, optional): The number of periods to consider for the
                Conversion Line (Tenkan-sen) calculation. Defaults to 9.
            base_window (int, optional): The number of periods to consider for the Base Line
                (Kijun-sen) calculation, also used as the forward displacement for both
                Leading Spans. Defaults to 26.
            lead_span_b_window (int, optional): The number of periods to consider for the
                Lead Span B (Senkou Span B) calculation. Defaults to 52.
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
            pd.Series or pd.DataFrame:
            Conversion Line, Base Line, Lead Span A, and Lead Span B values.

        Notes:
        - The Conversion and Base Lines and the two Leading Spans are returned, but not the Lagging Span (the
          close shifted back), which would report a future close on each date.
        - The Conversion Line and Base Line agree with TA-Lib's ICHIMOKU, and so do the leading spans
          `base_window` periods earlier: TA-Lib places them on the period they are calculated on
          instead of displacing them forward, and starts every line on the `lead_span_b_window`-th
          period.
        - The leading spans are shifted forward by exactly `base_window` periods, as StockCharts
          defines the cloud. Platforms that count the current period as the first of the 26
          shift by `base_window` - 1 and show the same values one period earlier.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["^N225"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_ichimoku_cloud().xs("^N225", level=1, axis="columns").tail(5)
        ```

        Which returns:

        | Date       |   Base Line |   Conversion Line |   Leading Span A |   Leading Span B |
        |:-----------|------------:|------------------:|-----------------:|-----------------:|
        | 2025-12-25 |     49681.5 |           49640.4 |          49838.9 |          47250   |
        | 2025-12-26 |     49808.9 |           49792.8 |          49732.3 |          47250   |
        | 2025-12-29 |     49808.9 |           49792.8 |          49824   |          47351.7 |
        | 2025-12-30 |     49819.8 |           49792.8 |          49969.9 |          47710.2 |
        | 2025-12-31 |             |                   |          49926.3 |          47990.2 |
        """
        self._check_arguments(
            period,
            close_column,
            conversion_window=conversion_window,
            base_window=base_window,
            lead_span_b_window=lead_span_b_window,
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

        ichimoku_cloud = calculate_per_ticker(
            historical_data,
            ["High", "Low"],
            momentum_model.get_ichimoku_cloud,
            conversion_window,
            base_window,
            lead_span_b_window,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=ichimoku_cloud,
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
    def get_stochastic_oscillator(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        window: int = 14,
        smooth_window: int = 3,
        slow: bool = False,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        method: Literal["standard", "rsi"] = "standard",
        stochastic_window: int = 14,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the Stochastic Oscillator or the Stochastic RSI, from 0 to 100, which show momentum and overbought
        and oversold levels.

        The Stochastic Oscillator is a momentum indicator that shows where the close lies within the range between the
        highest high and the lowest low of the last periods. George Lane developed it in the late 1950s on the
        observation that in an uptrend prices tend to close near the top of their recent range and in a downtrend near
        the bottom, so a close that drifts away from that end of the range is an early sign that momentum fades. It
        consists of two lines: the %K line, the position of the close in the range, and the %D line, its moving
        average.

        The formula for the Stochastic Oscillator starts from the %K line, written K: the distance of the close above
        the lowest low of the last n periods as a percentage of the range between that lowest low and the highest high
        of the same periods:

        - K = 100 * (Close - Lowest Low) / (Highest High - Lowest Low)

        The %D line, written D, is the simple moving average of K over the last d periods:

        - D = SMA(K, d)

        That is the fast stochastic, which reacts to every close and crosses often. The slow stochastic, the one Lane
        charted, smooths K once more with the same d-period simple moving average, so its %K line is the fast %D line
        and its %D line averages that again:

        - Slow K = SMA(K, d)
        - Slow D = SMA(Slow K, d)

        The Stochastic Oscillator ranges from 0, a close at the lowest low, to 100, a close at the highest high.
        Readings above 80 are read as overbought and below 20 as oversold, and a cross of %K above or below %D as a
        signal in that direction. Lane gave most weight to divergences, a new price high that the oscillator does not
        confirm. In a strong trend the stochastic can stay overbought or oversold for long stretches, so its extremes
        are read together with the trend. The defaults are $$n = 14$$ and $$d = 3$$.

        The Stochastic RSI applies the Stochastic Oscillator to the Relative Strength Index instead of to the price:
        it shows where the current RSI lies within its own range over the last periods. Tushar Chande and Stanley
        Kroll designed it because the RSI can spend long stretches between 30 and 70 without reaching either extreme;
        the Stochastic RSI reaches 0 and 100 far more often, so it gives more readings at the extremes.

        The formula for the Stochastic RSI starts from Wilder's Relative Strength Index of the close over the last n
        periods:

        - RSI = Relative Strength Index(Close, n)

        The %K line of the Stochastic RSI, written RSI K, is the position of that RSI between its lowest and highest
        value over the last s RSI values, as a percentage of their range:

        - RSI K = 100 * (RSI - Lowest RSI) / (Highest RSI - Lowest RSI)

        The %D line, written RSI D, is the simple moving average of RSI K over the last d periods:

        - RSI D = SMA(RSI K, d)

        Chande and Kroll define it as a 14-period stochastic of a 14-period RSI. A %K of 100 means the RSI is at its
        highest of the window, not that the price is overbought, so readings above 80 and below 20 come and go quickly
        and are mostly read together with the trend.

        For more information, see the following sources:

        - Stochastic Oscillator: Lane, G.C. (1984). "Lane's Stochastics." Technical Analysis of Stocks & Commodities,
          2(3).
        - Stochastic RSI: Chande, T.S. & Kroll, S. (1994). "The New Technical Trader." Wiley.

        Referenced against:
        - TA-Lib, STOCHF (Stochastic Oscillator): https://ta-lib.org/functions/stochf.html
        - TA-Lib, STOCH (Stochastic Oscillator): https://ta-lib.org/functions/stoch.html
        - TA-Lib, STOCHRSI (Stochastic RSI): https://ta-lib.org/functions/stochrsi.html

        Also known as:
        - Stochastic Oscillator: stochastics, percent K, percent D, %K and %D, fast stochastic, slow stochastic,
          STOCH, STOCHF
        - Stochastic RSI: StochRSI, Stoch RSI, STOCHRSI

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close", in which case the open, high and low prices are adjusted
                for dividends in the same way.
            window (int, optional): The number of periods to consider for the %K line calculation,
                and with method="rsi" the number of periods of the RSI. Defaults to 14.
            smooth_window (int, optional): The number of periods used to smooth the %K line
                into the %D signal line, and with `slow` the raw %K into the slow %K. Defaults to 3.
            slow (bool, optional): Whether to return the slow stochastic instead of the fast one.
                Only used when method="standard". Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the %K and %D values.
                Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation.
                Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            method (str, optional): The stochastic. Options are: "standard" (Stochastic Oscillator, of the price),
                "rsi" (Stochastic RSI). Defaults to "standard".
            stochastic_window (int, optional): The number of periods of RSI values whose high-low
                range gives %K. Only used when method="rsi". Defaults to 14.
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
            pd.Series or pd.DataFrame: Stochastic Oscillator (%K and %D) values, between 0 and
            100, as "Stochastic %K" and "Stochastic %D", or "Stochastic RSI %K" and
            "Stochastic RSI %D" for the Stochastic RSI.

        Raises:
            ValueError: If the specified `period` or `method` is not one of the valid options.

        Notes:
        - %K and %D agree with TA-Lib's STOCHF (the fast stochastic) with `fastd_period` set to
          `smooth_window` and a simple moving average, which TA-Lib's STOCH gives
          with a `slowk_period` of 1. TA-Lib starts %K on the first %D.
        - The slow stochastic's %K and %D agree with TA-Lib's STOCH with `slowk_period` and `slowd_period` set to
          `smooth_window` and simple moving averages, and
          pandas-ta-classic's stoch. TA-Lib starts %K on the first %D.
        - Stochastic Oscillator: `slow` gives the slow stochastic; `window` is n and `smooth_window` d.
        - Stochastic RSI: the defaults follow Chande and Kroll's definition, which StockCharts and
          TradingView use as well. StockCharts shows %K on a scale of 0 to 1; TradingView smooths it
          over 3 periods, so its %K is the %D here. TA-Lib's STOCHRSI defaults to a 5-period stochastic
          instead (timeperiod 14, `fastk_period` 5 and `fastd_period` 3 with a simple average): a
          `stochastic_window` of 5 gives its %K and %D.
        - Stochastic RSI: the RSI is seeded with a simple average of its first `window` changes, as Wilder
          and TA-Lib do, so %K starts `window` + `stochastic_window` - 1 periods after the first
          price and %D `smooth_window` - 1 periods later. TA-Lib starts both on the first %D,
          with the same values from there. An RSI that did not move over the stochastic window
          has no range, which leaves %K missing (TA-Lib sets it to 0). With `fastk_period` set to
          `stochastic_window`, `fastd_period` to `smooth_window` and a simple moving average,
          %K and %D agree with TA-Lib's STOCHRSI.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["GBPUSD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_stochastic_oscillator().xs("GBPUSD", level=1, axis="columns").tail(5)
        ```

        Which returns:

        | Date       |   Stochastic %D |   Stochastic %K |
        |:-----------|----------------:|----------------:|
        | 2025-12-26 |         86.4285 |         82.9586 |
        | 2025-12-28 |         85.136  |         82.9137 |
        | 2025-12-29 |         84.997  |         89.1187 |
        | 2025-12-30 |         80.5606 |         69.6493 |
        | 2025-12-31 |         74.4904 |         64.7032 |
        """
        self._check_arguments(
            period,
            close_column,
            window=window,
            smooth_window=smooth_window,
            stochastic_window=stochastic_window,
        )
        methods = ("standard", "rsi")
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

        if method == "rsi":
            stochastic_oscillator = calculate_per_ticker(
                self._historical_data[period],
                [close_column],
                momentum_model.get_stochastic_relative_strength_index,
                window,
                stochastic_window,
                smooth_window,
            )
        else:
            stochastic_oscillator = calculate_per_ticker(
                self._get_historical_data(period, close_column),
                ["High", "Low", close_column],
                momentum_model.get_stochastic_oscillator,
                window,
                smooth_window,
                slow,
            )
        stochastic_oscillator = stochastic_oscillator.loc[
            self._start_date : self._end_date
        ]

        return finalize_dataset(
            dataset=stochastic_oscillator,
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
    def get_moving_average_convergence_divergence(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        short_window: int = 12,
        long_window: int = 26,
        signal_window: int = 9,
        moving_average: str = "exponential",
        signal_moving_average: str = "exponential",
        fixed: bool = False,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        method: Literal["absolute", "percentage"] = "absolute",
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the Moving Average Convergence Divergence (MACD) or the Percentage Price Oscillator, which show
        the direction and momentum of a trend.

        The Moving Average Convergence Divergence (MACD) is a trend-following momentum indicator that tracks the gap
        between a fast and a slow moving average of the price. Gerald Appel developed it in the late 1970s to turn the
        crossing of two moving averages, a classic but late trend signal, into a line of its own: the gap widens while
        a trend gains speed and narrows as it loses speed, so the MACD shows the momentum of the trend before the
        averages cross. Thomas Aspray added the histogram to show that narrowing sooner.

        The formula for the Moving Average Convergence Divergence starts from the MACD line, the difference between a moving average of the closing
        price over the last m periods and one over the last n periods, with m shorter than n:

        - MACD Line = EMA(Close, m) - EMA(Close, n)

        The signal line is the exponential moving average of the MACD line over the last s periods, and the histogram
        is the gap between the two lines:

        - Signal Line = EMA(MACD Line, s)
        - Histogram = MACD Line - Signal Line

        Appel's setting is $$m = 12$$, $$n = 26$$ and $$s = 9$$ with exponential moving averages. Other moving averages
        give variants: simple moving averages give a slower oscillator, and with fixed smoothing constants of 0.15 and
        0.075 instead of $$2 / (m + 1)$$ and $$2 / (n + 1)$$ the 12- and 26-period averages become the fixed MACD. Buff
        Dormeier's Volume Weighted MACD uses volume weighted moving averages, the sum of the close times the volume
        divided by the sum of the volume, so a move on heavy volume moves the MACD more than one on light volume; the
        Elastic Volume Weighted MACD uses Christian Fries' Elastic Volume Weighted Moving Average, which moves towards the
        price by the share of the window's volume traded in a period.

        The MACD line crossing its signal line serves as the trigger, and the MACD crossing zero means the fast average
        has crossed the slow one. The histogram crosses zero with every crossover and shrinks before one, which is why
        it is read as an early warning, and divergences between the MACD and the price warn that a trend weakens.
        Because the MACD is a price difference, its level scales with the price and cannot be compared across assets
        or over long periods. Both lines lag the price, so crossovers come late in fast reversals.

        The Percentage Price Oscillator (PPO) is the MACD expressed as a percentage of the slow moving average.
        Dividing by the slow average removes the price level from the gap, so the PPO of a high-priced stock can be
        compared with that of a low-priced one, and the PPO of a stock today with its own PPO when its price was a
        fraction of it.

        The formula for the Percentage Price Oscillator divides the difference between the moving average of the
        closing price over the last m periods and that over the last n periods, with m shorter than n, by the slow
        moving average:

        - PPO = (EMA(Close, m) - EMA(Close, n)) / EMA(Close, n)

        The signal line is the exponential moving average of the PPO over the last s periods, and the histogram the
        gap between the two:

        - PPO Signal Line = EMA(PPO, s)
        - PPO Histogram = PPO - PPO Signal Line

        The Percentage Price Oscillator is read like the MACD: crossings of the signal line and of zero, and
        divergences with the price. A PPO of 0.02 means the fast average lies 2% above the slow one. Since its level
        does not depend on the price, it can also rank assets on the strength of their trends.

        For more information, see the following sources:

        - Moving Average Convergence Divergence: Appel, G. (1979). "The Moving Average Convergence-Divergence Trading Method." Signalert Corp.
        - Moving Average Convergence Divergence: Aspray, T. (1988). "MACD Momentum." Technical Analysis of Stocks & Commodities, 6(8), 294-297, for the
          MACD histogram.
        - Moving Average Convergence Divergence, Percentage Price Oscillator: Achelis, S.B. (2000). "Technical Analysis from A to Z." 2nd ed.
          McGraw-Hill.
        - Moving Average Convergence Divergence: Appel, G. (2005). "Technical Analysis: Power Tools for Active Investors." FT Press.
        - Moving Average Convergence Divergence: Dormeier, B.P. (2011). "Investing with Volume Analysis." FT Press.
        - Moving Average Convergence Divergence: Fries, C.P. (2001). "Elastic Moving Averages." Technical Analysis of Stocks & Commodities, 19(6),
          52-56 (https://www.christian-fries.de/evwma/).

        Referenced against:
        - TA-Lib, MACD (MACD): https://ta-lib.org/functions/macd.html
        - TA-Lib, MACDEXT (MACD): https://ta-lib.org/functions/macdext.html
        - TA-Lib, MACDFIX (MACD): https://ta-lib.org/functions/macdfix.html
        - pandas-ta-classic, vwmacd (MACD): https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/momentum/vwmacd.py#L12
        - TA-Lib, APO (MACD): https://ta-lib.org/functions/apo.html
        - TA-Lib, PPO (Percentage Price Oscillator): https://ta-lib.org/functions/ppo.html

        Shares similar logic:
        - finta, VW_MACD (MACD): https://github.com/peerchemist/finta/blob/1.3/finta/finta.py#L575
        - finta, EV_MACD (MACD): https://github.com/peerchemist/finta/blob/1.3/finta/finta.py#L617
        - pandas-ta-classic, ppo (Percentage Price Oscillator): https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/momentum/ppo.py#L48
        - ta, PercentagePriceOscillator (Percentage Price Oscillator): https://github.com/bukosabino/ta/blob/0.11.0/ta/momentum.py#L622
        - finta, PPO (Percentage Price Oscillator): https://github.com/peerchemist/finta/blob/1.3/finta/finta.py#L541

        Also known as:
        - Moving Average Convergence Divergence: MACD, MACD histogram, MACDEXT, MACDFIX, VWMACD, volume weighted MACD,
          EVMACD, elastic volume weighted MACD, APO, absolute price oscillator, price oscillator
        - Percentage Price Oscillator: PPO, PPO signal line, PPO histogram

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close".
            short_window (int, optional): The number of periods for the shorter moving average.
                Defaults to 12.
            long_window (int, optional): The number of periods for the longer moving average.
                Defaults to 26.
            signal_window (int, optional): The number of periods for the signal line.
                Defaults to 9.
            moving_average (str, optional): The moving average of the short and long term. Options are:
                "simple" (Simple Moving Average), "exponential" (Exponential Moving Average),
                "double_exponential" (Double Exponential Moving Average), "triangular" (Triangular Moving
                Average), "weighted" (Weighted Moving Average), "hull" (Hull Moving Average),
                "kaufman_adaptive" (Kaufman Adaptive Moving Average), "volume_weighted" (Volume Weighted Moving
                Average, the Volume Weighted MACD), "elastic_volume_weighted" (Elastic Volume Weighted Moving
                Average, the Elastic Volume Weighted MACD). Defaults to "exponential".
            signal_moving_average (str, optional): The moving average of the signal line. Options are:
                "simple" (Simple Moving Average), "exponential" (Exponential Moving Average),
                "double_exponential" (Double Exponential Moving Average), "triangular" (Triangular Moving
                Average), "weighted" (Weighted Moving Average), "hull" (Hull Moving Average),
                "kaufman_adaptive" (Kaufman Adaptive Moving Average), "volume_weighted" (Volume Weighted Moving
                Average, the Volume Weighted MACD), "elastic_volume_weighted" (Elastic Volume Weighted Moving
                Average, the Elastic Volume Weighted MACD). Only used when method="absolute"; the signal line of
                the PPO is an EMA. Defaults to "exponential".
            fixed (bool, optional): Whether to smooth the 12- and 26-period EMAs with the fixed
                constants 0.15 and 0.075 (TA-Lib's MACDFIX). Needs the exponential moving average and
                the default windows. Only used when method="absolute". Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the MACD and signal values.
                Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation.
                Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            method (str, optional): Options are: "absolute" (Moving Average Convergence Divergence, in price
                units), "percentage" (Percentage Price Oscillator, a decimal of the long average). The volume weighted moving averages
                and `fixed` apply to the MACD only. Defaults to "absolute".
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
            MACD line, signal line and histogram values in price units ("MACD Line", "Signal Line"
            and "Histogram"), or for the Percentage Price Oscillator the "Percentage Price Oscillator",
            "Signal Line" and "Histogram" as decimals (0.02 is 2%).

        Notes:
        - The averages of the MACD line are exponential by default and can be another moving average
          (`moving_average`), those of the signal line with `signal_moving_average` (TA-Lib's MACDEXT);
          `fixed` gives the fixed MACD (TA-Lib's MACDFIX). The Volume Weighted Moving Average gives the
          Volume Weighted MACD and the Elastic Volume Weighted Moving Average the Elastic Volume Weighted
          MACD, with the 20 and 40 periods of finta. The Percentage Price Oscillator (method="percentage")
          takes `moving_average` for its two averages; its signal line is always an EMA.
        - TA-Lib's MACD starts the short EMA on the same period as the long EMA and shows the MACD
          line from the first signal value, so the first values differ from TA-Lib's until the two
          converge (within 0.01% after about 85 periods with the default windows). The histogram
          agrees with TA-Lib's `macdhist` and ta's `macd_diff` from then on.
        - TA-Lib's MACDEXT and MACDFIX start their averages in the same way. With simple, weighted or
          triangular moving averages, which have no recursion, the lines equal MACDEXT from the
          first value; with exponential ones (also MACDFIX) they converge within 0.01% after about 90
          periods, with double exponential ones after about 130 and with Kaufman adaptive ones, whose
          smoothing can be very slow, after about 210.
        - With the Volume Weighted Moving Average for both the MACD line and the signal line the
          lines agree with pandas-ta-classic's vwmacd. finta's `VW_MACD` divides exponential averages of
          Close × Volume and of the volume instead. finta's `EV_MACD` starts every eVWMA from 0 where the
          Toolkit seeds it with a simple average, so the two converge as the start decays (after
          several hundred periods for a 40-period eVWMA).
        - The MACD line agrees with TA-Lib's APO with the same moving average (its moving average type:
          SMA 0, EMA 1, WMA 2, DEMA 3, TRIMA 5, KAMA 6) from the first value.
        - Percentage Price Oscillator: the PPO is a decimal and agrees with TA-Lib's PPO with the same moving average
          divided by 100, since TA-Lib's PPO is in percent. TA-Lib has no signal line or
          histogram; with the default EMAs all three agree with pandas-ta-classic's ppo with
          its exponential moving average, divided by 100. ta and finta seed their EMAs with the first price instead of
          a simple average, so their first values differ until the two converge. Every EMA is seeded
          with the simple average of its first values, so the PPO starts on the `long_window`-th
          period and the signal line and histogram `signal_window` - 1 periods later.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2024-10-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_moving_average_convergence_divergence().xs("MSFT", level=1, axis="columns").tail(5)
        ```

        Which returns:

        | Date       |   Histogram |   MACD Line |   Signal Line |
        |:-----------|------------:|------------:|--------------:|
        | 2025-12-24 |      1.7933 |     -3.0142 |       -4.8074 |
        | 2025-12-26 |      1.8455 |     -2.5005 |       -4.3461 |
        | 2025-12-29 |      1.7825 |     -2.1179 |       -3.9004 |
        | 2025-12-30 |      1.7092 |     -1.7639 |       -3.4731 |
        | 2025-12-31 |      1.361  |     -1.7718 |       -3.1329 |
        """
        self._check_arguments(
            period,
            close_column,
            short_window=short_window,
            long_window=long_window,
            signal_window=signal_window,
        )
        methods = ("absolute", "percentage")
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

        historical_data = self._historical_data[period]

        if method == "percentage":
            macd = calculate_per_ticker(
                historical_data,
                [close_column],
                momentum_model.get_percentage_price_oscillator,
                short_window,
                long_window,
                signal_window,
                moving_average,
            )
        elif {moving_average, signal_moving_average} & set(
            momentum_model.VOLUME_MOVING_AVERAGES
        ):
            # The volume weighted averages take each ticker's volume next to its prices.
            macd = calculate_per_ticker(
                historical_data,
                [close_column, "Volume"],
                lambda prices, volumes: (
                    momentum_model.get_moving_average_convergence_divergence(
                        prices,
                        short_window,
                        long_window,
                        signal_window,
                        moving_average,
                        signal_moving_average,
                        fixed,
                        volumes=volumes,
                    )
                ),
            )
        else:
            macd = calculate_per_ticker(
                historical_data,
                [close_column],
                momentum_model.get_moving_average_convergence_divergence,
                short_window,
                long_window,
                signal_window,
                moving_average,
                signal_moving_average,
                fixed,
            )
        macd = macd.loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=macd,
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
    def get_relative_strength_index(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        window: int | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        method: Literal[
            "standard", "connors", "laguerre", "dynamic", "intraday", "momentum"
        ] = "standard",
        streak_window: int = 2,
        rank_window: int = 100,
        gamma: float = 0.5,
        volatility_window: int = 5,
        average_window: int = 10,
        minimum_window: int = 5,
        maximum_window: int = 30,
        momentum_window: int = 5,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the Relative Strength Index (RSI): the size of the gains against the losses over a window, from 0
        to 100, to show momentum and overbought and oversold levels.

        The Relative Strength Index (RSI) is a momentum oscillator that compares the size of the recent gains of a
        price with the size of its recent losses, on a scale of 0 to 100. J. Welles Wilder introduced it in 1978 to
        answer two problems of a plain momentum line, the price change over a number of periods: its level cannot be
        compared between assets or over time, and a single large change entering or leaving the window makes it jump.
        The RSI solves both by turning the ratio of the average gain to the average loss into a bounded index and by
        smoothing those averages, so it measures how one-sided the recent moves were rather than how large.

        The formula for the Relative Strength Index starts from the change of the closing price in each period, split into a gain and a
        loss, each zero when the price moved the other way:

        - Gain = max(Close - Close(t-1), 0)
        - Loss = max(Close(t-1) - Close, 0)

        The relative strength is the ratio of Wilder's moving average of the gains to that of the losses over the last
        n periods, where Wilder's moving average is an exponential moving average with a smoothing factor of $$1 / n$$:

        - RS = Wilder MA(Gain, n) / Wilder MA(Loss, n)

        The RSI turns that ratio into an index between 0, only losses, and 100, only gains:

        - RSI = 100 - (100 / (1 + RS))

        Wilder used $$n = 14$$ and read the RSI above 70 as overbought and below 30 as oversold. In a strong trend the RSI
        can stay above 70 or below 30 for weeks, so a crossing is not a signal on its own: Wilder also looked at
        divergences, a new price high with a lower RSI high. A shorter
        window swings more and reaches the extremes more often.

        The ConnorsRSI is a short-term version of the RSI by Larry Connors, Cesar Alvarez and Matt Radtke, built for
        mean reversion trading. It averages three measures of how stretched a price is, each on a scale of 0 to 100: a
        short RSI of the price, an RSI of the streak of rises or falls, and the rank of the latest return among the
        previous ones.

        The formula for the ConnorsRSI starts from the streak: the number of periods in a row the close rose, counted
        as positive, or fell, counted as negative, which starts again at 1 or -1 on a reversal and at 0 on an
        unchanged close:

        - Streak = max(Streak(t-1), 0) + 1 if Close > Close(t-1)
        - Streak = min(Streak(t-1), 0) - 1 if Close < Close(t-1)
        - Streak = 0 if Close = Close(t-1)

        Next to it comes the one-period return of the close:

        - Return = Close / Close(t-1) - 1

        The ConnorsRSI averages Wilder's RSI of the close over n periods, Wilder's RSI of the streak over s periods
        and the percent rank of the latest return, the share of the previous r returns below it, times 100:

        - ConnorsRSI = (RSI(Close, n) + RSI(Streak, s) + 100 * Percent Rank(Return, r)) / 3

        Connors, Alvarez and Radtke use $$n = 3$$, $$s = 2$$ and $$r = 100$$. They read a ConnorsRSI below 10, or below 5,
        as oversold, a pullback in an uptrend to buy, and above 90, or above 95, as overbought. With such short windows it
        swings from one extreme to the other within days, so it times entries within a trend rather than identifying the
        trend.

        The Laguerre RSI is an RSI by John Ehlers that runs over the four elements of a Laguerre filter instead of
        over four prices. The first element is an exponential moving average and each next one an all-pass element
        that delays the low frequencies more than the high ones. That warps time: four elements look as far back as a
        much longer window, so the RSI is smooth yet reacts quickly, with only four values to compute it from.

        The formula for the Laguerre RSI starts from the four filter elements, each built from the one before with the
        damping factor $$gamma$$ between 0 and 1:

        - L_0 = (1 - gamma) * Close + gamma * L_0(t-1)
        - L_1 = -gamma * L_0 + L_0(t-1) + gamma * L_1(t-1)
        - L_2 = -gamma * L_1 + L_1(t-1) + gamma * L_2(t-1)
        - L_3 = -gamma * L_2 + L_2(t-1) + gamma * L_3(t-1)

        The rises CU and the falls CD between neighbouring elements take the place of the gains and losses of the RSI:

        - CU = sum(k=1..3, max(L_{k-1} - L_k, 0))
        - CD = sum(k=1..3, max(L_k - L_{k-1}, 0))

        The Laguerre RSI is the share of the rises in the total, on the scale of 0 to 100:

        - Laguerre RSI = 100 * CU / (CU + CD)

        A higher gamma smooths more and lags more; Ehlers uses $$gamma = 0.5$$. He buys when the Laguerre RSI crosses back
        above 20 and sells when it crosses back below 80. Because it reaches 0 and 100 often and stays there in a
        trend, it is read by its crossings back from the extremes rather than by its level.

        The Dynamic Momentum Index is an RSI by Tushar Chande and Stanley Kroll whose period changes with the
        volatility. A fixed period is a compromise: a period short enough to react in a fast market is too nervous in a
        quiet one. The Dynamic Momentum Index shortens its period when the recent volatility is above its average and
        lengthens it when it is below, so it reacts quickly in volatile markets and stays calm in quiet ones.

        The formula for the Dynamic Momentum Index starts from a volatility index: the standard deviation of the close
        over the last v periods, divided by its own simple moving average over the last a periods:

        - Volatility Index = StdDev(Close, v) / SMA(StdDev(Close, v), a)

        The period P is the base period n divided by that index and rounded down, bounded between a shortest and a
        longest period:

        - P = floor(n / Volatility Index)

        The index is an RSI over the last P changes of the close, with the gains and losses summed over those changes:

        - Gain = max(Close - Close(t-1), 0)
        - Loss = max(Close(t-1) - Close, 0)
        - DMI = 100 * Sum(Gain, P) / (Sum(Gain, P) + Sum(Loss, P))

        Chande uses a base period of $$n = 14$$, a 5-period standard deviation with its 10-period average, and a period
        between 5 and 30. The Dynamic Momentum Index is read like the RSI, but since its period shortens in volatile
        markets, it reaches its extremes sooner there than an RSI of fixed length.

        The Intraday Momentum Index is an RSI of the moves within each period by Tushar Chande: it compares the bodies
        of the periods that closed above their open with the bodies of all periods over the window. It is meant for
        traders who care about the move from open to close rather than from close to close, which the RSI measures.

        The formula for the Intraday Momentum Index starts from the gain and the loss within each period, the distance
        from the open to the close when the period closed above or below its open:

        - Intraday Gain = max(Close - Open, 0)
        - Intraday Loss = max(Open - Close, 0)

        The index is the share of the gains in all bodies over the last n periods, on a scale of 0 to 100:

        - IMI = 100 * Sum(Intraday Gain, n) / (Sum(Intraday Gain, n) + Sum(Intraday Loss, n))

        The Intraday Momentum Index is read like the RSI: high values mean the periods mostly closed above their open,
        which shows buying during the session, and low values the opposite. Gaps between one close and the next open
        do not count, so it can differ markedly from the RSI after a series of gaps.

        The Relative Momentum Index is an RSI by Roger Altman of the change over several periods, the momentum,
        instead of the change over one period. Because each change spans several periods, it holds its overbought and
        oversold readings longer and swings more smoothly than the RSI.

        The formula for the Relative Momentum Index starts from the momentum, the change of the close over the last m
        periods:

        - Momentum = Close - Close(t-m)

        As in the RSI, the relative strength divides Wilder's moving average of the positive momentum over the last n
        periods by that of the negative momentum, Wilder's moving average being an exponential moving average with a
        smoothing factor of $$1 / n$$:

        - Momentum RS = Wilder MA(max(Momentum, 0), n) / Wilder MA(max(-Momentum, 0), n)

        The index turns that ratio into a value between 0 and 100:

        - RMI = 100 - (100 / (1 + Momentum RS))

        With $$m = 1$$ the Relative Momentum Index is the RSI. It is read like the RSI, but a longer momentum period keeps
        it in the overbought or oversold zone longer in a trend, so it can be read by its turns out of those zones.

        For more information, see the following sources:

        - Relative Strength Index: Wilder, J.W. Jr. (1978). "New Concepts in Technical Trading Systems." Trend Research.
        - ConnorsRSI: Connors, L., Alvarez, C. & Radtke, M. (2012). "An Introduction to ConnorsRSI." Connors Research
          Trading Strategy Series.
        - ConnorsRSI: Connors, L. & Alvarez, C. (2009). "Short Term Trading Strategies That Work." TradingMarkets
          Publishing.
        - Laguerre RSI: Ehlers, J.F. (2004). "Cybernetic Analysis for Stocks and Futures." John Wiley & Sons, chapter
          14, "Time Warp - Without Space Travel."
        - Dynamic Momentum Index, Intraday Momentum Index: Chande, T.S. & Kroll, S. (1994). "The New Technical
          Trader." Wiley.
        - Relative Momentum Index: Altman, R. (1993). "Relative Momentum Index: Modifying RSI." Technical Analysis of
          Stocks & Commodities, 11(2), 57-60.

        Referenced against:
        - TA-Lib, RSI (RSI): https://ta-lib.org/functions/rsi.html
        - TA-Lib, CRSI (ConnorsRSI): https://ta-lib.org/functions/crsi.html
        - pandas-ta-classic, lrsi (Laguerre RSI): https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/momentum/lrsi.py#L29
        - TA-Lib, IMI (Intraday Momentum Index): https://ta-lib.org/functions/imi.html

        Shares similar logic:
        - finta, DYMI (Dynamic Momentum Index): https://github.com/peerchemist/finta/blob/1.3/finta/finta.py#L752

        Also known as:
        - Relative Strength Index: RSI, Wilder's RSI
        - ConnorsRSI: CRSI, Connors RSI
        - Laguerre RSI: LRSI, Ehlers' Laguerre RSI
        - Dynamic Momentum Index: DYMI, Chande's Dynamic Momentum Index, variable-term RSI
        - Intraday Momentum Index: IMI, intraday momentum
        - Relative Momentum Index: RMI

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close", in which case the open of method="intraday" is adjusted
                for dividends in the same way.
            window (int | None, optional): The number of periods for RSI calculation: of the RSI
                of the close ("connors"), the base period that the volatility index divides
                ("dynamic"), the number of periods to sum the gains and losses over
                ("intraday") and of Wilder's averages ("momentum"). Not used by "laguerre". Defaults to None, which uses 3 for
                "connors" and 14 for the others.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the RSI.
                Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation.
                Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            method (str, optional): The RSI. Options are: "standard" (Relative Strength Index), "connors"
                (ConnorsRSI), "laguerre" (Laguerre RSI), "dynamic" (Dynamic Momentum Index), "intraday" (Intraday
                Momentum Index), "momentum" (Relative Momentum Index). Defaults to "standard".
            streak_window (int, optional): The number of periods of the RSI of the streak. Only
                used when method="connors". Defaults to 2.
            rank_window (int, optional): The number of previous returns of the percent rank. Only
                used when method="connors". Defaults to 100.
            gamma (float, optional): The damping factor of the Laguerre filter, at least 0 and
                below 1: a higher value smooths more and lags more. Only used when
                method="laguerre". Defaults to 0.5.
            volatility_window (int, optional): The number of periods of the standard deviation.
                Only used when method="dynamic". Defaults to 5.
            average_window (int, optional): The number of periods of the average of the standard
                deviation. Only used when method="dynamic". Defaults to 10.
            minimum_window (int, optional): The shortest period of the RSI. Only used when
                method="dynamic". Defaults to 5.
            maximum_window (int, optional): The longest period of the RSI. Only used when
                method="dynamic". Defaults to 30.
            momentum_window (int, optional): The number of periods of the momentum. Only used when
                method="momentum". Defaults to 5.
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
            Relative Strength Index (RSI) values, between 0 and 100.

        Notes:
        - Relative Strength Index: the RSI agrees with TA-Lib's RSI. Wilder's moving average starts from the simple average
          of its first `window` values, as Wilder and TA-Lib start it.
        - ConnorsRSI: equals TA-Lib's CRSI. It starts `rank_window` + 1 periods after the first
          price, the first percent rank of a return.
        - Laguerre RSI: on the same scale of 0 to 100 as the other variants, as pandas-ta-classic's
          lrsi, where Ehlers' listing and the model function
          `cycle_model.get_laguerre_relative_strength_index` give a decimal between 0 and 1;
          otherwise they are equal. The filter elements start on the first price of each
          ticker's own history, as pandas-ta-classic starts them, so the first period is NaN;
          Ehlers' listing starts them from zero. When the four elements are equal (CU + CD is
          zero) the value before is kept, as in Ehlers' listing, where pandas-ta-classic gives 0.
        - Dynamic Momentum Index: the base period is `window`, the standard deviation covers
          `volatility_window` periods and its average `average_window`, and the period is bounded to
          between `minimum_window` and `maximum_window`. The period changes every period, which leaves
          no single period for Wilder's recursive average, so each period's RSI sums the gains and losses of its own last
          `Period` changes (Cutler's RSI), the summed form Chande also uses for his Momentum
          Oscillator (the Chande momentum oscillator). The standard deviation is the sample
          standard deviation (with $$n - 1$$ in the denominator). finta's DYMI rounds the Volatility Index before the
          division and takes an exponentially smoothed RSI over the periods before the current
          one, so it differs from this by up to 50 points.
        - Intraday Momentum Index: the IMI agrees with TA-Lib's IMI, except on a window in which every period
          closed at its open, which has no IMI (NaN) where TA-Lib returns 50.
        - Relative Momentum Index: with `momentum_window` = 1 it equals the RSI. The first `momentum_window`
          periods have no momentum, so the first average covers the first `window` momentums.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["BTCUSD", "ETHUSD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_relative_strength_index().tail(5)
        ```

        Which returns:

        | Date       |   BTCUSD |   ETHUSD |   Benchmark |
        |:-----------|---------:|---------:|------------:|
        | 2025-12-27 |  44.6846 |  45.0659 |             |
        | 2025-12-28 |  44.9649 |  45.241  |             |
        | 2025-12-29 |  42.4043 |  44.276  |     58.6691 |
        | 2025-12-30 |  47.7803 |  47.2561 |     57.6091 |
        | 2025-12-31 |  44.643  |  46.9887 |     51.5337 |
        """
        self._check_arguments(
            period,
            close_column,
            window=window,
            streak_window=streak_window,
            rank_window=rank_window,
            volatility_window=volatility_window,
            average_window=average_window,
            minimum_window=minimum_window,
            maximum_window=maximum_window,
            momentum_window=momentum_window,
        )
        methods = ("standard", "connors", "laguerre", "dynamic", "intraday", "momentum")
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
            window = 3 if method == "connors" else 14

        # The prices each variant takes, its calculation and its parameters.
        columns, function, arguments = {
            "standard": (
                [close_column],
                momentum_model.get_relative_strength_index,
                (window,),
            ),
            "connors": (
                [close_column],
                momentum_model.get_connors_relative_strength_index,
                (window, streak_window, rank_window),
            ),
            "laguerre": (
                [close_column],
                cycle_model.get_laguerre_relative_strength_index,
                (gamma,),
            ),
            "dynamic": (
                [close_column],
                momentum_model.get_dynamic_momentum_index,
                (
                    window,
                    volatility_window,
                    average_window,
                    minimum_window,
                    maximum_window,
                ),
            ),
            "intraday": (
                ["Open", close_column],
                momentum_model.get_intraday_momentum_index,
                (window,),
            ),
            "momentum": (
                [close_column],
                momentum_model.get_relative_momentum_index,
                (window, momentum_window),
            ),
        }[method]

        # The open of the Intraday Momentum Index is adjusted for dividends with the close.
        historical_data = (
            self._get_historical_data(period, close_column)
            if method in ("intraday", "laguerre")
            else self._historical_data[period]
        )

        relative_strength_index = calculate_per_ticker(
            historical_data, columns, function, *arguments
        ).loc[self._start_date : self._end_date]

        # Ehlers' Laguerre RSI is a decimal, shown on the 0 to 100 scale of the others.
        if method == "laguerre":
            relative_strength_index = relative_strength_index * 100

        return finalize_dataset(
            dataset=relative_strength_index,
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
    def get_true_strength_index(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        long_window: int | None = None,
        short_window: int | None = None,
        signal_window: int | None = None,
        method: Literal["standard", "ergodic"] = "standard",
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the True Strength Index (TSI) or the SMI Ergodic Indicator and Oscillator, which show the
        direction and strength of momentum.

        The True Strength Index (TSI) is a momentum oscillator that shows the direction and strength of momentum on a
        scale of -100 to 100. William Blau designed it to reduce the noise of momentum without the lag of a single
        long moving average: smoothing the price change twice with exponential moving averages filters out noise while
        lagging less, and dividing it by the same double smoothing of the absolute change bounds the result, so its
        level can be compared over time and between assets.

        The formula for the True Strength Index starts from the momentum, the change of the closing price over one period:

        - Momentum = Close - Close(t-1)

        The TSI smooths the momentum with an exponential moving average over the last r periods and then over the last
        s periods, and divides it by the same double smoothing of the absolute momentum:

        - TSI = 100 * EMA(EMA(Momentum, r), s) / EMA(EMA(abs(Momentum), r), s)

        The signal line is the exponential moving average of the TSI over the last p periods:

        - Signal Line = EMA(TSI, p)

        Blau smooths over $$r = 25$$ and then $$s = 13$$ periods, and the signal line runs over 7 periods by default. The
        TSI is 100 when every change was up and -100 when every change was down. The TSI crossing zero means the smoothed
        momentum has turned, and crossing its signal line is the faster trigger. Divergences between the TSI and the price
        warn that a trend loses strength.

        The SMI Ergodic Indicator of William Blau is the True Strength Index with short smoothing periods. It comes with
        a signal line, and the gap between the indicator and its signal line is the SMI Ergodic Oscillator. The shorter
        smoothing makes it react faster than the TSI, and the oscillator shows the crossings of the indicator and its
        signal line as a histogram, in the way the MACD histogram shows those of the MACD.

        The formula for the SMI Ergodic Indicator starts from the momentum, the change of the closing price over one
        period, and smooths it and its absolute value with an exponential moving average over the last r periods and
        then over the last s periods:

        - Momentum = Close - Close(t-1)
        - Smoothed Momentum = EMA(EMA(Momentum, r), s)
        - Smoothed Absolute Momentum = EMA(EMA(abs(Momentum), r), s)

        The indicator is the smoothed momentum as a share of the smoothed absolute momentum, on a scale of -100 to
        100:

        - SMI Ergodic Indicator = 100 * Smoothed Momentum / Smoothed Absolute Momentum

        The signal line is the exponential moving average of the indicator over the last p periods, and the SMI
        Ergodic Oscillator the difference between the two:

        - Signal Line = EMA(SMI Ergodic Indicator, p)
        - SMI Ergodic Oscillator = SMI Ergodic Indicator - Signal Line

        The defaults are $$r = 20$$, $$s = 5$$ and $$p = 5$$. Blau trades the direction of the SMI Ergodic Oscillator: a
        turn up from below zero is a buy signal, a turn down from above zero a sell signal. With short smoothing it
        gives more signals than the TSI, and more false ones in a market without a trend.

        For more information, see the following sources:

        - True Strength Index, SMI Ergodic Indicator: Blau, W. (1995). "Momentum, Direction, and Divergence." Wiley.

        Referenced against:
        - TA-Lib, TSI (TSI): https://ta-lib.org/functions/tsi.html
        - pandas-ta-classic, smi (SMI Ergodic Indicator): https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/momentum/smi.py#L13

        Also known as:
        - True Strength Index: TSI, double smoothed momentum
        - SMI Ergodic Indicator: SMI Ergodic, SMIIO, SMI Ergodic Oscillator, ergodic oscillator

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close".
            long_window (int | None, optional): The number of periods of the first EMA of the price
                change. Defaults to None, which is 25 with method="standard" and 20 with
                method="ergodic".
            short_window (int | None, optional): The number of periods of the second EMA. Defaults
                to None, which is 13 with method="standard" and 5 with method="ergodic".
            signal_window (int | None, optional): The number of periods of the EMA of the indicator
                that gives the signal line. Defaults to None, which is 7 with method="standard" and 5
                with method="ergodic".
            method (str, optional): Options are: "standard" (True Strength Index, with its signal line), "ergodic"
                (SMI Ergodic Indicator, its signal line and the histogram, the SMI Ergodic Oscillator). Defaults to
                "standard".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the indicator lines.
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
            pd.Series or pd.DataFrame: True Strength Index and Signal Line values, or for the
            ergodic form the SMI Ergodic Indicator, Signal Line and Histogram (the SMI Ergodic
            Oscillator) values, between -100 and 100.

        Notes:
        - r, s and p are `long_window`, `short_window` and `signal_window`. The SMI Ergodic Oscillator
          is the Histogram column.
        - Every EMA is seeded with the simple average of its first values and is missing
          before it, as in TA-Lib and StockCharts, so the indicator starts `long_window` +
          `short_window` - 1 periods after the first price and the signal line (and histogram)
          `signal_window` - 1 periods later.
        - A stretch without any price change leaves the indicator missing.
        - The TSI agrees with TA-Lib's TSI, which has no signal line, with either set of windows.
          The three SMI Ergodic columns agree with pandas-ta-classic's smi times 100, as
          pandas-ta-classic uses a scale of -1 to 1.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2024-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_true_strength_index().xs("MSFT", level=1, axis="columns").tail(5)
        ```

        Which returns:

        | Date       |   Signal Line |   True Strength Index |
        |:-----------|--------------:|----------------------:|
        | 2025-12-24 |      -12.4871 |               -8.9924 |
        | 2025-12-26 |      -11.3039 |               -7.7544 |
        | 2025-12-29 |      -10.1871 |               -6.8369 |
        | 2025-12-30 |       -9.1285 |               -5.9526 |
        | 2025-12-31 |       -8.3772 |               -6.1233 |
        """
        self._check_arguments(
            period,
            close_column,
            long_window=long_window,
            short_window=short_window,
            signal_window=signal_window,
        )
        check_option("method", method, ("standard", "ergodic"))
        check_period(
            period, ["intraday", "daily", "weekly", "monthly", "quarterly", "yearly"]
        )
        if period == "intraday":
            if self._historical_data[period].empty:
                raise InvalidArgumentError(
                    "Please define the 'intraday_period' parameter when initializing the Toolkit."
                )
            close_column = "Close"

        # Blau's windows for the TSI and the common ones of the SMI Ergodic Indicator.
        default_windows = (20, 5, 5) if method == "ergodic" else (25, 13, 7)
        long_window = long_window if long_window is not None else default_windows[0]
        short_window = short_window if short_window is not None else default_windows[1]
        signal_window = (
            signal_window if signal_window is not None else default_windows[2]
        )

        historical_data = self._historical_data[period]

        true_strength_index = calculate_per_ticker(
            historical_data,
            [close_column],
            (
                momentum_model.get_smi_ergodic_indicator
                if method == "ergodic"
                else momentum_model.get_true_strength_index
            ),
            long_window,
            short_window,
            signal_window,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=true_strength_index,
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
    def get_balance_of_power(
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
        Calculate the Balance of Power (BOP): how far the close lies from the open as a share of the range, which
        shows whether buyers or sellers control the period.

        The Balance of Power (BOP) indicator of Igor Livshin measures the strength of buyers versus sellers in the
        market. It relates the move from the open to the close of one period to the high-low range of that same period.

        The formula for the Balance of Power is as follows:

        - BOP = (Close - Open) / (High - Low)

        Where Open, High, Low and Close are those of the current period. With the dividend-adjusted close, the open, high
        and low are adjusted by the same factor. A flat period, where the high equals the low, has a Balance of Power of
        0.

        The BOP runs from -1, a period that opened on its high and closed on its low, to 1, the reverse: positive values
        show the buyers in control and negative values the sellers. A value of 0.6 means the period closed 60% of its
        range above where it opened. As a ratio to the range, it compares across tickers and price levels, which the plain
        difference of the close and the open does not.

        A single period's BOP is noisy; a moving average of it over several periods shows the trend in the balance between
        buyers and sellers, and a divergence between a rising price and a falling smoothed BOP is read as a weakening of
        the buyers. The BOP measures the body of the period only, from the open to the close, and ignores gaps: a stock
        that gaps up and drifts lower during the day shows sellers in control on a day it rose. A small range turns a
        small move into a large BOP, so a quiet period carries as much weight as a volatile one. The Qstick averages the
        same body in price units, and the Internal Bar Strength measures the close against the low instead of the open.

        For more information, see the following sources:

        - Igor Livshin, who created the indicator; described in Kaufman, P.J. (2005). "New Trading Systems and
          Methods." 4th ed. Wiley.

        Referenced against:
        - TA-Lib, BOP: https://ta-lib.org/functions/bop.html

        Also known as: BOP.

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close", in which case the open, high and low prices are adjusted
                for dividends in the same way.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the BOP.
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
            Balance of Power (BOP) values.

        Notes:
        - The BOP agrees with TA-Lib's BOP.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["^FTSE"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_balance_of_power().tail(5)
        ```

        Which returns:

        | Date       |    ^FTSE |   Benchmark |
        |:-----------|---------:|------------:|
        | 2025-12-24 |  -0.5953 |      0.802  |
        | 2025-12-26 |          |     -0.1381 |
        | 2025-12-29 |  -0.1212 |      0.099  |
        | 2025-12-30 |   0.7846 |     -0.2222 |
        | 2025-12-31 |  -0.279  |     -0.9239 |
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

        balance_of_power = calculate_per_ticker(
            historical_data,
            ["Open", "High", "Low", close_column],
            momentum_model.get_balance_of_power,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=balance_of_power,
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
    def get_internal_bar_strength(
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
        Calculate the Internal Bar Strength (IBS): where the close lies within the range of its period, from 0 (at
        the low) to 1 (at the high).

        The Internal Bar Strength is where the close sits within the period's own range: 0 for a close
        on the low, 1 for a close on the high. It is a mean-reversion measure: in equity indices and ETFs
        a close near the low of the day (an IBS below about 0.2) has tended to be followed by higher
        returns the next day, and a close near the high (above about 0.8) by lower returns.

        The formula for the Internal Bar Strength is as follows:

        - IBS = (Close - Low) / (High - Low)

        Where Close, High and Low are the current period's close, high and low. With the dividend-adjusted close, the high
        and the low are adjusted by the same factor, so the close stays within the range. A period without a range, where
        the high equals the low, has no IBS.

        The IBS looks only inside one period and ignores the previous close, so it describes how the period ended relative
        to how it traded: 0.5 is a close in the middle of the range, near 0 a close on the low after selling into the
        close, near 1 a close on the high. The mean-reversion pattern that Pagonidis (2014) documents is a short-term
        effect in equity indices and ETFs, measured for the next day's return; it is a statistical tendency across many
        days rather than a rule for any single one, and nothing guarantees it holds for an individual stock, another asset
        class or after it became widely known.

        As a single-period number, the IBS is noisy and says nothing about the size of the move: a close on the low of a
        tiny range gives the same 0 as one on the low of a crash. A gap is also invisible, as a day that gaps down and
        closes on its high reads 1. Weekly or monthly bars describe where the close sat within the range of the whole
        period, a different and slower measure than the daily IBS. The Williams %R and the Stochastic Oscillator place the
        close in the range of several periods, and the Balance of Power relates the move from the open to the same range.

        For more information, see the following sources:

        - Pagonidis, A.S. (2014). "The IBS Effect: Mean Reversion in Equity ETFs." NAAIM Founders Award paper.

        Referenced against:
        - TA-Lib, IBS: https://ta-lib.org/functions/ibs.html

        Also known as: IBS, internal bar strength.

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close", in which case the open, high and low prices are adjusted
                for dividends in the same way.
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
            pd.Series or pd.DataFrame: Internal Bar Strength (IBS) values as a decimal between 0 and 1.

        Notes:
        - The IBS agrees with TA-Lib's IBS, except on a period without a range (High equal to Low), which
          has no IBS (NaN) where TA-Lib returns 0.5.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["SPY", "QQQ"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_internal_bar_strength().tail(5)
        ```

        Which returns:

        | Date       |    QQQ |   Benchmark |
        |:-----------|-------:|------------:|
        | 2025-12-24 | 0.8633 |      0.8515 |
        | 2025-12-26 | 0.3151 |      0.4351 |
        | 2025-12-29 | 0.5284 |      0.5687 |
        | 2025-12-30 | 0.0709 |      0.2172 |
        | 2025-12-31 | 0.044  |      0.0372 |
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

        internal_bar_strength = calculate_per_ticker(
            historical_data,
            ["High", "Low", close_column],
            momentum_model.get_internal_bar_strength,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=internal_bar_strength,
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
    def get_qstick(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        window: int = 10,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the Qstick: the average of the close minus the open over a window, which shows whether candles
        have been mostly rising or falling.

        Qstick, developed by Tushar Chande, is the moving average of the candlestick bodies, Close - Open, over the
        window. It turns
        the colour of the recent candles into a number: above zero the periods closed above their open on
        average (white candles, buying pressure), below zero below their open (black candles, selling
        pressure). A cross of zero is read as a change of the pressure.

        The formula for the Qstick is as follows:

        - Qstick = SMA(Close - Open, n)

        Where Close and Open are the close and the open of every period and SMA the simple moving average over the window,
        10 periods by default. With the dividend-adjusted close, the open is adjusted by the same factor. Here $$n$$ is
        the `window`.

        Chande and Kroll (1994) turn the candlestick reading of white and black bodies into a number. The Qstick is in
        price units: a Qstick of 0.5 means the periods of the window closed on average half a unit above their open. The
        level therefore compares only within one ticker over a span in which the price did not change much; across tickers
        or a long history it needs dividing by the price. The direction and the crossings of zero carry the information,
        and a rising Qstick shows that the bodies grow in favour of the buyers.

        The Qstick measures only the body of the candles, the move from the open to the close, and ignores what happens
        between periods: a stock that gaps up every morning and drifts lower during the day shows a negative Qstick while
        it rises from day to day. For stocks a good part of the return can come overnight, so the Qstick and the
        close-to-close trend can point in opposite directions. Over a window that holds a few large candles it is
        dominated by them. The Balance of Power divides the same body by the range of the period, which makes it
        comparable across tickers.

        For more information, see the following sources:

        - Chande, T.S. & Kroll, S. (1994). "The New Technical Trader." Wiley.

        Referenced against:
        - TA-Lib, QSTICK: https://ta-lib.org/functions/qstick.html

        Also known as: Qstick, QSTICK, Q-stick.

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close", in which case the open, high and low prices are adjusted
                for dividends in the same way.
            window (int, optional): The number of periods of the moving average. Defaults to 10.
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
            pd.Series or pd.DataFrame: Qstick values, in price units.

        Notes:
        - Qstick agrees with TA-Lib's QSTICK and pandas-ta-classic's qstick.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_qstick().tail(5)
        ```

        Which returns:

        | Date       |    AAPL |   MSFT |   Benchmark |
        |:-----------|--------:|-------:|------------:|
        | 2025-12-24 | -0.6886 | 1.1227 |     -0.5913 |
        | 2025-12-26 | -0.6577 | 0.5435 |     -1.0227 |
        | 2025-12-29 | -0.5889 | 0.8936 |     -0.3578 |
        | 2025-12-30 |  0.0399 | 1.571  |      0.0942 |
        | 2025-12-31 | -0.2581 | 0.7081 |     -0.3881 |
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

        qstick = calculate_per_ticker(
            historical_data,
            ["Open", close_column],
            momentum_model.get_qstick,
            window,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=qstick,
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
    def get_awesome_oscillator(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        short_window: int = 5,
        long_window: int = 34,
        signal_window: int = 5,
        method: Literal["standard", "accelerator"] = "standard",
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the Awesome Oscillator (AO) or the Accelerator/Decelerator Oscillator (AC), which show the
        momentum of the market (AO) and whether it speeds up or slows down (AC).

        The Awesome Oscillator (AO) measures the momentum of the market as the gap between a fast and a slow simple
        moving average of the median price, the midpoint of each period's high and low. Bill Williams introduced it in
        his trading method built on chaos theory, as a simple measure of the driving force behind the price: by using
        the median price rather than the close it looks at where most of the trading took place in each period instead
        of at its last trade.

        The formula for the Awesome Oscillator starts from the median price of each period:

        - Median Price = (High + Low) / 2

        The oscillator is the simple moving average of the median price over the last m periods minus that over the
        last n periods, with m shorter than n:

        - AO = SMA(Median Price, m) - SMA(Median Price, n)

        Williams uses $$m = 5$$ and $$n = 34$$. A positive AO means the recent median prices lie above the longer-term
        ones, so momentum is upward; a cross of the AO above zero happens exactly when the fast average crosses above the
        slow one, and vice versa. Williams reads it by the colour of its bars, green for a bar higher than the one before
        and red for a lower one, and trades three patterns: the zero line cross, the saucer, a dip of two bars within a
        rise above zero, and the twin peaks, two lows below zero of which the second is higher. Like every momentum
        measure based on moving averages, it lags the price.

        The Accelerator Oscillator (AC), or Accelerator/Decelerator Oscillator, measures how the momentum of the
        Awesome Oscillator changes, its acceleration. Bill Williams built it on the premise that momentum changes
        direction before the price does, and acceleration before momentum: the AC turns before the AO, which turns
        before the price, so it is the earliest warning of the three.

        The formula for the Accelerator Oscillator starts from the median price of each period:

        - Median Price = (High + Low) / 2

        It builds the Awesome Oscillator from it, the simple moving average of the median price over the last m
        periods minus that over the last n periods, with m shorter than n:

        - AO = SMA(Median Price, m) - SMA(Median Price, n)

        The AC is the Awesome Oscillator minus its own simple moving average over the last s periods:

        - AC = AO - SMA(AO, s)

        Williams uses $$m = 5$$, $$n = 34$$ and $$s = 5$$. A positive AC means momentum accelerates upward, a negative one
        that it accelerates downward. Williams reads the AC by the colour of its bars: two rising bars in a row above zero
        (three below zero) are a buy signal, two falling bars below zero (three above zero) a sell signal. Because it
        reacts to changes in momentum, it gives many signals in a choppy market.

        For more information, see the following sources:

        - Awesome Oscillator, Accelerator/Decelerator Oscillator: Williams, B. (1995). "Trading Chaos: Applying Expert
          Techniques to Maximize Your Profits." Wiley.
        - Awesome Oscillator, Accelerator/Decelerator Oscillator: Williams, B. (1998). "New Trading Dimensions: How to
          Profit from Chaos in Stocks, Bonds, and Commodities." Wiley.

        Referenced against:
        - TA-Lib, AO (Awesome Oscillator): https://ta-lib.org/functions/ao.html
        - TA-Lib, AC (Accelerator/Decelerator Oscillator): https://ta-lib.org/functions/ac.html

        Also known as:
        - Awesome Oscillator: AO, Bill Williams Awesome Oscillator
        - Accelerator/Decelerator Oscillator: AC, Accelerator Oscillator, Acceleration/Deceleration Oscillator, AC
          oscillator

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close", in which case the open, high and low prices are adjusted
                for dividends in the same way.
            short_window (int, optional): The number of periods for the short-term SMA of the
                median price. Defaults to 5.
            long_window (int, optional): The number of periods for the long-term SMA of the
                median price. Defaults to 34.
            signal_window (int, optional): The number of periods for the SMA of the Awesome
                Oscillator, with method="accelerator" only. Defaults to 5.
            method (str, optional): Options are: "standard" (Awesome Oscillator), "accelerator" (Accelerator
                Oscillator). Defaults to "standard".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the oscillator.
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
            pd.Series or pd.DataFrame: Awesome Oscillator (AO) or Accelerator Oscillator (AC)
            values, in price units.

        Notes:
        - There is no academic journal citation for the Awesome and Accelerator Oscillators.
          Like most of Bill Williams' indicators, they are practitioner-developed tools rather
          than ones derived from a published financial paper; the standard textbook sources are
          Williams' books above.
        - The AO agrees with TA-Lib's AO, and the AC with TA-Lib's AC; the AC starts
          `long_window` + `signal_window` — 2 periods after the first price.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["SOLUSD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_awesome_oscillator().tail(5)
        ```

        Which returns:

        | Date       |   SOLUSD |   Benchmark |
        |:-----------|---------:|------------:|
        | 2025-12-27 |  -8.9048 |             |
        | 2025-12-28 |  -8.6621 |             |
        | 2025-12-29 |  -7.5992 |     10.4586 |
        | 2025-12-30 |  -6.6618 |     11.0505 |
        | 2025-12-31 |  -5.546  |     10.5955 |
        """
        self._check_arguments(
            period,
            close_column,
            short_window=short_window,
            long_window=long_window,
            signal_window=signal_window,
        )
        check_option("method", method, ("standard", "accelerator"))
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

        if method == "accelerator":
            awesome_oscillator = calculate_per_ticker(
                historical_data,
                ["High", "Low"],
                momentum_model.get_accelerator_oscillator,
                short_window,
                long_window,
                signal_window,
            )
        else:
            awesome_oscillator = calculate_per_ticker(
                historical_data,
                ["High", "Low"],
                momentum_model.get_awesome_oscillator,
                short_window,
                long_window,
            )

        return finalize_dataset(
            dataset=awesome_oscillator.loc[self._start_date : self._end_date],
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
    def get_vortex_indicator(
        self,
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
        Calculate the Vortex Indicator: the upward and downward movement of the prices relative to their true range,
        whose crossings mark the start of a new trend.

        The Vortex Indicator of Etienne Botes and Douglas Siepman (2010) quantifies the presence and strength of a
        directional trend by comparing each period's price movement away from the prior period's range to the period's
        overall volatility (True Range). It consists of two lines, VI+ and VI-, whose crossovers signal potential
        trend changes: VI+ above VI- suggests an uptrend is in control, VI- above VI+ suggests a downtrend is in
        control.

        The formula for the Vortex Indicator is as follows:

        - VM Plus = abs(High - Low(t-1))
        - VM Minus = abs(Low - High(t-1))
        - VI Plus = Sum(VM Plus, n) / Sum(True Range, n)
        - VI Minus = Sum(VM Minus, n) / Sum(True Range, n)

        Where High and Low are the current period's high and low, Low(t-1) and High(t-1) those of the previous period, the
        True Range the largest of the period's range and the distances of its high and low from the previous close, and
        $$Sum(x, n)$$ the sum of x over the last n periods, 14 by default. With the dividend-adjusted close, the high and
        the low are adjusted by the same factor. Here $$n$$ is the `window`.

        VM Plus measures how far the high reached above the previous low, the upward vortex, and VM Minus how far the low
        reached below the previous high, the downward vortex. Dividing their sums by the sum of the true ranges makes both
        a share of the volatility of the window, so they compare across tickers. In an uptrend the highs keep rising away
        from the previous lows and VI+ exceeds VI-; in a downtrend the reverse. Botes and Siepman (2010) take the
        crossings of the two lines as the signals: VI+ crossing above VI- as the start of an uptrend and below it as the
        start of a downtrend, with the extremes of the following period as the entry.

        In a sideways market the two lines run close together and cross often, which gives many signals that reverse. The
        values are not bounded at 1, as the upward and downward movements can each exceed the true range, so a level alone
        means little; the gap between the lines carries the information. The window sets how quickly they react: a short
        window crosses often, a long one late. The Directional Movement Index of Wilder measures upward and downward
        movement too, but only the part of the range beyond the previous high or low, and the Aroon Indicator times the
        highs and lows instead of measuring them.

        For more information, see the following source:

        - Botes, E. and Siepman, D. (2010). "The Vortex Indicator." Technical Analysis of Stocks & Commodities, 28(1).

        Also known as: VI, Vortex Indicator +/-.

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close", in which case the open, high and low prices are adjusted
                for dividends in the same way.
            window (int, optional): The number of periods to sum the directional movement and
                true range over. Defaults to 14.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the VI+ and VI- values.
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
            VI+ and VI- values.

        Notes:
        - Reference: Botes, E., & Siepman, D. (2010). "The Vortex Indicator." Technical Analysis
          of Stocks & Commodities, 28(1), 20-30.
        - VI+ and VI- agree with TA-Lib's VORTEX.

        Referenced against:
        - TA-Lib, VORTEX: https://ta-lib.org/functions/vortex.html

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AUDUSD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_vortex_indicator().xs("AUDUSD", level=1, axis="columns").tail(5)
        ```

        Which returns:

        | Date       |    VI+ |    VI- |
        |:-----------|-------:|-------:|
        | 2025-12-26 | 1.1422 | 0.9189 |
        | 2025-12-28 | 1.1661 | 0.8887 |
        | 2025-12-29 | 1.1108 | 0.8889 |
        | 2025-12-30 | 1.1099 | 0.8697 |
        | 2025-12-31 | 1.0576 | 0.9069 |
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

        vortex_indicator = calculate_per_ticker(
            historical_data,
            ["High", "Low", close_column],
            momentum_model.get_vortex_indicator,
            window,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=vortex_indicator,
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
    def get_elder_ray_index(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        window: int = 13,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the Elder Ray Index: how far the high (Bull Power) and the low (Bear Power) lie from an
        exponential moving average, which shows the strength of the buyers and the sellers.

        The Elder Ray Index of Alexander Elder measures buying and selling pressure in the market relative to a
        trend baseline (an Exponential Moving Average of the closing price). Bull Power captures
        how far the high extends above the EMA (buying pressure), while Bear Power captures how
        far the low extends below the EMA (selling pressure).

        The formula for the Elder Ray Index is as follows:

        - Bull Power = High - EMA(Close, n)
        - Bear Power = Low - EMA(Close, n)

        Where High and Low are the period's high and low and EMA(Close, n) the exponential moving average of the close
        over n periods, 13 by default, the window Elder uses. With the dividend-adjusted close, the high and the low are
        adjusted by the same factor. Positive Bull Power shows buyers able to push the price above the average, negative
        Bear Power sellers able to push it below. Here $$n$$ is the `window`.

        Elder (1993) reads the two powers together with the slope of the average, which gives the trend: in an uptrend, a
        negative Bear Power that rises towards zero is his buying opportunity, the sellers losing strength during a
        pullback; in a downtrend, a positive Bull Power that falls is his selling opportunity. Divergences, such as a new
        high in the price with a lower peak in Bull Power, warn that the trend is losing its support. The powers are not
        meant to be traded on their own, against the direction of the average.

        Both powers are in price units, so they compare only within one ticker over a span in which the price level did
        not change much. They measure the extremes of each period, a single spike up or down sets the value, and they
        depend on the window of the average: a short window stays close to the price and gives small powers, a long one
        lets them grow with the trend. In a strong uptrend both powers can be positive, and in a strong downtrend both
        negative, so the sign of one of them alone says little about the balance. The Elder Impulse System combines the
        same average with the MACD histogram, and the Force Index, also by Elder, brings in the volume.

        For more information, see the following sources:

        - Elder, A. (1993). "Trading for a Living: Psychology, Trading Tactics, Money Management." Wiley.

        Also known as: Elder Ray, Bull Power, Bear Power.

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close", in which case the open, high and low prices are adjusted
                for dividends in the same way.
            window (int, optional): The number of periods for the EMA used as the trend baseline.
                Defaults to 13, as originally proposed by Elder.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the Bull and Bear Power.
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
            Bull Power and Bear Power values.

        Notes:
        - When the close is above the EMA (uptrend), Bull Power tends to stay positive and Bear
          Power moves toward zero from below; when the close is below the EMA (downtrend), both
          tend to be negative.
        - Reference: Elder, A. (1993). "Trading for a Living." Wiley.
        - Bull Power and Bear Power agree with TA-Lib's ERI.

        Referenced against:
        - TA-Lib, ERI: https://ta-lib.org/functions/eri.html

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["HGUSD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_elder_ray_index().xs("HGUSD", level=1, axis="columns").tail(5)
        ```

        Which returns:

        | Date       |   Bear Power |   Bull Power |
        |:-----------|-------------:|-------------:|
        | 2025-12-26 |       0.1171 |       0.3356 |
        | 2025-12-28 |       0.1638 |       0.3223 |
        | 2025-12-29 |      -0.0388 |       0.3272 |
        | 2025-12-30 |      -0.0877 |       0.1728 |
        | 2025-12-31 |       0.0063 |       0.1473 |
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

        elder_ray_index = calculate_per_ticker(
            historical_data,
            ["High", "Low", close_column],
            momentum_model.get_elder_ray_index,
            window,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=elder_ray_index,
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
    def get_rate_of_change(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        window: int | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        method: Literal["percentage", "absolute"] = "percentage",
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the Rate of Change (ROC), as a percentage or in price units (the Momentum): the change of the
        price over a window, the speed at which the price moves.

        The Rate of Change (ROC) is a pure momentum oscillator: the change of the price over a fixed number of periods
        as a share of the price at the start. It is the basis of many other momentum measures: it compares the price with
        itself some periods earlier, so it shows how fast the price moves, and expressing the change as a share of the
        earlier price makes it comparable between assets and over time.

        The formula for the Rate of Change divides the closing price by the closing price n periods earlier:

        - ROC = Close / Close(t-n) - 1

        The Rate of Change oscillates around zero: positive values mean the price is higher than n periods ago, upward
        momentum, and negative values that it is lower. A Rate of Change that falls while the price still rises says
        the move slows down, and its turns can come before those of the price. Its extremes depend on the asset and
        the window, so overbought and oversold levels are read from its own history rather than from fixed thresholds.
        The price n periods ago drops out of the window with the next period, so a large move that far back can make
        the Rate of Change jump without any change in the current price.

        The Momentum is the change of the price over a fixed number of periods in price units, the simplest measure of
        the speed of a move. It answers the same question as the Rate of Change, how far the price moved over the
        window, in the currency of the price instead of as a share.

        The formula for the Momentum subtracts the closing price n periods earlier from the closing price:

        - Momentum = Close - Close(t-n)

        The Momentum is read like the Rate of Change: above zero the price is higher than n periods ago, below zero
        lower, and momentum that falls while the price still rises says the move slows down. Because it is in price
        units, its level scales with the price: it cannot be compared between assets, and for the same asset a move of
        the same share gives a larger Momentum at a higher price.

        For more information, see the following sources:

        - Rate of Change, Momentum: Murphy, J.J. (1999). "Technical Analysis of the Financial Markets." New York
          Institute of Finance.
        - Rate of Change, Momentum: Pring, M.J. (1991). "Technical Analysis Explained." 3rd ed. McGraw-Hill.

        Referenced against:
        - TA-Lib, ROCP (Rate of Change): https://ta-lib.org/functions/rocp.html
        - TA-Lib, MOM (Momentum): https://ta-lib.org/functions/mom.html

        Also known as:
        - Rate of Change: ROC, Price Rate of Change
        - Momentum: MOM, price momentum

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close".
            window (int, optional): Number of periods to look back for the rate of change
                calculation. Defaults to None, which uses 12 for "percentage" and 10 for "absolute".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the Rate of Change.
                Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation.
                Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            method (str, optional): Options are: "percentage" (Rate of Change, as a decimal), "absolute" (Momentum, in
                price units). Defaults to "percentage".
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
            pd.Series or pd.DataFrame: Rate of Change values as a decimal (0.05 is 5%), or for the
            Momentum, the change in price in price units.

        Notes:
        - The Rate of Change is a decimal and agrees with TA-Lib's ROCP; TA-Lib's ROC is the same in
          percent.
        - Momentum: the Momentum agrees with TA-Lib's MOM, pandas-ta-classic's mom and finta's MOM.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["GCUSD", "SIUSD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_rate_of_change().tail(5)
        ```

        Which returns:

        | Date       |   GCUSD |   SIUSD |   Benchmark |
        |:-----------|--------:|--------:|------------:|
        | 2025-12-26 |  0.0518 |  0.245  |      0.0136 |
        | 2025-12-28 |  0.0411 |  0.2629 |             |
        | 2025-12-29 |  0.0019 |  0.1081 |      0.0034 |
        | 2025-12-30 |  0.0125 |  0.2305 |     -0.0002 |
        | 2025-12-31 | -0.0075 |  0.0553 |      0.0032 |
        """
        self._check_arguments(period, close_column, window=window)
        methods = ("percentage", "absolute")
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
            window = 10 if method == "absolute" else 12

        historical_data = self._historical_data[period]

        rate_of_change = calculate_per_ticker(
            historical_data,
            [close_column],
            (
                momentum_model.get_momentum
                if method == "absolute"
                else momentum_model.get_rate_of_change
            ),
            window,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=rate_of_change,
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
    def get_choppiness_index(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        window: int = 14,
        range_method: str = "high_low",
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the Choppiness Index (CHOP): how much of the range of a window the price travelled, from trending
        (near 0) to choppy and sideways (near 100).

        The Choppiness Index of E.W. Dreiss quantifies whether the market is trending or moving sideways
        ("choppy") by comparing the sum of True Range over the window (a measure of the
        total price path travelled) to the net range the price actually covered over that
        same window (the distance between the highest high and the lowest low). When price
        travels a long, winding path but ends up covering little net ground, the index is
        high (near 100), signalling a choppy, range-bound market. When price travels
        efficiently in one direction, the index is low (near 0), signalling a trending
        market.

        The formula for the Choppiness Index is as follows:

        - CHOP = 100 * log(Sum(True Range, n) / (Max(High, n) - Min(Low, n))) / log(n)

        Where $$Sum(x, n)$$, $$max(x, n)$$ and $$min(x, n)$$ are the sum, highest and lowest value of x over the last n
        periods. The logarithms have base 10 in the source, which cancels out in the ratio. The net range can also be
        measured on the true highs and lows, $$max(High, Previous Close)$$ and $$min(Low, Previous Close)$$, the range the
        summed True Ranges span, so a gap between periods counts in both the path and the net range. Here $$n$$ is the
        `window`.

        Values above 61.8 are commonly read as a choppy market and values below 38.2 as a trending one, two
        Fibonacci levels. A high value after a trend often precedes a new move, as the price
        consolidates before it, and a low value marks a trend that has run far and may pause. The index shows whether
        the market trends, not in which direction, so it is used to choose between trend-following and range
        strategies rather than as a signal on its own.

        For more information, see the following sources:

        - Kaufman, P.J. (2013). "Trading Systems and Methods." 5th ed. Wiley.

        Referenced against:
        - TA-Lib, CHOP: https://ta-lib.org/functions/chop.html
        - TA-Lib, CHOPTR: https://ta-lib.org/functions/choptr.html

        Also known as: CHOP, CHOPTR, Choppiness Index.

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close", in which case the open, high and low prices are adjusted
                for dividends in the same way.
            window (int, optional): Number of periods to consider for the Choppiness Index
                calculation, at least 2. Defaults to 14.
            range_method (str, optional): The net range the summed True Range is divided by. Options are:
                "high_low" (the highest high minus the lowest low), "true_range" (the highest true high minus
                the lowest true low, TA-Lib's CHOPTR). Defaults to "high_low".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the Choppiness Index.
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
            pd.Series or pd.DataFrame: Choppiness Index values, bounded between 0 and 100.
            Values above 61.8 are commonly read as signalling a choppy (range-bound) market,
            while values below 38.2 are commonly read as signalling a trending market.

        Notes:
        - Developed by Australian commodities trader Bill Dreiss; there is no formal journal
          citation. The standard textbook treatment is Kaufman, P.J. (2013). "Trading Systems
          and Methods." 5th ed. Wiley.
        - The Choppiness Index agrees with TA-Lib's CHOP, and with the net range on the true highs and lows TA-Lib's
          CHOPTR. The first period counts with its High — Low range, so the index starts on period
          `window`, one period before TA-Lib's.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["EURUSD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_choppiness_index().tail(5)
        ```

        Which returns:

        | Date       |   EURUSD |   Benchmark |
        |:-----------|---------:|------------:|
        | 2025-12-26 |  58.6157 |     50.3552 |
        | 2025-12-28 |  61.2072 |             |
        | 2025-12-29 |  61.879  |     49.989  |
        | 2025-12-30 |  63.269  |     49.6207 |
        | 2025-12-31 |  63.0658 |     48.7037 |
        """
        self._check_arguments(period, close_column, window=window)
        # The denominator log10(window) is 0 for a window of one period.
        validate_window("window", window, 2)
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

        choppiness_index = calculate_per_ticker(
            historical_data,
            ["High", "Low", close_column],
            momentum_model.get_choppiness_index,
            window,
            range_method,
        ).loc[self._start_date : self._end_date]
        return finalize_dataset(
            dataset=choppiness_index,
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
    def get_efficiency_ratio(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        window: int = 10,
        method: Literal["standard", "polarized_fractal"] = "standard",
        smooth_window: int = 5,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate Kaufman's Efficiency Ratio (ER) or Hannula's Polarized Fractal Efficiency (PFE): the net change
        over a window as a share of the path travelled, from 0 (noise) to 1 (a straight trend).

        The Efficiency Ratio (ER) compares the net change of the price over a window with the path the price travelled
        to get there, the sum of the absolute changes of each period. Perry Kaufman introduced it to measure how much
        of the price movement is trend and how much is noise: a price that moves in a straight line has a ratio of 1,
        while a price that ends where it started, however much it moved in between, has a ratio of 0. He uses it to
        adapt the speed of his Adaptive Moving Average to the noise in the market, fast in a clean trend and slow in a
        choppy range.

        The formula for the Efficiency Ratio starts from the net change, the absolute change of the closing price over
        the last n periods:

        - Change = abs(Close - Close(t-n))

        The path is the sum of the absolute one-period changes over the same n periods, which Kaufman calls the
        volatility:

        - Volatility = Sum(abs(Close - Close(t-1)), n)

        The ratio is the share of the path that the net change covers:

        - Efficiency Ratio = Change / Volatility

        The Efficiency Ratio runs from 0, pure noise, to 1, a straight trend, and does not say in which direction the
        price moved. High values mark a trend that trend-following methods can follow, low values a range where they
        are whipsawed. Its level depends on the window: over a longer window the noise adds up while the net change
        does not, so the ratio is lower for the same market.

        The Polarized Fractal Efficiency (PFE) measures how efficiently the price moved, the share of its path that the
        net change covers, with the geometry of the path. Hans
        Hannula drew the price as a line in which each period is one step in time and the price change the step in
        height, and compared the straight-line distance from the first to the last price of the window with the length
        of that line. Unlike the Efficiency Ratio it carries the sign of the move, so it shows the direction of an
        efficient move as well as its efficiency.

        The formula for the Polarized Fractal Efficiency starts from the straight-line distance between the closing
        price now and n periods earlier, n steps apart in time:

        - Distance = sqrt((Close - Close(t-n))^2 + n^2)

        The path is the length of the line through the closing prices over the same n periods, each step one period in
        time:

        - Path = Sum(sqrt((Close - Close(t-1))^2 + 1), n)

        The PFE is that distance as a share of the path, signed by the direction of the move and smoothed with an
        exponential moving average over the last m periods:

        - PFE = EMA(sign(Close - Close(t-n)) * Distance / Path, m)

        The Polarized Fractal Efficiency runs from -1, a straight fall, to 1, a straight rise; values near zero mark a
        market that zigzags without direction. Since time and price steps share one unit, its level depends on the
        price level of the asset, so it is compared over time for the same asset rather than between assets.

        For more information, see the following sources:

        - Efficiency Ratio: Kaufman, P.J. (1995). "Smarter Trading: Improving Performance in Changing Markets."
          McGraw-Hill.
        - Polarized Fractal Efficiency: Hannula, H. (1994). "Polarized Fractal Efficiency." Technical Analysis of
          Stocks & Commodities, 12(1), 38-41.

        Referenced against:
        - TA-Lib, ER (Efficiency Ratio): https://ta-lib.org/functions/er.html

        Also known as:
        - Efficiency Ratio: ER, Kaufman Efficiency Ratio, fractal efficiency
        - Polarized Fractal Efficiency: PFE

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close".
            window (int, optional): The number of periods of the change and the path. Defaults to 10, as Kaufman
                and Hannula use.
            method (str, optional): The measure. Options are: "standard" (Efficiency Ratio), "polarized_fractal"
                (Polarized Fractal Efficiency). Defaults to "standard".
            smooth_window (int, optional): The number of periods of the exponential moving average of the Polarized
                Fractal Efficiency. Only used when method="polarized_fractal". Defaults to 5, as Hannula uses.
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
            pd.Series or pd.DataFrame: Efficiency Ratio values as a decimal between 0 and 1, or Polarized Fractal
            Efficiency values as a decimal between -1 and 1.

        Notes:
        - Kaufman's Adaptive Moving Average is the Kaufman adaptive method of the moving average. n is
          `window` and m `smooth_window`.
        - The Efficiency Ratio agrees with TA-Lib's ER, pandas-ta-classic's er and finta's ER, except on a
          window without any change (flat prices), which has no ratio (NaN) where TA-Lib returns 1.
        - Polarized Fractal Efficiency: a decimal, where Hannula multiplies it by 100. The steps in time and price
          share one unit, so the measure depends on the price level: a price that moves much more than 1 per period
          reads close to the signed Efficiency Ratio, one that moves much less close to 1 in size. The EMA is
          seeded with the simple average of its first values, as every exponential moving average of the Toolkit.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_efficiency_ratio().tail(5)
        ```

        Which returns:

        | Date       |   AAPL |   MSFT |   Benchmark |
        |:-----------|-------:|-------:|------------:|
        | 2025-12-24 | 0.3144 | 0.3229 |      0.1201 |
        | 2025-12-26 | 0.2993 | 0.1717 |      0.0818 |
        | 2025-12-29 | 0.2901 | 0.4207 |      0.2395 |
        | 2025-12-30 | 0.0852 | 0.743  |      0.2464 |
        | 2025-12-31 | 0.2147 | 0.374  |      0.137  |
        """
        self._check_arguments(
            period, close_column, window=window, smooth_window=smooth_window
        )
        check_option("method", method, ("standard", "polarized_fractal"))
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

        efficiency_ratio = calculate_per_ticker(
            historical_data,
            [close_column],
            *(
                (momentum_model.get_polarized_fractal_efficiency, window, smooth_window)
                if method == "polarized_fractal"
                else (momentum_model.get_efficiency_ratio, window)
            ),
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=efficiency_ratio,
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
    def get_vertical_horizontal_filter(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        window: int = 28,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the Vertical Horizontal Filter (VHF): the range of a window as a share of the path travelled,
        which shows whether prices trend or move sideways.

        The Vertical Horizontal Filter of Adam White (1991) tells a trending market from a congested one by dividing
        the range of the closes over the window (the vertical move) by the sum of the absolute changes from period to
        period (the path, horizontal in a range). A high or rising VHF says the price moves in one direction, which
        suits trend-following indicators; a low or falling VHF says it moves back and forth, which suits oscillators.

        The formula for the Vertical Horizontal Filter is as follows:

        - VHF = (Max(Close, n) - Min(Close, n)) / Sum(abs(Close(i) - Close(i - 1)), n)

        Where Max and Min are the highest and the lowest close of the window, 28 periods by default, and the sum runs over
        the absolute changes from one close to the next within it. A window without any change has no VHF. Here $$n$$ is
        the `window`.

        The VHF is the share of the distance travelled that ended up as net range. It can reach 1 only when the price
        moved in one direction all window long, and it falls towards 0 the more the price went back and forth. White
        (1991) used it to choose between indicators: trend-following ones when the VHF is high or rising, oscillators when
        it is low or falling. The level that separates trend from congestion is not universal: a volatile security travels
        a long path even in a trend, so a ticker's own history of the VHF is the reference.

        The VHF uses closes only, so the swings within a period do not count, and it measures the strength of a trend, not
        its direction: a steady decline gives the same VHF as a steady rise. It reacts with a lag, as the range of the
        window includes the old prices until they drop out, and a single jump can lift the range and the VHF for the whole
        window. The Choppiness Index and Kaufman's Efficiency Ratio answer the same question, the first with true ranges,
        the second with the net change instead of the range of the window, and the Average Directional Index measures
        trend strength from the directional movement.

        For more information, see the following sources:

        - White, A. (1991). "Trending or Trading? The Vertical Horizontal Filter." Futures Magazine.

        Referenced against:
        - TA-Lib, VHF: https://ta-lib.org/functions/vhf.html

        Also known as: VHF, vertical horizontal filter.

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close".
            window (int, optional): The number of periods of the range and the path. Defaults to 28.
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
            pd.Series or pd.DataFrame: Vertical Horizontal Filter (VHF) values, a ratio between 0 and 1.

        Notes:
        - The VHF agrees with TA-Lib's VHF and pandas-ta-classic's vhf and starts `window` periods after the
          first price, except on a window without any change (flat prices), which has no VHF (NaN) where TA-Lib
          returns 0.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_vertical_horizontal_filter().tail(5)
        ```

        Which returns:

        | Date       |   AAPL |   MSFT |   Benchmark |
        |:-----------|-------:|-------:|------------:|
        | 2025-12-24 | 0.3606 | 0.2618 |      0.3575 |
        | 2025-12-26 | 0.3614 | 0.2547 |      0.3576 |
        | 2025-12-29 | 0.3942 | 0.1559 |      0.3702 |
        | 2025-12-30 | 0.3891 | 0.1661 |      0.3873 |
        | 2025-12-31 | 0.3884 | 0.1701 |      0.3779 |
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

        vertical_horizontal_filter = calculate_per_ticker(
            historical_data,
            [close_column],
            momentum_model.get_vertical_horizontal_filter,
            window,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=vertical_horizontal_filter,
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
    def get_know_sure_thing(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        roc_windows: list[int] | None = None,
        sma_windows: list[int] | None = None,
        weights: list[int] | None = None,
        signal_window: int = 9,
        moving_average: str = "simple",
        signal_moving_average: str = "simple",
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the Know Sure Thing (KST): a weighted sum of four smoothed rates of change over increasing
        windows, which shows the momentum of the major price cycles.

        The Know Sure Thing is a momentum oscillator developed by Martin Pring that combines
        four smoothed Rate of Change series, each calculated over a progressively longer
        lookback period, into a single weighted sum. Smoothing each Rate of Change with a
        Simple Moving Average before combining them reduces noise, while the increasing
        weights on the longer lookback periods give more influence to the more significant,
        longer-term price cycles. A signal line (a Simple Moving Average of the KST itself)
        is used to spot crossovers, in the same way the MACD line is compared to its signal
        line.

        The formula for the Know Sure Thing is as follows:

        - RCMA_i = SMA(ROC(Close, ROC Window_i), SMA Window_i)
        - KST = sum(i=1..4, RCMA_i * Weight_i)
        - Signal Line = SMA(KST, n_signal)

        Where $$ROC Window_i$$, $$SMA Window_i$$ and $$Weight_i$$ are the i-th rate of change window, smoothing window and
        weight, and $$ROC(x, n)$$ is the rate of change of x over n periods. Pring smooths with Simple Moving Averages;
        another moving average can smooth the Rates of Change and the signal line instead. Here $$n_signal$$ is the
        `signal_window`.

        A KST above zero means the four smoothed rates of change are on balance positive, so the price is rising across
        the cycles it covers, and below zero the opposite. A crossing of the KST above its signal line is the bullish
        crossover that the MACD is read with. The signal line is a smoothing of the KST itself, so it lags the KST, and
        the weights and windows set the KST's scale, so compare it with its own history rather than a fixed level.

        For more information, see the following sources:

        - Pring, M.J. (1992). "Summed Rate of Change (KST)." Technical Analysis of Stocks & Commodities, 10(9),
          365-369.

        Referenced against:
        - TA-Lib, KST: https://ta-lib.org/functions/kst.html
        - TA-Lib, KSTEXT: https://ta-lib.org/functions/kstext.html

        Also known as: KST, KSTEXT, Pring's Know Sure Thing, Summed Rate of Change.

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close".
            roc_windows (list[int] | None, optional): The four lookback periods used for the
                underlying Rate of Change calculations. Defaults to the standard
                [10, 15, 20, 30].
            sma_windows (list[int] | None, optional): The four Simple Moving Average
                smoothing periods applied to each Rate of Change series. Defaults to the
                standard [10, 10, 10, 15].
            weights (list[int] | None, optional): The four weights applied to each smoothed
                Rate of Change series before summing. Defaults to the standard [1, 2, 3, 4].
            signal_window (int, optional): Number of periods for the Simple Moving Average of
                the KST used as the signal line. Defaults to 9.
            moving_average (str, optional): The moving average that smooths each Rate of Change. Options are:
                "simple" (Simple Moving Average), "exponential" (Exponential Moving Average),
                "double_exponential" (Double Exponential Moving Average), "triangular" (Triangular Moving
                Average), "weighted" (Weighted Moving Average), "hull" (Hull Moving Average),
                "kaufman_adaptive" (Kaufman Adaptive Moving Average). Defaults to "simple".
            signal_moving_average (str, optional): The moving average of the signal line. Options are:
                "simple" (Simple Moving Average), "exponential" (Exponential Moving Average),
                "double_exponential" (Double Exponential Moving Average), "triangular" (Triangular Moving
                Average), "weighted" (Weighted Moving Average), "hull" (Hull Moving Average),
                "kaufman_adaptive" (Kaufman Adaptive Moving Average). Defaults to "simple".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the KST and Signal Line.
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
            KST and Signal Line values, weighted sums of Rates of Change as decimals.

        Notes:
        - The windows and weights are `roc_windows`, `sma_windows` and weights; `moving_average` and
          `signal_moving_average` choose the moving averages.
        - The KST and Signal Line are decimals and agree with TA-Lib's KST divided by 100, since TA-Lib's
          KST is in percent. TA-Lib starts the KST on the first signal value.
        - With other moving averages they agree with TA-Lib's KSTEXT with the same `rocmatype` and
          `signalmatype` divided by 100: from the first value for the simple, weighted and triangular
          averages, and after the warm-up for the recursive ones, since TA-Lib starts their recursion
          later (within 0.01% after about 85 periods for exponential averages).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["^GSPC"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_know_sure_thing().xs("^GSPC", level=1, axis="columns").tail(5)
        ```

        Which returns:

        | Date       |    KST |   Signal Line |
        |:-----------|-------:|--------------:|
        | 2025-12-24 | 0.1217 |        0.1297 |
        | 2025-12-26 | 0.1149 |        0.1271 |
        | 2025-12-29 | 0.1085 |        0.1233 |
        | 2025-12-30 | 0.1088 |        0.1192 |
        | 2025-12-31 | 0.1105 |        0.1166 |
        """
        self._check_arguments(period, close_column, signal_window=signal_window)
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

        know_sure_thing = calculate_per_ticker(
            historical_data,
            [close_column],
            momentum_model.get_know_sure_thing,
            roc_windows,
            sma_windows,
            weights,
            signal_window,
            moving_average,
            signal_moving_average,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=know_sure_thing,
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
    def get_coppock_curve(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        long_roc_window: int = 14,
        short_roc_window: int = 11,
        wma_window: int = 10,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the Coppock Curve: a weighted moving average of the sum of a long and a short rate of change,
        which shows long-term buying opportunities after a decline.

        The Coppock Curve is a long-term momentum indicator that Edwin Coppock designed for
        monthly closes of a stock index, to time buying after a bear market (Coppock, 1962,
        "Practical Relative Strength Charting", Trendex Research Group, first presented in
        Barron's). He took the 11 and 14 months from the time an Episcopal bishop told him
        mourning takes, as the time investors need to get over a loss.

        The formula for the Coppock Curve is as follows:

        - Coppock Curve = WMA(ROC(Close, n_{ROC,long}) + ROC(Close, n_{ROC,short}), n_WMA)
        - ROC(Close, n) = Close(t) / Close(t-n) - 1

        Where ROC(Close, n) is the rate of change of the close over n periods, a decimal, and WMA the linearly weighted
        moving average, which weighs the latest period most, so Coppock's windows give WMA10(ROC14 + ROC11). With monthly
        data, the curve averages the 11- and 14-month returns of the last 10 months. Coppock's signal is the curve turning
        up while below zero; Coppock did not use it for sell signals. Here $$n_{ROC,long}$$ is the `long_roc_window`,
        $$n_{ROC,short}$$ the `short_roc_window` and $$n_WMA$$ the `wma_window`.

        The curve is below zero when the index is, on balance, lower than a year or more earlier, which is what a bear
        market looks like on monthly data, and its upturn there means the declines are getting smaller. The signal is rare
        by design: on a monthly index it comes once every few years, after a long decline, and Coppock (1962) meant it for
        long-term investors in a broad stock index, not for trading single stocks.

        Applied to daily data with the same windows, as the default here does, the curve measures returns over two to
        three weeks and turns often, which is a different indicator in all but its formula; for Coppock's reading, the
        monthly period applies. Even on monthly data the curve can turn up below zero during a bear market that continues,
        and because it is built from year-long returns, it lags the low of the market by months. With fewer than about two
        years of monthly prices it has no value. The Know Sure Thing of Pring combines several rates of change in a
        similar way, and the Rate of Change is the building block.

        For more information, see the following source:

        - Coppock, E.S.C. (1962). "Practical Relative Strength Charting." Trendex Research Group.

        Also known as: Coppock Indicator, Coppock Guide.

        Referenced against:
        - TA-Lib, COPPOCK: https://ta-lib.org/functions/coppock.html

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close".
            long_roc_window (int, optional): Number of periods of the longer Rate of Change.
                Defaults to 14.
            short_roc_window (int, optional): Number of periods of the shorter Rate of Change.
                Defaults to 11.
            wma_window (int, optional): Number of periods of the Weighted Moving Average of the
                summed Rates of Change. Defaults to 10.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the Coppock Curve.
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
            pd.Series or pd.DataFrame: Coppock Curve values, weighted sums of Rates of Change as
            decimals.

        Notes:
        - The windows count periods of the chosen period: the curve as Coppock defined it is monthly, the default
          of daily periods applies the same windows to days, as the other technical indicators do.
        - The Rates of Change are decimals, so the curve is a weighted sum of decimal returns (0.30 where charting
          platforms show 30).
        - The curve starts max(`long_roc_window`, `short_roc_window`) + `wma_window` - 1
          periods after the first price: 23 months with the defaults on monthly data, so start
          about two years before the first value you need.
        - The Coppock Curve is a decimal and agrees with TA-Lib's COPPOCK divided by 100, since TA-Lib's
          is in percent.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["^GSPC"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2016-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_coppock_curve(period="monthly").tail(5)
        ```

        Which returns:

        | Date    |   ^GSPC |   Benchmark |
        |:--------|--------:|------------:|
        | 2025-08 |  0.3174 |      0.3475 |
        | 2025-09 |  0.3183 |      0.3481 |
        | 2025-10 |  0.3173 |      0.3469 |
        | 2025-11 |  0.3228 |      0.3521 |
        | 2025-12 |  0.3274 |      0.357  |
        """
        self._check_arguments(
            period,
            close_column,
            long_roc_window=long_roc_window,
            short_roc_window=short_roc_window,
            wma_window=wma_window,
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

        coppock_curve = calculate_per_ticker(
            historical_data,
            [close_column],
            momentum_model.get_coppock_curve,
            long_roc_window,
            short_roc_window,
            wma_window,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=coppock_curve,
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
    def get_fisher_transform(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        window: int = 10,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the Fisher Transform: the prices' position within their range turned into a near-normal
        distribution, which makes the turning points sharper and easier to see.

        The Fisher Transform of Ehlers (2002) turns the position of the median price within its
        recent range into a series that is close to normally distributed. An oscillator of the
        position spends most of its time in the middle and gives vague turning points; the
        transform stretches the values near the edges of the range, so the extremes, and the
        turns after them, become sharp and rare. The trigger is the previous value of the
        transform, and the transform crossing its trigger marks a turn.

        The formula for the Fisher Transform is as follows:

        - Position = (Median Price - Lowest) / (Highest - Lowest)
        - Raw Value = 0.66 * (Position - 0.5) + 0.67 * Value(t-1)
        - Fisher Transform = 0.5 * ln((1 + Value) / (1 - Value)) + 0.5 * Fisher Transform(t-1)

        Where the Median Price is the average of the high and the low, Lowest and Highest are its lowest and highest
        values over the last n periods, and the Position is 0.5 when they are equal. The Value is the Raw Value, or 0.999
        with the sign of the Raw Value when its absolute value is above 0.99, and the Trigger is the Fisher Transform of
        the period before. Value and Fisher Transform start from 0, as in Ehlers' published formula. The transform is
        centred on zero and bounded by $$ln(1999)$$, about -7.6 and 7.6.

        For more information, see the following sources:

        - Ehlers, J.F. (2002). "Using the Fisher Transform." Technical Analysis of Stocks &
          Commodities, 20(11).
        - Ehlers, J.F. (2004). "Cybernetic Analysis for Stocks and Futures." Wiley.

        Referenced against:
        - TA-Lib, FISHER: https://ta-lib.org/functions/fisher.html

        Shares similar logic:
        - pandas-ta-classic, fisher: https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/momentum/fisher.py#L36
        - finta, FISH: https://github.com/peerchemist/finta/blob/1.3/finta/finta.py#L1827

        Also known as: Fisher, Ehlers Fisher Transform, FISHT.

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close", in which case the high and low prices are adjusted
                for dividends in the same way.
            window (int, optional): The number of periods of the range of the median price.
                Defaults to 10.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the Fisher Transform and trigger.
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
            pd.Series or pd.DataFrame: Fisher Transform and Trigger values, centred on zero.

        Notes:
        - The Fisher Transform agrees with TA-Lib's FISHER and starts `window` - 1 periods after the first price,
          the trigger one period later (TA-Lib gives the first trigger the value 0).
        - A window in which the median price did not move gives the neutral position 0.5, as in TA-Lib, so the
          transform decays towards zero.
        - pandas-ta-classic's fisher (9 periods by default) starts one period later and equals it after the
          first values; finta's FISH smooths with exponential averages of 5 and 3 periods instead of
          Ehlers' constants, a different series.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2024-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_fisher_transform().xs("AAPL", level=1, axis="columns").tail(5)
        ```

        Which returns:

        | Date       |   Fisher Transform |   Trigger |
        |:-----------|-------------------:|----------:|
        | 2025-12-24 |            -1.5593 |   -1.9612 |
        | 2025-12-26 |            -1.1485 |   -1.5593 |
        | 2025-12-29 |            -0.8195 |   -1.1485 |
        | 2025-12-30 |            -0.4022 |   -0.8195 |
        | 2025-12-31 |            -0.1073 |   -0.4022 |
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

        fisher_transform = calculate_per_ticker(
            historical_data,
            ["High", "Low"],
            momentum_model.get_fisher_transform,
            window,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=fisher_transform,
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
    def get_inverse_fisher_transform_rsi(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        rsi_window: int = 5,
        wma_window: int = 9,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the Inverse Fisher Transform of the RSI: the smoothed Relative Strength Index squeezed between -1
        and 1, which makes its overbought and oversold signals clearer.

        The inverse Fisher transform (the hyperbolic tangent) of Ehlers (2004) squeezes a series
        into the range from -1 to 1 with most values close to the edges. Applied to a rescaled
        and smoothed short Relative Strength Index, it turns the RSI into a nearly binary signal
        that switches quickly between overbought and oversold. Ehlers buys when it crosses above
        -0.5 and sells when it crosses below 0.5.

        The formula for the Inverse Fisher Transform of the RSI is as follows:

        - Value_1 = 0.1 * (RSI(Close, n_RSI) - 50)
        - Value_2 = WMA(Value_1, n_WMA)
        - IFT RSI = (exp(2 * Value_2) - 1) / (exp(2 * Value_2) + 1)

        Where RSI(Close, n) is Wilder's Relative Strength Index over n periods and WMA the linearly weighted moving
        average, so the IFT RSI equals the hyperbolic tangent of $$Value_2$$. Ehlers uses a 5-period RSI and a 9-period
        weighted moving average, the defaults here. The rescaling turns the RSI's 0 to 100 into -5 to 5 around its
        midpoint of 50, so an RSI of 70 becomes 2 before the smoothing and the transform. Here $$n_RSI$$ is the
        `rsi_window` and $$n_WMA$$ the `wma_window`.

        The transform leaves the middle of the range nearly linear and compresses the ends: a smoothed RSI of 60 already
        gives about 0.76, and one of 70 about 0.96. The output therefore sits close to 1 or -1 most of the time and passes
        quickly through the middle, so crossings of the levels stand out. Ehlers (2004) takes a cross above -0.5 as a buy
        and a cross below 0.5 as a sell, signals given by the move away from an extreme rather than by the extreme itself.

        The compression also hides information: once the RSI is far above 50, a stronger rise barely changes the output,
        so the IFT RSI cannot tell a strong move from an extreme one. In a trend it stays pinned near one edge, and every
        brief dip through 0.5 gives a sell signal against the trend, while in a choppy market the short RSI makes it flip
        between the edges often. The windows matter a great deal: Ehlers' short RSI is far more sensitive than the
        14-period RSI, so the signals are short-term. The Fisher Transform applies the opposite transform to the price,
        stretching the extremes, and the Premier Stochastic Oscillator applies the same transform to a smoothed
        stochastic.

        For more information, see the following sources:

        - Ehlers, J.F. (2004). "The Inverse Fisher Transform." Technical Analysis of Stocks &
          Commodities, 22(5).

        Shares similar logic:
        - finta, IFT_RSI: https://github.com/peerchemist/finta/blob/1.3/finta/finta.py#L714

        Also known as: IFT RSI, IFTRSI, Inverse Fisher RSI.

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close".
            rsi_window (int, optional): The number of periods of the RSI. Defaults to 5.
            wma_window (int, optional): The number of periods of the weighted moving average of
                the rescaled RSI. Defaults to 9.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the IFT RSI.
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
            pd.Series or pd.DataFrame: IFT RSI values, between -1 and 1.

        Notes:
        - The RSI is calculated as in the relative strength index (Wilder's smoothing, seeded with a simple average,
          as TA-Lib's RSI), so the IFT RSI starts `rsi_window` + `wma_window` - 1 periods after the
          first price.
        - finta's `IFT_RSI` returns (Value 2² - 1) / (Value 2² + 1) instead of the hyperbolic tangent, with an
          RSI from an unseeded exponential average; this follows Ehlers' formula.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2024-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_inverse_fisher_transform_rsi().tail(5)
        ```

        Which returns:

        | Date       |    AAPL |   MSFT |   Benchmark |
        |:-----------|--------:|-------:|------------:|
        | 2025-12-24 | -0.8895 | 0.6215 |      0.6121 |
        | 2025-12-26 | -0.8224 | 0.765  |      0.8322 |
        | 2025-12-29 | -0.6882 | 0.8175 |      0.8765 |
        | 2025-12-30 | -0.6065 | 0.8526 |      0.8845 |
        | 2025-12-31 | -0.6548 | 0.6957 |      0.759  |
        """
        self._check_arguments(
            period, close_column, rsi_window=rsi_window, wma_window=wma_window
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

        inverse_fisher_transform_rsi = calculate_per_ticker(
            historical_data,
            [close_column],
            momentum_model.get_inverse_fisher_transform_rsi,
            rsi_window,
            wma_window,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=inverse_fisher_transform_rsi,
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
    def get_kdj_indicator(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        window: int = 9,
        k_window: int = 3,
        d_window: int = 3,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the KDJ indicator: the Stochastic Oscillator's %K and %D with the J line that leads them, to show
        overbought and oversold levels and turning points.

        The KDJ indicator is a stochastic oscillator that smooths the raw stochastic with Wilder's average instead of a
        simple one and adds a third line, J, which extrapolates K away from D. J leaves the 0 to 100 range
        when the momentum is strong, so J above 100 (or below 0) is read as overbought (or
        oversold) before K and D get there, and K crossing D is the trade signal, as with the
        stochastic.

        The formula for the KDJ indicator is as follows:

        - RSV = 100 * (Close - Lowest Low(n)) / (Highest High(n) - Lowest Low(n))
        - K = Wilder MA(RSV, n_K)
        - D = Wilder MA(K, n_D)
        - J = 3 * K - 2 * D

        Where RSV is the raw stochastic value. Wilder's moving average with window k is the following recursion, written
        SMA(RSV, 3, 1) in the formula language of Asian charting platforms: Here $$n$$ is the `window`, $$n_K$$ the
        `k_window` and $$n_D$$ the `d_window`.

        - K(t) = K(t - 1) + (RSV(t) - K(t - 1)) / k

        The KDJ has no single primary source; it extends Lane's stochastic.

        Read J first: a J above 100 or below 0 is overbought or oversold before K and D reach those levels, and a
        crossing of K over D is the signal, as with the stochastic. J is three times K minus two times D, so it moves
        faster than K and D and is the noisier of the three lines. Compare the lines with the 0 to 100 range of the
        stochastic, since J is not bounded by it.

        For more information, see the following sources:

        - Lane, G.C. (1984). "Lane's Stochastics." Technical Analysis of Stocks & Commodities, 2(3).

        Referenced against:
        - TA-Lib, KDJ: https://ta-lib.org/functions/kdj.html

        Shares similar logic:
        - pandas-ta-classic, kdj: https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/momentum/kdj.py#L17

        Also known as: KDJ, KDJ stochastic, random index.

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close", in which case the high and low prices are adjusted
                for dividends in the same way.
            window (int, optional): The number of periods of the high-low range of the RSV.
                Defaults to 9.
            k_window (int, optional): The number of periods of Wilder's average of the RSV that
                gives K. Defaults to 3.
            d_window (int, optional): The number of periods of Wilder's average of K that gives
                D. Defaults to 3.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the K, D and J.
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
            pd.Series or pd.DataFrame: K, D and J values; K and D between 0 and 100, J unbounded.

        Notes:
        - Related measures: the stochastic oscillator.
        - K, D and J agree with TA-Lib's KDJ (with its default RMA averages) and pandas-ta-classic's kdj. Every
          Wilder average is seeded with the simple average of its first values, so K starts `window`
          + `k_window` - 2 periods after the first price and D and J `d_window` - 1 periods later;
          TA-Lib starts K on the first D. Platforms that start K and D at 50 differ in the first few
          dozen periods.
        - A window without a range has no RSV (NaN), where TA-Lib and pandas-ta-classic use 0; the averages
          carry on over it.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2024-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_kdj_indicator().xs("AAPL", level=1, axis="columns").tail(5)
        ```

        Which returns:

        | Date       |       D |       J |       K |
        |:-----------|--------:|--------:|--------:|
        | 2025-12-24 | 34.2194 | 53.5727 | 40.6705 |
        | 2025-12-26 | 37.2801 | 55.6444 | 43.4016 |
        | 2025-12-29 | 42.7139 | 75.3166 | 53.5815 |
        | 2025-12-30 | 47.7783 | 78.1645 | 57.907  |
        | 2025-12-31 | 51.1539 | 71.4073 | 57.905  |
        """
        self._check_arguments(
            period, close_column, window=window, k_window=k_window, d_window=d_window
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

        kdj_indicator = calculate_per_ticker(
            historical_data,
            ["High", "Low", close_column],
            momentum_model.get_kdj_indicator,
            window,
            k_window,
            d_window,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=kdj_indicator,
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
    def get_premier_stochastic_oscillator(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        window: int = 8,
        smooth_window: int = 5,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the Premier Stochastic Oscillator (PSO): the smoothed and normalised Stochastic %K squeezed
        between -1 and 1, which gives clearer overbought and oversold signals.

        The Premier Stochastic Oscillator of Leibfarth (2008) rescales a short stochastic around
        zero, smooths it twice with an exponential average and squeezes the result between -1
        and 1 with the inverse Fisher transform. The smoothing removes the noise of the
        stochastic and the transform keeps the oscillator near its extremes most of the time,
        so a reading that crosses back through 0.9 or -0.9 (or 0.2 and -0.2) stands out.

        The formula for the Premier Stochastic Oscillator is as follows:

        - K = 100 * (Close - Lowest Low(n)) / (Highest High(n) - Lowest Low(n))
        - Normalized Stochastic = 0.1 * (K - 50)
        - Smoothed Stochastic = EMA(EMA(Normalized Stochastic, n_smooth), n_smooth)
        - PSO = (exp(Smoothed Stochastic) - 1) / (exp(Smoothed Stochastic) + 1)

        Where K is the Fast Stochastic %K of the window, the Lowest Low and Highest High the lowest low and highest high
        of the last n periods, EMA the exponential moving average and exp the exponential function, so the PSO is the
        inverse Fisher transform of the smoothed stochastic. Leibfarth uses an 8-period stochastic and a double
        smoothing of 5 periods, the defaults here. With the dividend-adjusted close, the high and the low are adjusted
        by the same factor. Here $$n$$ is the `window` and $$n_smooth$$ the `smooth_window`.

        The rescaling maps the stochastic's 0 to 100 onto -5 to 5 before the transform, so a stochastic near the top of
        its range ends close to 1 and one near the bottom close to -1, while the middle of the range passes through zero
        quickly. The oscillator therefore spends most of its time near the extremes and little in between, and a move away
        from an extreme stands out. In Leibfarth's (2008) use the signals are exits from the extremes: a fall back through
        0.9 (or 0.2) is a sell signal and a rise back through -0.9 (or -0.2) a buy signal.

        The compression near the extremes hides differences: a close at the top of the range and one a little below it
        give almost the same value, so the depth of a move is no longer visible. In a strong trend the stochastic stays
        near one end of its range and the PSO near 1 or -1 for long stretches, and each dip back through 0.9 gives a sell
        signal against the trend. The double smoothing adds a few periods of lag. The Stochastic Oscillator is the
        unsmoothed base, and the Fisher Transform and the Inverse Fisher Transform of the RSI apply related transforms to
        other inputs.

        For more information, see the following sources:

        - Leibfarth, L. (2008). "Premier Stochastic Oscillator." Technical Analysis of Stocks &
          Commodities, 26(8).

        Referenced against:
        - TA-Lib, PSO: https://ta-lib.org/functions/pso.html

        Also known as: PSO, Premier Stochastic.

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close", in which case the high and low prices are adjusted
                for dividends in the same way.
            window (int, optional): The number of periods of the high-low range of %K.
                Defaults to 8.
            smooth_window (int, optional): The number of periods of each of the two EMAs.
                Defaults to 5.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the PSO.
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
            pd.Series or pd.DataFrame: PSO values, between -1 and 1.

        Notes:
        - The PSO agrees with TA-Lib's PSO. Every EMA is seeded with the simple average of its first values and is
          missing before it, so the PSO starts `window` + 2 * `smooth_window` - 3 periods after the
          first price.
        - A window without a range has no %K (NaN), where TA-Lib uses 50; the averages carry on over it.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2024-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_premier_stochastic_oscillator().tail(5)
        ```

        Which returns:

        | Date       |    AAPL |   MSFT |   Benchmark |
        |:-----------|--------:|-------:|------------:|
        | 2025-12-24 | -0.6448 | 0.5466 |      0.5421 |
        | 2025-12-26 | -0.4625 | 0.7272 |      0.7504 |
        | 2025-12-29 | -0.1913 | 0.8145 |      0.8373 |
        | 2025-12-30 |  0.0877 | 0.8577 |      0.8676 |
        | 2025-12-31 |  0.1423 | 0.7679 |      0.8168 |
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

        premier_stochastic_oscillator = calculate_per_ticker(
            historical_data,
            ["High", "Low", close_column],
            momentum_model.get_premier_stochastic_oscillator,
            window,
            smooth_window,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=premier_stochastic_oscillator,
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
    def get_stochastic_momentum_index(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        window: int = 13,
        long_window: int = 25,
        short_window: int = 2,
        signal_window: int = 9,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the Stochastic Momentum Index (SMI): where the close lies relative to the middle of the high-low
        range of a window, smoothed, from -100 to 100.

        The Stochastic Momentum Index of Blau (1993) measures where the close sits relative to
        the midpoint of the high-low range, rather than to its low as the stochastic does, and
        smooths both the distance and the range twice with an exponential average before
        dividing. It runs from -100 (a close on the low) to +100 (a close on the high) around
        zero, is less erratic than the stochastic, and is read with its signal line and the
        levels -40 and 40.

        The formula for the Stochastic Momentum Index is as follows:

        - Distance = Close - (Highest High(n) + Lowest Low(n)) / 2
        - Range = Highest High(n) - Lowest Low(n)
        - SMI = 100 * EMA(EMA(Distance, n_long), n_short) / (0.5 * EMA(EMA(Range, n_long),
          n_short))
        - Signal Line = EMA(SMI, n_signal)

        Where the Highest High and Lowest Low are the highest high and lowest low of the window, EMA the exponential
        moving average and the signal line an exponential average of the SMI over 9 periods by default. Blau uses a
        13-period range, smoothed over 25 and then 2 periods, the defaults here. With the dividend-adjusted close, the
        high and the low are adjusted by the same factor. Here $$n$$ is the `window`, $$n_long$$ the `long_window`,
        $$n_short$$ the `short_window` and $$n_signal$$ the `signal_window`.

        Measured from the midpoint, the distance is positive when the close sits in the upper half of the range and
        negative in the lower half, so the SMI reads directly as a direction: 40 means the smoothed close sits 40% of the
        smoothed half-range above the midpoint. Dividing by half the range, rather than the whole, puts a close on the
        high at 100 and one on the low at -100. Blau (1993, 1995) smooths the numerator and the denominator separately
        before dividing, which avoids the jumps of the stochastic when the range is narrow.

        The double smoothing over 25 and 2 periods makes the SMI slower than the Stochastic Oscillator it replaces, so its
        turns come later and it can miss short swings. Its range depends on the window: the 13-period high and low move
        with every new extreme, and a new high entering the window or an old one dropping out shifts the midpoint without
        any change in the close. In a trend the SMI stays on one side of zero for a long time and its levels then say how
        strong the trend is rather than that it will turn. The Stochastic Oscillator measures the same position from the
        low without smoothing, and the True Strength Index, also by Blau, applies the same double smoothing to the price
        changes.

        For more information, see the following sources:

        - Blau, W. (1993). "Stochastic Momentum." Technical Analysis of Stocks & Commodities, 11(1).
        - Blau, W. (1995). "Momentum, Direction, and Divergence." Wiley.

        Referenced against:
        - TA-Lib, SMI: https://ta-lib.org/functions/smi.html

        Also known as: SMI, Blau's stochastic momentum.

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close", in which case the high and low prices are adjusted
                for dividends in the same way.
            window (int, optional): The number of periods of the high-low range. Defaults to 13.
            long_window (int, optional): The number of periods of the first EMA of the distance
                and the range. Defaults to 25.
            short_window (int, optional): The number of periods of the second EMA. Defaults to 2.
            signal_window (int, optional): The number of periods of the EMA of the SMI that gives
                the signal line. Defaults to 9.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the SMI and signal line.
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
            pd.Series or pd.DataFrame: Stochastic Momentum Index and Signal Line values, between -100 and 100.

        Notes:
        - The SMI and signal line agree with TA-Lib's SMI. Every EMA is seeded with the simple average of its first
          values and is missing before it, so the SMI starts `window` + `long_window` +
          `short_window` - 3 periods after the first price and the signal line `signal_window` - 1
          periods later; TA-Lib starts both on the first signal value.
        - A stretch in which the smoothed range is zero has no SMI (NaN), where TA-Lib returns 0.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2024-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_stochastic_momentum_index().xs("AAPL", level=1, axis="columns").tail(5)
        ```

        Which returns:

        | Date       |   Signal Line |   Stochastic Momentum Index |
        |:-----------|--------------:|----------------------------:|
        | 2025-12-24 |        5.6181 |                     -7.0164 |
        | 2025-12-26 |        3.113  |                     -6.9074 |
        | 2025-12-29 |        1.194  |                     -6.4823 |
        | 2025-12-30 |       -0.3191 |                     -6.3715 |
        | 2025-12-31 |       -1.6769 |                     -7.108  |
        """
        self._check_arguments(
            period,
            close_column,
            window=window,
            long_window=long_window,
            short_window=short_window,
            signal_window=signal_window,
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

        stochastic_momentum_index = calculate_per_ticker(
            historical_data,
            ["High", "Low", close_column],
            momentum_model.get_stochastic_momentum_index,
            window,
            long_window,
            short_window,
            signal_window,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=stochastic_momentum_index,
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
    def get_schaff_trend_cycle(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        short_window: int = 23,
        long_window: int = 50,
        cycle_window: int = 10,
        factor: float = 0.5,
        moving_average: Literal[
            "exponential", "elastic_volume_weighted"
        ] = "exponential",
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the Schaff Trend Cycle (STC): a stochastic of the MACD, applied twice, from 0 to 100, which shows
        the turns of a trend faster than the MACD.

        The Schaff Trend Cycle of Schaff (2002, 2008) applies a smoothed stochastic twice to the
        MACD line: it measures where the MACD sits within its range over the last cycle, smooths
        that, and does the same again. The result moves between 0 and 100 and turns earlier than
        the MACD, as it follows the MACD's cycle rather than its level. A turn up from below 25
        is read as bullish and a turn down from above 75 as bearish.

        The formula for the Schaff Trend Cycle is as follows:

        - MACD = EMA(Close, n_short) - EMA(Close, n_long)
        - Fraction_1 = 100 * (MACD - Min(MACD, n_cycle)) / (Max(MACD, n_cycle) - Min(MACD,
          n_cycle))
        - PF = PF(t-1) + Factor * (Fraction_1 - PF(t-1))
        - Fraction_2 = 100 * (PF - Min(PF, n_cycle)) / (Max(PF, n_cycle) - Min(PF, n_cycle))
        - STC = STC(t-1) + Factor * (Fraction_2 - STC(t-1))

        Where $$n_short$$ is the `short_window`, $$n_long$$ the `long_window` and $$n_cycle$$ the `cycle_window` (23, 50
        and 10 by default, as Schaff uses), PF the smoothed first fraction and Factor the smoothing factor, the `factor`
        (0.5 by default, as Schaff uses). A fraction over a window without a range keeps its previous value and each
        smoothing starts on its first input, as in Schaff (2008).

        A value near 100 means the MACD sits at the top of its range over the cycle, and a value near 0 at the bottom.
        The Schaff Trend Cycle turns before the MACD line does, so a turn in it is read against the level it had come
        from, and a crossover of the MACD is confirmed only once the cycle has turned too. A shorter cycle window makes
        the value swing between its ends more often.

        With Fries' Elastic Volume Weighted Moving Average in place of the EMAs, the MACD is the Elastic Volume
        Weighted MACD and the result the Elastic Volume Weighted Schaff Trend Cycle (EVSTC): the averages move
        towards the price by the share of the window's volume traded in each period, so the cycle turns faster on
        heavy volume and hardly moves on light volume.

        For more information, see the following sources:

        - Schaff, D. (2008). "Releasing the Code to the Schaff Trend Cycle." FX-Strategy.com.
        - Schaff, D. (2002). "Catching Currency Moves with the Schaff Trend Cycle Indicator."
          Chartpoint, July/August 2002.
        - Fries, C.P. (2001). "Elastic Moving Averages." Technical Analysis of Stocks & Commodities, 19(6).

        Referenced against:
        - TA-Lib, STC: https://ta-lib.org/functions/stc.html

        Shares similar logic:
        - pandas-ta-classic, stc: https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/momentum/stc.py#L100
        - ta, STCIndicator: https://github.com/bukosabino/ta/blob/0.11.0/ta/trend.py#L1093
        - finta, STC: https://github.com/peerchemist/finta/blob/1.3/finta/finta.py#L2121
        - finta, EVSTC (elastic volume weighted): https://github.com/peerchemist/finta/blob/1.3/finta/finta.py#L2177

        Also known as: STC, Schaff Trend Cycle indicator, EVSTC, elastic volume weighted Schaff Trend Cycle.

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close".
            short_window (int, optional): The number of periods of the short EMA of the MACD.
                Defaults to 23.
            long_window (int, optional): The number of periods of the long EMA of the MACD.
                Defaults to 50.
            cycle_window (int, optional): The number of periods of the range of each stochastic.
                Defaults to 10.
            factor (float, optional): The smoothing factor of each stochastic. Defaults to 0.5.
            moving_average (str, optional): The moving averages of the MACD. Options are: "exponential" (Exponential
                Moving Average, Schaff's), "elastic_volume_weighted" (Fries' Elastic Volume Weighted Moving Average,
                the EVSTC). Defaults to "exponential".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the STC.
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
            pd.Series or pd.DataFrame: STC values, between 0 and 100.

        Notes:
        - The EMAs of the MACD are seeded with the simple average of their first values with an empty warm-up,
          as in the MACD. TA-Lib's STC starts the short EMA on
          the same period as the long one, so the two differ in the first values (up to 50 points)
          and agree within 0.01 after about 200 periods and within 1e-5 after about 250 at the
          default windows; on the same MACD line the two stochastic stages agree with TA-Lib's.
        - pandas-ta-classic's stc (12 and 26 periods by default) equals it with the same windows after the
          first values, and ta's STCIndicator, which smooths with a 3-period EMA (a factor of 0.5)
          without a seed, within 1e-6 after about 500 periods. finta's STC smooths with 3-period
          simple averages, a different series.
        - The EVSTC takes the eVWMA of the moving average (the volume sum over the window stands in for Fries'
          number of shares outstanding). finta's EVSTC smooths its stochastic with simple averages, as its STC, so
          it differs by design.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2024-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_schaff_trend_cycle().tail(5)
        ```

        Which returns:

        | Date       |   AAPL |    MSFT |   Benchmark |
        |:-----------|-------:|--------:|------------:|
        | 2025-12-24 | 0.0411 | 95.6845 |     18.5194 |
        | 2025-12-26 | 0.0206 | 97.8422 |     35.7456 |
        | 2025-12-29 | 0.0103 | 98.9211 |     60.1545 |
        | 2025-12-30 | 0.0051 | 99.4606 |     80.0773 |
        | 2025-12-31 | 0.0026 | 99.7303 |     87.8871 |
        """
        self._check_arguments(
            period,
            close_column,
            short_window=short_window,
            long_window=long_window,
            cycle_window=cycle_window,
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
        check_option(
            "moving_average", moving_average, ("exponential", "elastic_volume_weighted")
        )

        historical_data = self._historical_data[period]

        # The elastic volume weighted averages take the volume next to the prices.
        schaff_trend_cycle = calculate_per_ticker(
            historical_data,
            [close_column, "Volume"],
            lambda prices, volumes: momentum_model.get_schaff_trend_cycle(
                prices,
                short_window,
                long_window,
                cycle_window,
                factor,
                moving_average,
                volumes if moving_average == "elastic_volume_weighted" else None,
            ),
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=schaff_trend_cycle,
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
    def get_wavetrend_oscillator(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        channel_window: int = 10,
        average_window: int = 21,
        signal_window: int = 4,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the WaveTrend Oscillator: how far the typical price lies from its average in units of its average
        distance, smoothed, to show overbought and oversold levels and turning points.

        The WaveTrend Oscillator of LazyBear (2014) is a Commodity Channel Index built from
        exponential averages: the distance of the typical price from its EMA, divided by 0.015
        times the EMA of that absolute distance, and smoothed with a longer EMA. Its signal line
        is a short simple average. Readings beyond 53 or 60 (or -53 and -60) are read as
        overbought (or oversold), and the oscillator crossing its signal line there as a turn.

        The formula for the WaveTrend Oscillator is as follows:

        - Typical Price = (High + Low + Close) / 3
        - ESA = EMA(Typical Price, n_channel)
        - D = EMA(abs(Typical Price - ESA), n_channel)
        - CI = (Typical Price - ESA) / (0.015 * D)
        - WaveTrend = EMA(CI, n_average)
        - Signal Line = SMA(WaveTrend, n_signal)

        Where High, Low and Close are those of every period, ESA the exponential average of the typical price over the
        channel window, D the exponential average of the absolute distance from it, CI the channel index and the signal
        line a simple average of the WaveTrend, with $$n_channel$$ the `channel_window`, $$n_average$$ the
        `average_window` and $$n_signal$$ the `signal_window`, by default LazyBear's 10, 21 and 4. With the
        dividend-adjusted close, the high and the low are adjusted by the same factor.

        The channel index is a Commodity Channel Index with exponential instead of simple averages, so its scale is the
        same: 100 means the typical price is 1.5 average distances above its average. The WaveTrend smooths it further,
        which keeps its readings well inside that range; the overbought levels of 53 and 60 and the oversold levels of -53
        and -60 are the ones LazyBear's script draws. A crossing of the WaveTrend and its signal line outside those levels
        is the turn the script highlights.

        The oscillator is a published chart script rather than an indicator from a book or article, so its levels come
        from that script and not from tests on a range of markets. Its readings depend on the volatility pattern of the
        ticker, and in a trend it can stay beyond the levels for long stretches. The two exponential smoothings and the
        signal line delay its turns relative to the plain CCI. The Commodity Channel Index is the base, with simple
        averages and mean deviations.

        For more information, see the following sources:

        - LazyBear (2014). "WaveTrend Oscillator [WT]." TradingView published script.

        Referenced against:
        - TA-Lib, WAVETREND: https://ta-lib.org/functions/wavetrend.html

        Shares similar logic:
        - finta, WTO: https://github.com/peerchemist/finta/blob/1.3/finta/finta.py#L1802

        Also known as: WaveTrend, WT, WTO, WT1 and WT2.

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close", in which case the high and low prices are adjusted
                for dividends in the same way.
            channel_window (int, optional): The number of periods of the EMA of the typical
                price and of its distance. Defaults to 10.
            average_window (int, optional): The number of periods of the EMA of the CI.
                Defaults to 21.
            signal_window (int, optional): The number of periods of the SMA that gives the
                signal line. Defaults to 4.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the WaveTrend and signal line.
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
            pd.Series or pd.DataFrame: WaveTrend and Signal Line values.

        Notes:
        - The WaveTrend and signal line agree with TA-Lib's WAVETREND. Every EMA is seeded with the simple average
          of its first values and is missing before it, so the WaveTrend starts 2 * `channel_window`
          + `average_window` - 3 periods after the first price and the signal line `signal_window` -
          1 periods later. finta's WTO uses averages without a seed and equals it after the first
          values.
        - A stretch without any distance from the average has no CI (NaN), where TA-Lib returns 0.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2024-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_wavetrend_oscillator().xs("AAPL", level=1, axis="columns").tail(5)
        ```

        Which returns:

        | Date       |   Signal Line |   WaveTrend |
        |:-----------|--------------:|------------:|
        | 2025-12-24 |      -21.1082 |    -22.4463 |
        | 2025-12-26 |      -22.0717 |    -20.284  |
        | 2025-12-29 |      -21.7469 |    -19.6328 |
        | 2025-12-30 |      -20.6589 |    -20.2723 |
        | 2025-12-31 |      -20.8875 |    -23.3609 |
        """
        self._check_arguments(
            period,
            close_column,
            channel_window=channel_window,
            average_window=average_window,
            signal_window=signal_window,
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

        wavetrend_oscillator = calculate_per_ticker(
            historical_data,
            ["High", "Low", close_column],
            momentum_model.get_wavetrend_oscillator,
            channel_window,
            average_window,
            signal_window,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=wavetrend_oscillator,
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
    def get_derivative_oscillator(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        window: int = 14,
        first_window: int = 5,
        second_window: int = 3,
        signal_window: int = 9,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the Derivative Oscillator: a double-smoothed Relative Strength Index minus its average, which
        shows the momentum of the RSI itself.

        The Derivative Oscillator of Constance Brown (1994) smooths the Relative Strength Index
        twice with an exponential average and subtracts a simple average of the result, the way
        the MACD histogram subtracts the signal line from the MACD. It shows the momentum of the
        smoothed RSI: a crossing of zero marks a turn of the RSI, and the distance from zero how
        far the smoothed RSI has moved from its mean.

        The formula for the Derivative Oscillator is as follows:

        - Double Smoothed RSI = EMA(EMA(RSI(Close, n), n_first), n_second)
        - Derivative Oscillator = Double Smoothed RSI - SMA(Double Smoothed RSI, n_signal)

        Where RSI(Close, n) is Wilder's Relative Strength Index over n periods, EMA the exponential moving average and SMA
        the simple moving average. Brown uses a 14-period RSI, smoothed over 5 and then 3 periods, and a 9-period signal,
        the defaults here. Here $$n$$ is the `window`, $$n_first$$ the `first_window`, $$n_second$$ the `second_window`
        and $$n_signal$$ the `signal_window`.

        The oscillator is on the RSI's scale of points: a value of 3 means the double-smoothed RSI stands 3 points above
        its own recent average. Its sign says whether the smoothed RSI is rising faster than its average, and its zero
        crossings mark the turns of the smoothed RSI that the RSI's own levels show only later. Looking at the change of
        the smoothed RSI rather than at its level sidesteps the RSI staying at an extreme in a strong trend; peaks and
        troughs of the histogram that diverge from the price are read as a fading move.

        Three layers of smoothing remove much of the noise of the RSI but add lag, so the turns it shows come several
        periods after the price turned, and in a sideways market the histogram still crosses zero often. It inherits the
        RSI's dependence on its window, and its values have no fixed range, as they depend on how much the RSI moves for a
        given ticker, so levels compare poorly across tickers. The MACD histogram applies the same construction to moving
        averages of the price, the Stochastic RSI and the Inverse Fisher Transform of the RSI rescale the RSI instead of
        differencing it.

        For more information, see the following sources:

        - Brown, C.M. (1994). "The Derivative Oscillator: A New Approach for an Old Problem." MTA
          Journal, 42.
        - Brown, C.M. (1999). "Technical Analysis for the Trading Professional." McGraw-Hill.

        Referenced against:
        - TA-Lib, DOSC: https://ta-lib.org/functions/dosc.html

        Also known as: DOSC, Brown's Derivative Oscillator.

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close".
            window (int, optional): The number of periods of the RSI. Defaults to 14.
            first_window (int, optional): The number of periods of the first EMA of the RSI.
                Defaults to 5.
            second_window (int, optional): The number of periods of the second EMA. Defaults to 3.
            signal_window (int, optional): The number of periods of the SMA subtracted from the
                smoothed RSI. Defaults to 9.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the Derivative Oscillator.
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
            pd.Series or pd.DataFrame: Derivative Oscillator values, in RSI points around zero.

        Notes:
        - The Derivative Oscillator agrees with TA-Lib's DOSC and starts `window` + `first_window` +
          `second_window` + `signal_window` - 3 periods after the first price.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2024-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_derivative_oscillator().tail(5)
        ```

        Which returns:

        | Date       |    AAPL |   MSFT |   Benchmark |
        |:-----------|--------:|-------:|------------:|
        | 2025-12-24 | -4.319  | 3.3478 |      1.4327 |
        | 2025-12-26 | -2.8918 | 3.7216 |      3.1297 |
        | 2025-12-29 | -1.5792 | 3.6241 |      3.7512 |
        | 2025-12-30 | -0.7486 | 3.2821 |      3.6025 |
        | 2025-12-31 | -0.6816 | 2.1574 |      2.0585 |
        """
        self._check_arguments(
            period,
            close_column,
            window=window,
            first_window=first_window,
            second_window=second_window,
            signal_window=signal_window,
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

        derivative_oscillator = calculate_per_ticker(
            historical_data,
            [close_column],
            momentum_model.get_derivative_oscillator,
            window,
            first_window,
            second_window,
            signal_window,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=derivative_oscillator,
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
    def get_swing_index(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        limit_move: float = 3.0,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate Wilder's Swing Index and Accumulative Swing Index: the strength of each period's move compared
        with the previous period, and its running total, which shows the real direction of the prices.

        The Swing Index of Wilder (1978) weighs the change of the close against the previous
        period's open and close and against the range of the current period, to measure the real
        direction of a period's move. Wilder accumulates it into the Accumulative Swing Index, a
        line that follows the price but filters out the moves that the open, high and low do not
        confirm: a breakout of the ASI through a previous high or low swing point confirms a
        breakout of the price.

        The formula for the Swing Index is as follows:

        - R = A - 0.5 * B + 0.25 * D if A >= max(B, C)
        - R = B - 0.5 * A + 0.25 * D if B >= C
        - R = C + 0.25 * D if C > B
        - N = (Close - Close(t-1)) + 0.5 * (Close - Open) + 0.25 * (Close(t-1) - Open(t-1))
        - Swing Index = 50 * (N / R) * (K / Limit Move)

        Where A and B are the distances from the previous close to the high and to the low, C the distance from the high
        to the low and D the distance between the previous open and close, all in absolute terms, and K is the larger of A
        and B. R takes the first of its three cases that holds, and the Accumulative Swing Index is the running sum of the
        Swing Index since the first period. The limit move is the largest move a futures contract may make in one period.
        A stock has none, so the limit move is a scale in price units: the Swing Index stays within -100 and 100 only for
        moves within it, and only the shape of the ASI, not its level, carries meaning. Here Limit Move is the
        `limit_move`.

        A Swing Index above zero means the period's move was up on balance and below zero that it was down, and its size
        is the strength of that move relative to the limit move. Read the Accumulative Swing Index for the direction of
        the price: a breakout of the ASI through a previous high or low swing point confirms a breakout of the price, as
        Wilder (1978) describes. Because the limit move scales the index, compare the shape of the ASI rather than its
        level, and do not compare values across different limit moves.

        For more information, see the following sources:

        - Wilder, J.W. Jr. (1978). "New Concepts in Technical Trading Systems." Trend Research,
          section VIII "The Swing Index."

        Referenced against:
        - TA-Lib, SI: https://ta-lib.org/functions/si.html
        - TA-Lib, ASI: https://ta-lib.org/functions/asi.html

        Also known as: SI, ASI, Wilder Swing Index, Accumulation Swing Index.

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close", in which case the open, high and low prices are adjusted
                for dividends in the same way.
            limit_move (float, optional): The limit move that scales the index, in price units.
                Defaults to 3.0, TA-Lib's default.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the Swing Index and Accumulative Swing Index.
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
            pd.Series or pd.DataFrame: Swing Index and Accumulative Swing Index values.

        Notes:
        - The Swing Index agrees with TA-Lib's SI. The first period has no previous period and no Swing Index, so
          the Accumulative Swing Index starts on the second period, where it agrees with TA-Lib's ASI,
          which gives the first period 0. The ASI accumulates from the first date of the Toolkit's
          data.
        - A period without any move (R equal to 0) has no Swing Index (NaN), where TA-Lib uses 0; the ASI
          carries on over it. Neither is rounded, where Wilder rounded to whole numbers by hand.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2024-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_swing_index().xs("AAPL", level=1, axis="columns").tail(5)
        ```

        Which returns:

        | Date       |   Accumulative Swing Index |   Swing Index |
        |:-----------|---------------------------:|--------------:|
        | 2025-12-24 |                    3959.09 |       36.229  |
        | 2025-12-26 |                    3955.29 |       -3.8043 |
        | 2025-12-29 |                    3960.88 |        5.5885 |
        | 2025-12-30 |                    3957.58 |       -3.2993 |
        | 2025-12-31 |                    3938.2  |      -19.3803 |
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

        swing_index = calculate_per_ticker(
            historical_data,
            ["Open", "High", "Low", close_column],
            momentum_model.get_swing_index,
            limit_move,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=swing_index,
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
    def get_quantitative_qualitative_estimation(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        window: int = 14,
        smooth_window: int = 5,
        multiplier: float = 4.236,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the Quantitative Qualitative Estimation (QQE): a smoothed Relative Strength Index with a trailing
        stop line a multiple of its own average move away, whose crossings show the turns of a trend.

        The Quantitative Qualitative Estimation smooths the Relative Strength Index with an
        exponential average (the fast line) and trails it with a stop line (the QQE, the slow
        line), placed a multiple of the RSI's own average move away, in the way an Average True
        Range stop trails the price. The stop only moves towards the RSI while the RSI moves
        away from it and jumps to the other side when the RSI crosses it, so the RSI crossing
        the QQE line marks a change of trend. The QQE is a community indicator of the MetaTrader
        platform without a published primary source.

        The formula for the Quantitative Qualitative Estimation is as follows:

        - RSI Moving Average = EMA(RSI(Close, n), n_smooth)
        - Average Move = EMA(EMA(abs(RSI Moving Average - RSI Moving Average(t-1)), 2 * n - 1), 2 * n - 1)
        - Distance = Multiplier * Average Move
        - Long Line = max(QQE(t-1), RSI Moving Average - Distance)
        - Short Line = min(QQE(t-1), RSI Moving Average + Distance)

        Where $$n$$ is the `window` (14 by default), $$n_smooth$$ the `smooth_window` (5 by default) and Multiplier the
        `multiplier` (4.236 by default). QQE is a trailing line: it is the Long Line while the RSI Moving Average stays
        above QQE and the Short Line while it stays below. On the period the RSI Moving Average crosses QQE, QQE
        restarts at $$RSI Moving Average - Distance$$ (crossing upwards) or $$RSI Moving Average + Distance$$ (crossing
        downwards). The EMA over $$2 * n - 1$$ periods has the smoothing constant $$1 / n$$ of Wilder's average.

        The RSI Moving Average above the QQE is an uptrend and below it a downtrend, and the crossing of the two lines
        is the change of trend that the QQE marks. The line trails at a multiple of the average move, so in a steady
        rise or fall of the RSI it stays close to the RSI, while a stretch of little movement lets it sit far from the
        RSI and the crossings come late. Compare the crossings with the price, since the RSI measures the momentum of
        the price rather than its level.

        Also known as: QQE, QQE fast and slow line.

        Referenced against:
        - pandas-ta-classic, qqe: https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/momentum/qqe.py#L71

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close".
            window (int, optional): The number of periods of the RSI. Defaults to 14.
            smooth_window (int, optional): The number of periods of the EMA of the RSI. Defaults
                to 5.
            multiplier (float, optional): The multiple of the average move of the RSI Moving Average
                that sets the distance of the QQE line. Defaults to 4.236.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the QQE and RSI Moving Average.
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
            pd.Series or pd.DataFrame: QQE and RSI Moving Average values, in RSI points.

        Notes:
        - The RSI is calculated as in the relative strength index and every EMA is seeded with the simple average of
          its first values with an empty warm-up, so the RSI Moving Average starts `window` +
          `smooth_window` - 1 periods after the first price and the QQE 2 * (2 * `window` - 1) - 1
          periods later, at the RSI Moving Average minus the distance.
        - The RSI Moving Average and QQE agree with pandas-ta-classic's qqe, except that its line switches sides
          when the RSI Moving Average crosses the band on the other side, which can keep it on the
          old side for a few more periods (3 of 757 days on the test data); this follows the
          original MetaTrader indicator, which switches on the period of the crossing.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2024-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_quantitative_qualitative_estimation().xs("AAPL", level=1, axis="columns").tail(5)
        ```

        Which returns:

        | Date       |     QQE |   RSI Moving Average |
        |:-----------|--------:|---------------------:|
        | 2025-12-24 | 53.9827 |              48.2126 |
        | 2025-12-26 | 53.9827 |              48.5314 |
        | 2025-12-29 | 53.9827 |              49.0098 |
        | 2025-12-30 | 53.9827 |              48.8135 |
        | 2025-12-31 | 53.9827 |              47.7724 |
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

        historical_data = self._historical_data[period]

        quantitative_qualitative_estimation = calculate_per_ticker(
            historical_data,
            [close_column],
            momentum_model.get_quantitative_qualitative_estimation,
            window,
            smooth_window,
            multiplier,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=quantitative_qualitative_estimation,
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
    def get_price_zone_oscillator(
        self,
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
        Calculate the Price Zone Oscillator (PZO): the share of the recent closes that moved up, from -100 to 100,
        which shows overbought and oversold levels and the direction of a trend.

        The Price Zone Oscillator of Khalil and Steckler (2011) counts each close as positive
        when it closed above the previous close and as negative when it closed below, and
        divides the EMA of these signed closes by the EMA of the closes. It is thereby the share
        of the recent price action that went up, on a scale of -100 to 100: above 40 is
        overbought and below -40 oversold in a trendless market, while in a trend Khalil and
        Steckler use the crossings of zero, 15 and -5.

        The formula for the Price Zone Oscillator is as follows:

        - Signed Close = sign(Close(t) - Close(t-1)) * Close(t)
        - PZO = 100 * EMA(Signed Close, n) / EMA(Close, n)

        Where $$Close(t)$$ is the close of the period, sign the sign of its change from the previous close (0 when
        unchanged) and EMA the exponential moving average over the window, 14 periods by default. Both EMAs run over the
        periods with a change, so they start on the same period. Here $$n$$ is the `window`.

        With the signed closes weighted by the close itself, the PZO is close to the difference between the share of
        rising and falling periods in the recent exponential average: 100 when every recent close rose, -100 when every
        one fell and 0 when they balance. A reading of 40 means the rising closes outweighed the falling ones by 40% of
        the average close. Khalil and Steckler (2011) first decide whether the market trends, with the Average Directional
        Index, and then read the levels: in a trend they use the crossings of zero, 15 and -5, without one the overbought
        and oversold levels of 40 and -40.

        The PZO counts the direction of each close and ignores the size of its change: ten small rises and one large fall
        read as strongly positive even if the price ended lower. The level depends on the window, as a short window
        reaches the extremes more easily, and its signals rest on the separate trend filter, without which the trend and
        range rules contradict each other. The Psychological Line counts rising periods in the same spirit without
        weights, and the Relative Strength Index measures the size of the rises and falls instead of their number.

        For more information, see the following sources:

        - Khalil, W. & Steckler, D. (2011). "Entering The Price Zone." Technical Analysis of
          Stocks & Commodities, 29(6), 28-35.

        Shares similar logic:
        - finta, PZO: https://github.com/peerchemist/finta/blob/1.3/finta/finta.py#L1542

        Also known as: PZO.

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close".
            window (int, optional): The number of periods of the EMAs. Defaults to 14.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the PZO.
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
            pd.Series or pd.DataFrame: PZO values, between -100 and 100.

        Notes:
        - Every EMA is seeded with the simple average of its first values and is missing before it, so the PZO
          starts `window` periods after the first price. finta's PZO uses averages without a seed
          and equals it after the first values.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2024-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_price_zone_oscillator().tail(5)
        ```

        Which returns:

        | Date       |    AAPL |    MSFT |   Benchmark |
        |:-----------|--------:|--------:|------------:|
        | 2025-12-24 | 23.8305 | 30.886  |     41.0541 |
        | 2025-12-26 |  7.3734 | 13.3243 |     22.033  |
        | 2025-12-29 | 19.7029 | -1.8518 |      5.6525 |
        | 2025-12-30 |  3.8001 | 11.7892 |     -8.5015 |
        | 2025-12-31 | -9.9432 | -3.071  |    -20.6729 |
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

        price_zone_oscillator = calculate_per_ticker(
            historical_data,
            [close_column],
            momentum_model.get_price_zone_oscillator,
            window,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=price_zone_oscillator,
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
    def get_inertia(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        window: int = 20,
        rvi_window: int = 14,
        std_window: int = 10,
        method: Literal["original", "refined"] = "original",
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate Dorsey's Inertia: the Relative Volatility Index smoothed with a linear regression, which shows the
        direction of a trend, up above 50 and down below it.

        Inertia is a trend indicator by Donald Dorsey: his Relative Volatility Index smoothed with a linear
        regression. Dorsey named it after the inertia of physics, the tendency of a moving body to keep moving: he
        regarded a trend as momentum that persists, and took the direction of volatility, whether the price swings
        more on the way up or on the way down, as the measure of its direction. The linear regression smooths that
        measure with less lag than a moving average, so Inertia follows the trend rather than every swing.

        The formula for the Inertia starts from the volatility of each period, the standard deviation of the closing
        price over the last s periods, which counts as upward volatility when the close rose and as downward
        volatility when it fell:

        - Up = StdDev(Close, s) if Close > Close(t-1)
        - Up = 0 if Close <= Close(t-1)
        - Down = StdDev(Close, s) if Close < Close(t-1)
        - Down = 0 if Close >= Close(t-1)

        The Relative Volatility Index compares the two as the Relative Strength Index compares gains and losses, with
        Wilder's moving averages over the last r periods, exponential moving averages with a smoothing factor of 1 /
        r:

        - RVI = 100 * Wilder MA(Up, r) / (Wilder MA(Up, r) + Wilder MA(Down, r))

        In Dorsey's refined form, the RVI is the average of the RVI of the highs and that of the lows, each built as
        above with the high or the low in place of the close:

        - Refined RVI = (RVI(High) + RVI(Low)) / 2

        The Inertia is the end point of the least-squares line through the last n values of the RVI, or of the refined
        RVI:

        - Inertia = Linear Regression(RVI, n)

        Dorsey uses a 20-period regression of a 14-period RVI with a 10-period standard deviation. Inertia above 50
        marks an uptrend and below 50 a downtrend, so it serves as a filter: long trades when it is above 50, short
        trades when it is below. The refined form uses the whole range of each period instead of the close only.
        Because the regression extrapolates, Inertia can briefly overshoot the 0 to 100 range of the RVI.

        For more information, see the following sources:

        - Dorsey, D. (1995). "Refining the Relative Volatility Index." Technical Analysis of Stocks &
          Commodities, 13(9).
        - Dorsey, D. (1993). "The Relative Volatility Index." Technical Analysis of Stocks & Commodities,
          11(6).

        Referenced against:
        - pandas-ta-classic, inertia: https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/momentum/inertia.py#L61

        Also known as: INERTIA, Dorsey Inertia.

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close".
            window (int, optional): The number of periods of the linear regression. Defaults to 20.
            rvi_window (int, optional): The number of periods of Wilder's smoothing in the RVI.
                Defaults to 14.
            std_window (int, optional): The number of periods of the standard deviation in the RVI.
                Defaults to 10.
            method (str, optional): The Relative Volatility Index it uses. Options are: "original" (the RVI of
                the close), "refined" (the average of the RVI of the highs and of the lows; Dorsey, 1995).
                Defaults to "original".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the Inertia.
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
            pd.Series or pd.DataFrame: Inertia values, around 0 to 100.

        Notes:
        - n, r and s are `window`, `rvi_window` and `std_window`; method="refined" uses the refined RVI.
          The RVI is calculated as in the relative volatility index and the regression as in
          the linear regression.
        - Equals the linear regression of the relative volatility index with the same parameters,
          and pandas-ta-classic's inertia with Wilder's smoothing and `std_window` equal to `rvi_window`. By
          default pandas-ta-classic smooths its RVI with an EMA and takes the standard deviation over
          the RVI window. The linear regression can overshoot the 0 to 100 range of the RVI.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2024-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_inertia().tail(5)
        ```

        Which returns:

        | Date       |    AAPL |    MSFT |   Benchmark |
        |:-----------|--------:|--------:|------------:|
        | 2025-12-24 | 47.9699 | 57.9156 |     67.4073 |
        | 2025-12-26 | 48.2486 | 57.5311 |     66.9018 |
        | 2025-12-29 | 49.2247 | 56.9374 |     65.6764 |
        | 2025-12-30 | 50.4639 | 56.4007 |     62.9555 |
        | 2025-12-31 | 52.0466 | 55.6652 |     59.8904 |
        """
        self._check_arguments(
            period,
            close_column,
            window=window,
            rvi_window=rvi_window,
            std_window=std_window,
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

        inertia = calculate_per_ticker(
            historical_data,
            ["High", "Low", close_column],
            momentum_model.get_inertia,
            window,
            rvi_window,
            std_window,
            method,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=inertia,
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
    def get_bias(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        window: int = 26,
        moving_average: str = "simple",
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the Bias: the distance of the price from its moving average, as a share of that average.

        The Bias, or deviation rate, measures how
        far the close has run from its moving average as a share of that average: a price far above
        its average is read as overbought and likely to return to it, and far below as oversold. What
        counts as far depends on the security and the window, so it is compared with the Bias's own
        history.

        The formula for the Bias is as follows:

        - Bias = Close / MA(Close, n) - 1

        Where Close is the close of the current period and MA(Close, n) its moving average over the last n periods, 26 by
        default, the simple moving average unless another moving average is chosen. The Bias is a decimal: 0.05 is a close
        5% above its average, -0.05 one 5% below. Here $$n$$ is the `window`.

        The Bias answers how stretched the price is from its recent trend, in the unit that compares across price levels,
        a percentage, where the distance in price would not. A Bias near zero says the price follows its average; a large
        positive Bias says it has run ahead of it, and the reading as overbought rests on the expectation that the price
        and its average come back together. They can do so in two ways, though: the price can fall back, or the average
        can catch up while the price holds. In a strong trend the second is common, and the Bias then stays positive for a
        long time without any reversal.

        A volatile security reaches a large Bias far more often than a quiet one, and a long window gives larger readings
        than a short one because the average lags further behind, so a fixed level means little across securities or
        windows; comparing a ticker's Bias with its own history over the same window is the useful check. The choice of
        moving average matters as well: a faster average, such as the exponential or the Hull, stays closer to the price
        and gives smaller readings than the simple one. The Price Distance and the Commodity Channel Index measure related
        distances, the latter in units of the mean deviation rather than as a percentage.

        Also known as: BIAS, deviation rate, BIAS ratio, distance to the moving average.

        Referenced against:
        - pandas-ta-classic, bias: https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/momentum/bias.py#L12

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close".
            window (int, optional): The number of periods of the moving average. Defaults to 26.
            moving_average (str, optional): The moving average. Options are: "simple" (Simple Moving Average),
                "exponential" (Exponential Moving Average), "double_exponential" (Double Exponential Moving
                Average), "triangular" (Triangular Moving Average), "weighted" (Weighted Moving Average),
                "hull" (Hull Moving Average), "kaufman_adaptive" (Kaufman Adaptive Moving Average). Defaults to
                "simple".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the Bias.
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
            pd.Series or pd.DataFrame: Bias values as decimals (0.05 is 5% above the average).

        Notes:
        - Equals pandas-ta-classic's bias, also a decimal; some platforms multiply it by 100.
        - The indicator has no single primary source; it is defined here as in pandas-ta-classic.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2024-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_bias().tail(5)
        ```

        Which returns:

        | Date       |    AAPL |   MSFT |   Benchmark |
        |:-----------|--------:|-------:|------------:|
        | 2025-12-24 | -0.0071 | 0.0105 |      0.0205 |
        | 2025-12-26 | -0.0094 | 0.0102 |      0.0185 |
        | 2025-12-29 | -0.0088 | 0.0089 |      0.0133 |
        | 2025-12-30 | -0.0122 | 0.009  |      0.01   |
        | 2025-12-31 | -0.0166 | 0      |      0.0011 |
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

        bias = calculate_per_ticker(
            historical_data,
            [close_column],
            momentum_model.get_bias,
            window,
            moving_average,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=bias,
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
    def get_brar(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        window: int = 26,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the AR and BR sentiment indicators (BRAR), which show how popular a security is and how willing
        the market is to buy it.

        The AR and BR are sentiment indicators that set how far the prices rose against how far they fell. AR
        (popularity) compares how far the price rose above the open with how far it fell below it
        over the window, and BR (willingness) does the same against the previous close, which also
        counts the gaps between periods. Both are 100 when the upward and downward moves balance, above
        100 when the rises outweigh the falls and below 100 when the falls do.

        The formula for the AR and BR is as follows:

        - AR = 100 * Sum(High - Open, n) / Sum(Open - Low, n)
        - BR = 100 * Sum(Max(High - Close(t-1), 0), n) / Sum(Max(Close(t-1) - Low, 0), n)

        Where High, Low and Open are the period's high, low and open, Close(t-1) the previous close and the sums run over
        the window, 26 periods by default. With the dividend-adjusted close, the open, high and low are adjusted by the
        same factor. A window without any downward move has no AR or BR. Here $$n$$ is the `window`.

        The AR asks how far the price reached above and below where each period opened, so it describes the trading within
        the periods: an AR of 150 means the rises above the open were one and a half times the falls below it. The BR
        measures from the previous close instead, so an overnight gap counts too: a gap up raises the upward distance of
        the period and removes most of its downward one. The two together separate the moves within the periods from those
        between them; a BR well above the AR shows that much of the strength came from gaps.

        As ratios of sums, both become unstable when the downward moves are small, and a quiet window with one or two
        small dips can give a very large value. They are on a scale of 100 for a balance with no upper bound, and how far
        is far depends on the volatility of the security and the window, so a ticker's own history is the reference rather
        than a fixed level. The indicator has no single primary source, which leaves its reading to the user. The
        Psychological Line counts rising periods rather than measuring the size of the moves, and the Ultimate Oscillator
        relates the close to the true low and the true range in a similar spirit.

        Also known as: BRAR, AR and BR, popularity and willingness indicators.

        Referenced against:
        - pandas-ta-classic, brar: https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/momentum/brar.py#L18

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close".
            window (int, optional): The number of periods of the sums. Defaults to 26.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the AR and BR.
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
            pd.Series or pd.DataFrame: AR and BR, 100 for a balance.

        Notes:
        - Equals pandas-ta-classic's brar, on its scale of 100 for a balance. A window without any
          downward move has no AR or BR (missing) where pandas-ta-classic gives an infinite value.
        - The indicator has no single primary source; it is defined here as in pandas-ta-classic.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2024-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_brar().xs("AAPL", level=1, axis="columns").tail(5)
        ```

        Which returns:

        | Date       |       AR |       BR |
        |:-----------|---------:|---------:|
        | 2025-12-24 | 112.898  | 120.363  |
        | 2025-12-26 | 120.492  | 119.908  |
        | 2025-12-29 | 110.988  | 114.995  |
        | 2025-12-30 | 113.905  | 105.452  |
        | 2025-12-31 |  99.0846 |  92.3299 |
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

        brar = calculate_per_ticker(
            historical_data,
            ["Open", "High", "Low", close_column],
            momentum_model.get_brar,
            window,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=brar,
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
    def get_pretty_good_oscillator(
        self,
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
        Calculate Johnson's Pretty Good Oscillator (PGO): how far the close lies from its moving average, in units
        of the Average True Range, which shows breakouts from a range.

        The Pretty Good Oscillator of Mark Johnson measures the distance of the close from its Simple
        Moving Average in units of the average true range, so the distance compares across securities
        and periods of different volatility. Johnson used it for breakouts: a close more than 3 average
        ranges above its average is a long entry, more than 3 below a short entry, and the trade is
        closed when the oscillator returns to zero.

        The formula for the Pretty Good Oscillator is as follows:

        - PGO = (Close - SMA(Close, n)) / EMA(ATR(n), n)

        Where Close is the current close, SMA(Close, n) its simple moving average over n periods, 14 by default, ATR
        Wilder's Average True Range over the same window and the EMA a further exponential average of it, seeded with a
        simple average. With the dividend-adjusted close, the high and the low in the true range are adjusted by the same
        factor. A period without any range has no PGO. Here $$n$$ is the `window`.

        A PGO of 3 means the close stands three average ranges above its average, a move large enough that, in Johnson's
        use, a range has given way to a trend. The scaling by the range makes the number mean the same for a quiet utility
        and a volatile miner, and for one ticker in calm and turbulent years, which a distance in price or in percent does
        not. Between the breakout levels, readings around zero say the price trades near its average.

        As a breakout signal, the PGO is late by design: the price has to travel three ranges before the signal comes, and
        part of the move is gone. In a sideways market with a few sharp spikes it gives entries that reverse quickly, and
        the exit at zero hands back much of the gain when the trend fades slowly. When volatility jumps, the doubly
        smoothed ATR lags, so the first days of a shock look larger than they are. The Volatility-Based Momentum scales
        the change in the close by the same range, the Commodity Channel Index measures the distance from the average in
        mean deviations, and the Keltner Channels draw bands at a multiple of the ATR around an average.

        For more information, see the following sources:

        - Johnson, M. "Pretty Good Oscillator." FM Labs technical analysis library
          (https://www.fmlabs.com/reference/default.htm?url=PGO.htm).

        Referenced against:
        - pandas-ta-classic, pgo: https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/momentum/pgo.py#L14

        Also known as: PGO, Pretty Good Oscillator.

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close".
            window (int, optional): The number of periods of the SMA, the ATR and its EMA. Defaults to 14.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the PGO.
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
            pd.Series or pd.DataFrame: PGO values, in average true ranges.

        Notes:
        - Equals pandas-ta-classic's pgo once Wilder's smoothing of the ATR has forgotten its seed (within
          1e-7 after 200 periods): the Toolkit's ATR includes the High — Low of the first period, as
          StockCharts does. A period without any range has no PGO (missing) where pandas-ta-classic
          gives 0.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2024-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_pretty_good_oscillator().tail(5)
        ```

        Which returns:

        | Date       |    AAPL |   MSFT |   Benchmark |
        |:-----------|--------:|-------:|------------:|
        | 2025-12-24 | -0.2751 | 0.5238 |      1.1828 |
        | 2025-12-26 | -0.284  | 0.466  |      1.1293 |
        | 2025-12-29 | -0.1531 | 0.4401 |      0.7459 |
        | 2025-12-30 | -0.2379 | 0.5319 |      0.5822 |
        | 2025-12-31 | -0.3998 | 0.0483 |     -0.1073 |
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

        pretty_good_oscillator = calculate_per_ticker(
            historical_data,
            ["High", "Low", close_column],
            momentum_model.get_pretty_good_oscillator,
            window,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=pretty_good_oscillator,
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
    def get_psychological_line(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        window: int = 12,
        method: Literal["close", "open"] = "close",
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the Psychological Line (PSL): the share of periods in a window that closed higher, which shows
        whether buyers or sellers have the upper hand.

        The Psychological Line (PSL) is a sentiment indicator: the percentage of the last periods that closed higher.
        It rests on the idea that the mood of a market swings between optimism and pessimism and that neither lasts:
        after many periods up in a row buyers may be exhausted, and after many periods down sellers. By counting only
        whether each period rose, not by how much, it measures how persistent the buying or selling was rather than
        how strong.

        The formula for the Psychological Line starts from a count of the rising periods: a period counts as up when
        its close is above the close of the period before:

        - Up = 1 if Close > Close(t-1)
        - Up = 0 if Close <= Close(t-1)

        The PSL is the share of those up periods among the last n periods, on a scale of 0 to 100:

        - PSL = 100 * Sum(Up, n) / n

        In its open-based form, a period counts as up when it closed above its own open, so the PSL measures how often
        the buyers won within the period rather than from one period to the next:

        - Up = 1 if Close > Open
        - Up = 0 if Close <= Open

        A high PSL means the market rose in most recent periods, which reads as overbought, and a low one as oversold;
        around 50 the rises and falls are in balance. Since it ignores the size of the moves, a few large falls among
        many small rises still give a high PSL, so it is read together with the price trend.

        Referenced against:
        - pandas-ta-classic, psl: https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/momentum/psl.py#L19

        Also known as: PSL, PSY, psychological line, psychological index.

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close".
            window (int, optional): The number of periods counted. Defaults to 12.
            method (str, optional): What counts as an up period. Options are: "close" (a close above the
                previous close), "open" (a close above the period's open). Defaults to "close".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the PSL.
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
            pd.Series or pd.DataFrame: PSL values, between 0 and 100.

        Notes:
        - n is `window`; method="open" gives the open-based form.
        - Equals pandas-ta-classic's psl, also on the scale of 0 to 100.
        - The indicator has no single primary source; it is defined here as in pandas-ta-classic.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2024-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_psychological_line().tail(5)
        ```

        Which returns:

        | Date       |    AAPL |    MSFT |   Benchmark |
        |:-----------|--------:|--------:|------------:|
        | 2025-12-24 | 58.3333 | 58.3333 |     58.3333 |
        | 2025-12-26 | 58.3333 | 50      |     58.3333 |
        | 2025-12-29 | 58.3333 | 50      |     50      |
        | 2025-12-30 | 58.3333 | 50      |     41.6667 |
        | 2025-12-31 | 50      | 50      |     41.6667 |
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

        psychological_line = calculate_per_ticker(
            historical_data,
            ["Open", close_column],
            momentum_model.get_psychological_line,
            window,
            method,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=psychological_line,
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
    def get_volatility_based_momentum(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        window: int = 12,
        atr_window: int = 26,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the Volatility-Based Momentum (VBM): the change of the price over a window in units of the Average
        True Range, which compares momentum across tickers of different volatility.

        Volatility-Based Momentum is the change in the close over a number of periods in units of the
        Average True Range, instead of as a share of the earlier close as in the Rate of Change. A move
        of 3 average ranges is then large for any security, whatever its price or volatility, which
        makes the momentum comparable across securities and over time.

        The formula for the Volatility-Based Momentum is as follows:

        - VBM = (Close(t) - Close(t-n)) / ATR(n_ATR)

        Where $$Close(t)$$ is the current close, Close(t-n) the close n periods earlier, 12 by default, and ATR Wilder's
        Average True Range over its own window, 26 periods by default. With the dividend-adjusted close, the high and the
        low used in the true range are adjusted by the same factor. A window without any range has no value. Here $$n$$ is
        the `window` and $$n_ATR$$ the `atr_window`.

        A VBM of 2 means the price rose by twice its average period range over the momentum window; a VBM of -2 the
        reverse. Dividing by the range rather than the price makes the reading answer how unusual the move was for that
        security: a 5% rise is large for a utility and small for a biotech stock, and the VBM shows that difference where
        the Rate of Change does not. It also makes the readings comparable over time for one ticker as its volatility
        changes.

        The numerator spans the momentum window while the ATR is the size of one period's range, so the VBM grows with the
        window: over 12 periods a trending price easily moves several average ranges. A level is therefore only meaningful
        for one choice of windows. When volatility changes sharply, the ATR adjusts with a lag, so a breakout from a quiet
        period gives an exaggerated VBM until the ATR catches up, and a crash inflates the ATR and then shrinks later
        readings. The Rate of Change measures the same move as a share of the earlier close, and the Momentum indicator in
        price units.

        For more information, see the following sources:

        - Pring, M.J. (1991). "Technical Analysis Explained." 3rd ed. McGraw-Hill (momentum).
        - Wilder, J.W. Jr. (1978). "New Concepts in Technical Trading Systems." Trend Research
          (Average True Range).

        Shares similar logic:
        - finta, VBM: https://github.com/peerchemist/finta/blob/1.3/finta/finta.py#L664

        Also known as: VBM, volatility-based momentum, volatility adjusted momentum.

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close".
            window (int, optional): The number of periods of the price change. Defaults to 12.
            atr_window (int, optional): The number of periods of the Average True Range. Defaults to 26.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the VBM.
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
            pd.Series or pd.DataFrame: VBM values, in average true ranges.

        Notes:
        - finta documents this formula, but its VBM subtracts the earlier close twice
          (Close.diff(n) — Close.shift(n)) and averages the true range with a simple moving average,
          so its values differ.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2024-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_volatility_based_momentum().tail(5)
        ```

        Which returns:

        | Date       |    AAPL |    MSFT |   Benchmark |
        |:-----------|--------:|--------:|------------:|
        | 2025-12-24 | -0.8397 | -0.3403 |      1.236  |
        | 2025-12-26 | -0.7927 | -0.5035 |      1.3433 |
        | 2025-12-29 | -1.0766 |  1.0178 |      0.3387 |
        | 2025-12-30 | -1.0873 |  0.4873 |     -0.0195 |
        | 2025-12-31 | -1.4421 |  0.6285 |      0.3294 |
        """
        self._check_arguments(
            period, close_column, window=window, atr_window=atr_window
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

        volatility_based_momentum = calculate_per_ticker(
            historical_data,
            ["High", "Low", close_column],
            momentum_model.get_volatility_based_momentum,
            window,
            atr_window,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=volatility_based_momentum,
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
    def get_archer_moving_average_trends(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        short_window: int = 8,
        long_window: int = 21,
        lookback: int = 2,
        moving_average: str = "exponential",
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate Archer's Moving Averages Trends (AMAT): whether a fast and a slow moving average both rise (a long
        run) or both fall (a short run), which shows the direction of a trend.

        Archer's Moving Averages Trends (AMAT) reads the trend from the direction of a fast and a slow moving
        average. It flags a long run when the short moving average rose over the last few periods while the long one
        moved (a rising long average confirms the up trend, a falling one marks a potential bottom), and a short run
        when the short average fell while the long one moved (a potential top when the long one still rose). Both
        flags are 0 when the short average is flat or the long one did not move.

        The formula for the Archer's Moving Averages Trends is as follows:

        - Short MA = MA(Close, n_short)
        - Long MA = MA(Close, n_long)
        - Short Change = Short MA - Short MA(t-Lookback)
        - Long Change = Long MA - Long MA(t-Lookback)

        Where MA is the exponential moving average by default. The Long Run is 1 when the Short Change is positive and the
        Long Change is not zero, else 0. The Short Run is 1 when the Short Change is negative and the Long Change is not
        zero, else 0. Here $$n_short$$ is the `short_window`, $$n_long$$ the `long_window` and Lookback the `lookback`.

        The Long Run and the Short Run cannot both be 1, since they need opposite signs of the Short Change, so the pair
        shows the direction of the fast average over the lookback, and both at 0 means the short average is flat or the
        long one did not move. The flags use only the change over the lookback, so a short lookback makes them flip on
        small moves.

        For more information, see the following sources:

        - Archer's TradingView script "Archer Moving Averages Trends", which defines the indicator; there
          is no published primary source.

        Referenced against:
        - pandas-ta-classic, amat: https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/trend/amat.py#L15

        Also known as: AMAT, Archer Moving Averages Trends.

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close".
            short_window (int, optional): The number of periods of the short moving average. Defaults to 8.
            long_window (int, optional): The number of periods of the long moving average. Defaults to 21.
            lookback (int, optional): The number of periods over which the averages rise or fall.
                Defaults to 2.
            moving_average (str, optional): The moving average. Options are: "simple" (Simple Moving Average),
                "exponential" (Exponential Moving Average), "double_exponential" (Double Exponential Moving
                Average), "triangular" (Triangular Moving Average), "weighted" (Weighted Moving Average),
                "hull" (Hull Moving Average), "kaufman_adaptive" (Kaufman Adaptive Moving Average). Defaults to
                "exponential".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the AMAT.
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
            pd.Series or pd.DataFrame: Long Run and Short Run, 1 when the run holds and 0 otherwise.

        Notes:
        - Equals pandas-ta-classic's amat (its `long_run` and `short_run` columns).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2024-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_archer_moving_average_trends().xs("AAPL", level=1, axis="columns").tail(5)
        ```

        Which returns:

        | Date       |   Long Run |   Short Run |
        |:-----------|-----------:|------------:|
        | 2025-12-24 |          0 |           1 |
        | 2025-12-26 |          1 |           0 |
        | 2025-12-29 |          1 |           0 |
        | 2025-12-30 |          0 |           1 |
        | 2025-12-31 |          0 |           1 |
        """
        self._check_arguments(
            period,
            close_column,
            short_window=short_window,
            long_window=long_window,
            lookback=lookback,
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

        archer_moving_average_trends = calculate_per_ticker(
            historical_data,
            [close_column],
            momentum_model.get_archer_moving_average_trends,
            short_window,
            long_window,
            lookback,
            moving_average,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=archer_moving_average_trends,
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
    def get_ttm_trend(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        window: int = 6,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate Carter's TTM Trend: whether the close lies above the average midpoint of the previous bars (1) or
        not (-1), which shows the direction of the trend.

        The TTM Trend of John Carter colours each bar by the short-term trend: up (1) when the close is
        above the average midpoint, $$(High + Low) / 2$$, of the previous six bars, and down (-1) when it is
        not. Carter uses it to stay in a trade while the bars keep their colour and to avoid trading
        against it; two bars of the opposite colour in a row signal that the trend has turned.

        The formula for the TTM Trend is as follows:

        - Average Midpoint = sum(i=1..n, (High(t-i) + Low(t-i)) / 2) / n
        - TTM Trend = 1 if Close > Average Midpoint
        - TTM Trend = -1 if Close <= Average Midpoint

        Where High and Low are the highs and lows of the window, 6 periods by default, before the current period, and
        Close the close of the current period. With the dividend-adjusted close, the high and the low are adjusted by the
        same factor. The current bar is compared with the past only, so the value is known at its close. Here $$n$$ is the
        `window`.

        The TTM Trend is a filter rather than a measure: it has no size, only a direction, and answers whether the latest
        close holds above where the recent bars traded on average. Carter (2005) pairs it with his other setups to trade
        with the short-term trend, and a series of 1s or -1s marks a trend in force while frequent switching marks a
        market without one.

        With a short window the TTM Trend turns on small moves, so in a sideways market it flips back and forth and gives
        many false turns; the two-bars rule in Carter's use reduces them but delays the signal of a real turn. It ignores
        how far the close is above the midpoint, so a close just above it counts as much as a breakout. It describes the
        past few bars only and says nothing about where the price goes next. The Supertrend and the Gann HiLo Activator
        give a similar up or down state with a price level for a stop.

        For more information, see the following sources:

        - Carter, J.F. (2005). "Mastering the Trade: Proven Techniques for Profiting from Intraday
          and Swing Trading Setups." McGraw-Hill.

        Referenced against:
        - pandas-ta-classic, ttm_trend: https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/trend/ttm_trend.py#L12

        Also known as: TTM Trend.

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close".
            window (int, optional): The number of earlier bars of the average midpoint. Defaults to 6.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the TTM Trend.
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
            pd.Series or pd.DataFrame: 1 for an up trend and -1 for a down trend.

        Notes:
        - Equals pandas-ta-classic's `ttm_trend`. It starts `window` periods after the first price.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2024-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_ttm_trend().tail(5)
        ```

        Which returns:

        | Date       |   AAPL |   MSFT |   Benchmark |
        |:-----------|-------:|-------:|------------:|
        | 2025-12-24 |      1 |      1 |           1 |
        | 2025-12-26 |      1 |      1 |           1 |
        | 2025-12-29 |      1 |      1 |           1 |
        | 2025-12-30 |      1 |      1 |           1 |
        | 2025-12-31 |     -1 |     -1 |          -1 |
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

        ttm_trend = calculate_per_ticker(
            historical_data,
            ["High", "Low", close_column],
            momentum_model.get_ttm_trend,
            window,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=ttm_trend,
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
    def get_correlation_trend_indicator(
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
        Calculate the Correlation Trend Indicator (CTI) of a price series: the Pearson correlation of the prices
        over the window with a straight line rising over time.

        The Correlation Trend Indicator of John Ehlers (2020) measures the trend by how closely the prices follow an
        upward-sloping line: +1 when they rise in a straight line, -1 when they fall in one, and around 0 when they
        move sideways or in a cycle. Ehlers reads values above 0 as an uptrend and below 0
        as a downtrend, with the indicator crossing zero as the switch between them. Unlike the
        slope it is bounded and does not depend on the price level, so it compares across
        securities.

        The formula for the Correlation Trend Indicator is as follows:

        - CTI = corr(Close(t-i), n - 1 - i)

        Where the correlation is the Pearson correlation of the closes of the last n periods, 20 by default, with a
        straight line rising over time, i from $$n - 1$$ (the oldest price) to 0 (the latest). A window of flat prices has
        no correlation. Here $$n$$ is the `window`.

        The correlation measures how straight the path was, not how steep: a price that rises by 1% over the window in a
        perfectly straight line scores 1, a price that rises by 30% with large swings scores less. That makes the CTI a
        measure of the quality of a trend, and its square is the share of the variation in the window that the straight
        line explains. Ehlers (2020) chose the correlation because it needs no scaling: it is bounded between -1 and 1 and
        does not depend on the price level or the volatility, so a value means the same for every security.

        A high CTI says the recent path was a straight line, not that it will continue. The window decides what counts as
        a trend: a short window reacts to a few days in a row and a long one only to sustained moves, so a value near zero
        can mean a range, a cycle as long as the window or a turn halfway through it. A single jump in the window makes
        the path look like a step rather than a line and lowers the correlation even in a strong rise. The Vertical
        Horizontal Filter and the Efficiency Ratio measure the directness of the path in other ways, and the Forecast
        Oscillator uses the least-squares line of the same kind for a forecast.

        For more information, see the following sources:

        - Ehlers, J.F. (2020). "Correlation As A Trend Indicator." Technical Analysis of Stocks &
          Commodities, 38(5), 24-27.

        Referenced against:
        - TA-Lib, CTI: https://ta-lib.org/functions/cti.html
        - pandas-ta-classic, cti: https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/momentum/cti.py#L12

        Also known as: CTI, correlation trend, Ehlers correlation trend indicator.

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close".
            window (int, optional): The number of periods, at least 2. Defaults to 20.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the CTI.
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
            Correlation Trend Indicator values between -1 and 1.

        Notes:
        - The CTI agrees with TA-Lib's CTI and pandas-ta-classic's cti (whose default window is 12).
        - A window of flat prices has no correlation and is missing, where TA-Lib gives 0.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_correlation_trend_indicator().tail(5)
        ```

        Which returns:

        | Date       |    AAPL |    MSFT |   Benchmark |
        |:-----------|--------:|--------:|------------:|
        | 2025-12-24 | -0.8202 | -0.2102 |      0.1879 |
        | 2025-12-26 | -0.8697 | -0.1202 |      0.2628 |
        | 2025-12-29 | -0.8843 |  0.0683 |      0.3433 |
        | 2025-12-30 | -0.8571 |  0.1828 |      0.3518 |
        | 2025-12-31 | -0.8485 |  0.3044 |      0.2916 |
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

        correlation_trend_indicator = calculate_per_ticker(
            historical_data,
            [close_column],
            momentum_model.get_correlation_trend_indicator,
            window,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=correlation_trend_indicator,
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
    def get_forecast_oscillator(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        window: int = 5,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the Forecast Oscillator of a price series: how far the price lies from the Time Series Forecast
        made for it one period earlier, as a share of the price.

        The Forecast Oscillator of Tushar Chande measures the error of the linear regression forecast: it
        is positive when the price comes in above the forecast of the previous period and
        negative when below it. A forecast that keeps being too low points to a trend that
        accelerates, and the oscillator crossing zero to a change in the direction of the
        error.

        The formula for the Forecast Oscillator is as follows:

        - Time Series Forecast = b_0 + b_1 * n
        - Forecast Oscillator = (Close - Time Series Forecast) / Close

        Where $$b_0$$ and $$b_1$$ are the intercept and slope of the least-squares line over the n periods up to $$t - 1$$
        (x from 0 to $$n - 1$$), 5 by default, so the Time Series Forecast extends that line to t, and Close is the
        current close. The oscillator is a decimal: 0.01 means the close came in 1% above the forecast. Here $$n$$ is the
        `window`.

        A positive oscillator means the price rose faster than the recent straight-line trend implied, a negative one
        slower or lower. A run of positive values points to a trend that accelerates beyond its line, and a run of
        negative values to one that loses pace or turns. Chande and Kroll (1994) read the oscillator crossing zero as a
        change in the direction of the error, a possible turn in the trend.

        With the default short window, the line fits only a few closes, so the forecast and the oscillator react to every
        swing and turn noisy; a longer window gives a steadier trend line but reacts later. A linear forecast extends any
        recent move, so after a sharp jump it overshoots and the oscillator turns negative even while the price holds its
        gain. The error is relative to the close, which makes it comparable across tickers, but its typical size depends
        on the volatility of the ticker. The Projection Oscillator of Widner projects the highs and lows along
        least-squares lines of their own, and the Correlation Trend Indicator measures how well the prices fit a straight
        line.

        For more information, see the following sources:

        - Chande, T.S. & Kroll, S. (1994). "The New Technical Trader." Wiley.

        Referenced against:
        - TA-Lib, FOSC: https://ta-lib.org/functions/fosc.html
        - Tulip Indicators, fosc: https://tulipindicators.org/fosc

        Shares similar logic:
        - pandas-ta-classic, fosc: https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/momentum/fosc.py#L12
        - pandas-ta-classic, cfo: https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/momentum/cfo.py#L17

        Also known as: FOSC, Chande Forecast Oscillator, CFO.

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close".
            window (int, optional): The number of periods the forecast line is fitted over, at
                least 2. Defaults to 5.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the Forecast Oscillator.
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
            Forecast Oscillator values as decimals.

        Notes:
        - The oscillator agrees with TA-Lib's FOSC and Tulip Indicators' fosc divided by 100: a decimal (0.01 is 1%)
          where they give a percentage.
        - pandas-ta-classic's fosc and cfo compare the price with the forecast of the same period, a line fitted
          through that price, rather than with the forecast made the period before.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_forecast_oscillator().tail(5)
        ```

        Which returns:

        | Date       |    AAPL |    MSFT |   Benchmark |
        |:-----------|--------:|--------:|------------:|
        | 2025-12-24 |  0.0061 | -0.0046 |     -0.0048 |
        | 2025-12-26 |  0.0008 | -0.0019 |     -0.0074 |
        | 2025-12-29 |  0.0008 | -0.0033 |     -0.0094 |
        | 2025-12-30 | -0.0065 | -0.0021 |     -0.0055 |
        | 2025-12-31 | -0.0068 | -0.0081 |     -0.008  |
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

        forecast_oscillator = calculate_per_ticker(
            historical_data,
            [close_column],
            momentum_model.get_forecast_oscillator,
            window,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=forecast_oscillator,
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
    def get_projection_oscillator(
        self,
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
        Calculate the Projection Oscillator of a price series: where the close lies within Widner's Projection
        Bands, 0 on the lower band and 1 on the upper band.

        The Projection Oscillator of Mel Widner (1995) builds on his Projection Bands. Widner projects every high and
        low of the window forward to the latest period along the least-squares slope of the highs and of the lows
        over the window. The upper
        Projection Band is the highest of the projected highs and the lower band the lowest of
        the projected lows, so the bands follow the trend of the window rather than lying flat
        like the highest high and lowest low of the Stochastic Oscillator. The Projection
        Oscillator is the stochastic within those bands.

        The formula for the Projection Oscillator is as follows:

        - Upper Band = max(High(t-i) + i * Slope High)
        - Lower Band = min(Low(t-i) + i * Slope Low)
        - Projection Oscillator = (Close - Lower Band) / (Upper Band - Lower Band)

        Where Slope High and Slope Low are the least-squares slopes of the highs and of the lows over the window of n
        periods, and the max and min run over i from 0 to $$n - 1$$.

        A reading near 1 means the close sits at the top of the trend channel and near 0 at the bottom, and Widner reads
        extreme readings as signals of a turn. The bands tilt with the least-squares slopes of the window, so the same
        close can read differently under a rising or a falling window; compare readings only for the same window.

        For more information, see the following sources:

        - Widner, M. (1995). "Signaling Change with Projection Bands." Technical Analysis of
          Stocks & Commodities, 13(7), 275-281.

        Shares similar logic:
        - pandas-ta-classic, po: https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/momentum/po.py#L12

        Also known as: PO, Projection Oscillator, Projection Bands, Widner.

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close".
            window (int, optional): The number of periods, at least 2. Defaults to 14.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the Projection Oscillator.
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
            Projection Oscillator values as decimals.

        Notes:
        - Widner gives the oscillator from 0 to 100; the Toolkit gives a decimal from 0 to 1.
        - pandas-ta-classic's po is a simpler measure under the same name, the distance of the close from the
          end point of its linear regression in percent, $$100 * (Close - Linear Regression) / Linear Regression$$,
          which follows from the linear regression.
        - With the dividend-adjusted close (the default), the high and low are adjusted by the same factor, so
          the close stays within the high and low of its period.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_projection_oscillator().tail(5)
        ```

        Which returns:

        | Date       |   AAPL |   MSFT |   Benchmark |
        |:-----------|-------:|-------:|------------:|
        | 2025-12-24 | 0.8331 | 0.7613 |      0.9788 |
        | 2025-12-26 | 0.7973 | 0.7345 |      0.9305 |
        | 2025-12-29 | 0.854  | 0.5524 |      0.7633 |
        | 2025-12-30 | 0.7814 | 0.5129 |      0.6374 |
        | 2025-12-31 | 0.6255 | 0.1683 |      0.2356 |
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

        projection_oscillator = calculate_per_ticker(
            historical_data,
            ["High", "Low", close_column],
            momentum_model.get_projection_oscillator,
            window,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=projection_oscillator,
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
    def get_trend_detection_index(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        window: int = 20,
        multiple: int = 2,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate M.H. Pee's Trend Detection Index (TDI) and its Direction Indicator: how strongly the momentum
        keeps one sign over a window, which shows whether the prices trend and in which direction.

        The Trend Detection Index of M.H. Pee (2001) tells a trending market from a consolidating one. It compares
        the net momentum over the window with how much the momentum moved over a longer window:
        when the momentum keeps one sign, its sum outweighs the absolute momentum of the earlier
        periods and the TDI is positive (a trend); when it changes sign, the sum cancels out and
        the TDI is negative (a consolidation). The Direction Indicator, the sum of the momentum,
        says which way the trend goes.

        The formula for the Trend Detection Index is as follows:

        - Momentum = Close(t) - Close(t-n)
        - Direction Indicator = Sum(Momentum, n)
        - TDI = abs(Direction Indicator) - (Sum(abs(Momentum), Multiple * n) - Sum(abs(Momentum), n))

        Where the longer window is a multiple of the window. Pee buys when both the TDI and the Direction Indicator
        are positive, and sells when the TDI is positive and the Direction Indicator negative. A negative TDI says to
        stay out, or to trade the range. Both are in price units, so they compare over time but not across stocks with
        different prices. Here $$n$$ is the `window` and Multiple the `multiple`.

        For more information, see the following sources:

        - Pee, M.H. (2001). "Trend Detection Index." Technical Analysis of Stocks & Commodities,
          19(10).

        Referenced against:
        - TTR (R), TDI: https://github.com/joshuaulrich/TTR/blob/v0.24.4/R/TDI.R#L63

        Also known as: TDI, trend detection index, Pee's trend detection index.

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close".
            window (int, optional): The number of periods of the momentum and of the Direction
                Indicator. Defaults to 20, as in TTR's TDI.
            multiple (int, optional): The longer window of the absolute momentum, as a multiple of
                `window`. Defaults to 2, Pee's own.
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
            pd.Series or pd.DataFrame: The TDI and the Direction Indicator, in price units.

        Notes:
        - Every sum covers momentum values only, so the TDI starts on period
          (`multiple` + 1) * `window` — 1 and the Direction Indicator on period 2 * `window` — 1.
          TTR's TDI sets the first `window` momentum values, which have no earlier price, to 0, so
          both start `window` periods earlier there, with sums that include those zeros; from
          then on the two agree.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_trend_detection_index().xs("AAPL", level=1, axis="columns").tail(5)
        ```

        Which returns:

        | Date       |   Direction Indicator |      TDI |
        |:-----------|----------------------:|---------:|
        | 2025-12-24 |              128.144  | -160.945 |
        | 2025-12-26 |              115.926  | -167.06  |
        | 2025-12-29 |              103.167  | -173.298 |
        | 2025-12-30 |               80.2354 | -196.881 |
        | 2025-12-31 |               48.615  | -233.537 |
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

        trend_detection_index = calculate_per_ticker(
            historical_data,
            [close_column],
            momentum_model.get_trend_detection_index,
            window,
            multiple,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=trend_detection_index,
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
    def get_dv_intermediate_oscillator(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        window: int = 252,
        magnitude_weight: float = 0.8,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate David Varadi's DV Intermediate Oscillator (DVI), from 0 to 1, which shows how stretched the price
        is.

        The DV Intermediate Oscillator (DVI) of David Varadi is a smooth oscillator between 0 and 1 that combines two
        rankings over a window,
        a year of daily prices by default. The magnitude ranks how far the price stands above or below its
        3-period average, smoothed over a short and a long window; the stretch ranks the number
        of up days against down days over a short and a long window. Varadi weights the magnitude
        0.8 and the stretch 0.2.

        The formula for the DV Intermediate Oscillator is as follows:

        - Return = Close / SMA(Close, 3) - 1
        - Magnitude = SMA((SMA(Return, 5) + SMA(Return, 100) / 10) / 2, 5)
        - Stretch = SMA((Sum(Direction, 10) + Sum(Direction, 100) / 10) / 2, 2)
        - DVI = Magnitude Weight * DVI Magnitude + (1 - Magnitude Weight) * DVI Stretch

        Where the Direction is 1 when the close is above the close of the period before and -1 otherwise, and the DVI
        Magnitude and the DVI Stretch are the Percent Ranks of the Magnitude and the Stretch over the window, the share of
        the previous values in the window that are lower than the latest one. A DVI above 0.5 marks a price stretched
        upwards relative to the past year and one below 0.5 a price stretched downwards. Varadi uses it for short-term
        mean reversion: buy below 0.5 and sell above it, preferably in the direction of the longer trend. Here Magnitude
        Weight is the `magnitude_weight`.

        For more information, see the following sources:

        - Varadi, D. (2009). "What is the DVI?" CSS Analytics, December 13, 2009
          (https://cssanalytics.wordpress.com/2009/12/13/what-is-the-dvi/).

        Referenced against:
        - TTR (R), DVI: https://github.com/joshuaulrich/TTR/blob/v0.24.4/R/DVI.R#L50

        Also known as: DVI, DV Intermediate, DV indicator.

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close".
            window (int, optional): The number of previous periods of the Percent Ranks. Defaults to
                252, a year of trading days.
            magnitude_weight (float, optional): The weight of the magnitude in the DVI, between 0 and
                1; the stretch gets the rest. Defaults to 0.8, Varadi's own.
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
            pd.Series or pd.DataFrame: The DVI Magnitude, the DVI Stretch and the DVI, as decimals
            between 0 and 1.

        Notes:
        - Related measures: the percent rank, which uses the same Percent Rank.
        - The Percent Rank lies between 0 (a new low of the window) and 1 (a new high). TTR's DVI
          ranks within a window of `n` values that includes the latest one and counts it, and
          equal values, as lower, so its rank lies between 1/n and 1. Without equal values, TTR's
          magnitude rank with n = `window` + 1 equals (`window` * DVI Magnitude + 1) / (`window` + 1);
          the stretch takes few distinct values, which TTR counts as lower when equal.
        - An unchanged close counts as a down day, as in TTR's DVI.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_dv_intermediate_oscillator().xs("AAPL", level=1, axis="columns").tail(5)
        ```

        Which returns:

        | Date       |    DVI |   DVI Magnitude |   DVI Stretch |
        |:-----------|-------:|----------------:|--------------:|
        | 2025-12-24 | 0.3921 |          0.3175 |        0.6905 |
        | 2025-12-26 | 0.4524 |          0.3929 |        0.6905 |
        | 2025-12-29 | 0.4778 |          0.4246 |        0.6905 |
        | 2025-12-30 | 0.5198 |          0.4802 |        0.6786 |
        | 2025-12-31 | 0.5111 |          0.5079 |        0.5238 |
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

        dv_intermediate_oscillator = calculate_per_ticker(
            historical_data,
            [close_column],
            momentum_model.get_dv_intermediate_oscillator,
            window,
            magnitude_weight,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=dv_intermediate_oscillator,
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
    def get_random_walk_index(
        self,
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
        Calculate Poulos' Random Walk Index (RWI): how much larger the move up (or down) is than a random walk would
        make over the same number of periods, so above 1 a trend.

        The Random Walk Index of E.M. Poulos (1991) compares a move with the one a random walk would make. A random walk
        moves on average by its average range times the square root of the number of periods. The index divides the move
        from a low (high) k periods ago to the current high (low) by that expected move and takes the largest ratio over
        the lookbacks from 2 to the window.

        The formula for the Random Walk Index is as follows:

        - ATR_k = SMA(True Range, k)
        - RWI High = max((High - Low(t-k)) / (ATR_k * sqrt(k)))
        - RWI Low = max((High(t-k) - Low) / (ATR_k * sqrt(k)))

        Where $$ATR_k$$ is the average True Range over the last k periods, and the max runs over k from 2 to the window.

        An RWI High above 1 means the rise over some lookback is larger than a random walk would make over it, an
        uptrend, and an RWI Low above 1 means the same for a fall, a downtrend. When both stay below 1 the prices move
        no further than chance would carry them. Read the two together, since the index is a maximum over the lookbacks
        and a single lookback can set it.

        For more information, see the following sources:

        - Poulos, E.M. (1991). "Of Trends and Random Walks." Technical Analysis of Stocks & Commodities, 9(2),
          49-52.

        Shares similar logic:
        - pandas-ta, rwi: https://github.com/twopirllc/pandas-ta/blob/0.4.71b0/pandas_ta/trend/rwi.py#L12

        Also known as: RWI, Random Walk Index.

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close", in which case the high and low prices are adjusted for dividends in the
                same way.
            window (int, optional): The longest lookback, at least 2. Defaults to 14.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the Random Walk Index.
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
            pd.DataFrame or pd.Series: The RWI High and RWI Low.

        Notes:
        - pandas-ta's rwi uses only the lookback of the window itself and Wilder's ATR, where Poulos takes the
          largest ratio over every lookback from 2 to the window with the average range of that lookback, so the two
          differ by design.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_random_walk_index().xs("AAPL", level=1, axis="columns").tail(5)
        ```

        Which returns:

        | Date       |   RWI High |   RWI Low |
        |:-----------|-----------:|----------:|
        | 2025-12-24 |     1.191  |    0.813  |
        | 2025-12-26 |     1.4315 |    0.6513 |
        | 2025-12-29 |     1.0728 |    0.9637 |
        | 2025-12-30 |     0.9466 |    1.147  |
        | 2025-12-31 |     0.8464 |    1.0923 |
        """
        self._check_arguments(period, close_column, window=window)
        if window < 2:  # noqa: PLR2004
            raise InvalidArgumentError(
                f"window must be at least 2 periods, not {window}. Please pass a window of 2 or more."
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

        random_walk_index = calculate_per_ticker(
            historical_data,
            ["High", "Low", close_column],
            momentum_model.get_random_walk_index,
            window,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=random_walk_index,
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
    def get_elder_impulse(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        window: int = 13,
        short_window: int = 12,
        long_window: int = 26,
        signal_window: int = 9,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate Elder's Impulse System: whether the trend and the momentum both rise (1, a green bar), both fall
        (-1, a red bar) or disagree (0, a blue bar).

        The Impulse System of Elder (2002) combines the slope of an exponential moving average, the inertia of the
        trend, with the slope of the MACD histogram, the push of the bulls or bears. When both rise the impulse is
        up and Elder does not sell short; when both fall it is down and he does not buy; otherwise either side is
        allowed. It is a censorship system: it says which trades not to take rather than when to take one.

        The formula for the Impulse System is as follows:

        - EMA = EMA(Close, n)
        - Histogram = MACD Histogram(Close, n_short, n_long, n_signal)
        - EMA Change = EMA - EMA(t-1)
        - Histogram Change = Histogram - Histogram(t-1)

        Where EMA(Close, n) is the exponential moving average of the close over n periods, 13 by default, and the MACD
        Histogram the MACD line of the 12- and 26-period exponential averages minus its 9-period signal line, the windows
        Elder uses. The Impulse is 1 when both the EMA Change and the Histogram Change are positive, -1 when both are
        negative and 0 otherwise. Here $$n$$ is the `window`, $$n_short$$ the `short_window`, $$n_long$$ the `long_window`
        and $$n_signal$$ the `signal_window`.

        The two parts measure different things. The slope of the exponential average says where the trend points, and the
        slope of the histogram whether the momentum behind it is growing or fading. When both agree the market has inertia
        and push in the same direction, which in Elder's (2002) rules forbids trading against it; a 0 means the two
        disagree and leaves both sides open. Elder applies it on two time frames, with the weekly impulse setting the
        direction and the daily one the timing.

        The Impulse System says which trades not to take; it gives no entry or exit on its own, and treating a 1 as a buy
        signal is a misuse. Both parts compare one period with the one before, so in a sideways market the impulse
        switches often between 1, 0 and -1, and a single noisy close can flip it. It is a state without a size: a barely
        rising average and histogram count as much as a strong move. The Elder Ray Index, from the same author, uses the
        same exponential average to measure the power of buyers and sellers.

        For more information, see the following sources:

        - Elder, A. (2002). "Come Into My Trading Room: A Complete Guide to Trading." John Wiley & Sons.

        Also known as: Elder Impulse System, Impulse System, Elder bars, impulse bars.

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close".
            window (int, optional): The number of periods of the EMA. Defaults to 13, as Elder uses.
            short_window (int, optional): The number of periods of the short EMA of the MACD. Defaults to 12.
            long_window (int, optional): The number of periods of the long EMA of the MACD. Defaults to 26.
            signal_window (int, optional): The number of periods of the MACD signal line. Defaults to 9.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the impulse.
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
            pd.DataFrame or pd.Series: The impulse: 1 (up), -1 (down) or 0 (neutral).

        Notes:
        - The EMAs are seeded with their simple average, as in the MACD, so the
          impulse starts once the MACD signal line has a slope.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_elder_impulse().tail(5)
        ```

        Which returns:

        | Date       |   AAPL |   MSFT |   Benchmark |
        |:-----------|-------:|-------:|------------:|
        | 2025-12-24 |      0 |      1 |           1 |
        | 2025-12-26 |      0 |      1 |           1 |
        | 2025-12-29 |      0 |      0 |           0 |
        | 2025-12-30 |      0 |      0 |           0 |
        | 2025-12-31 |      0 |     -1 |          -1 |
        """
        self._check_arguments(
            period,
            close_column,
            window=window,
            short_window=short_window,
            long_window=long_window,
            signal_window=signal_window,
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

        elder_impulse = calculate_per_ticker(
            historical_data,
            [close_column],
            momentum_model.get_elder_impulse,
            window,
            short_window,
            long_window,
            signal_window,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=elder_impulse,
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
    def get_trend_intensity_index(
        self,
        period: str = "daily",
        close_column: str = "Adj Close",
        window: int = 60,
        deviation_window: int = 30,
        signal_window: int = 9,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate Pee's Trend Intensity Index (TII): the share of the recent deviations from a long moving average
        that were above it, from 0 to 100, which shows how strong a trend is.

        The Trend Intensity Index of Pee (2002) looks at the distance of each close to a long simple moving average over a
        number of periods and divides the sum of the distances above the average by the sum of all distances. Pee reads a
        value above 80 as prices holding well above their average, a strong uptrend, below 20 as a strong downtrend and
        around 50 as no trend. The signal line is an exponential moving average of the index.

        The formula for the Trend Intensity Index is as follows:

        - Deviation = Close - SMA(Close, n)
        - Positive Sum = Sum(max(Deviation, 0), n_deviation)
        - Negative Sum = Sum(max(-Deviation, 0), n_deviation)
        - TII = 100 * Positive Sum / (Positive Sum + Negative Sum)
        - Signal Line = EMA(TII, n_signal)

        Where SMA(Close, n) is the simple moving average of the close over n periods, 60 by default, the deviation window
        the number of recent deviations summed, 30 by default, half the average's window, and the signal line the
        exponential moving average of the index over 9 periods by default. A window whose closes all equal the average has
        no index. Here $$n$$ is the `window`, $$n_deviation$$ the `deviation_window` and $$n_signal$$ the `signal_window`.

        The TII weighs the deviations by their size, so it answers more than how often the price closed above its average:
        a few large moves above the average count for more than many small moves below it. Because the average is long and
        the deviations are summed over half its length, the index changes slowly and describes the trend of a few months
        on daily data rather than of the last days.

        The long average lags, so after a turn the price can stay on the old side of the average for weeks and the TII
        keeps signalling the old trend; it confirms a trend rather than calls a turn. A sharp move far from the average
        dominates the sums for the whole deviation window and then drops out at once, which makes the index jump without
        any change in the latest price. The deviations are in price units, which does not matter for the ratio but does
        mean that a large price move early in the window outweighs later ones after a decline. The Relative Strength Index
        applies the same ratio of gains to total moves to the changes of the close rather than to deviations from an
        average, and the Average Directional Index measures the strength of a trend without its direction.

        For more information, see the following sources:

        - Pee, M.H. (2002). "Trend Intensity Index." Technical Analysis of Stocks & Commodities, 20(6), 52-56.

        Also known as: TII, Trend Intensity Index.

        Args:
            period (str, optional): The time period to consider for historical data. Options are:
                "intraday" (intraday prices), "daily" (daily prices), "weekly" (weekly prices),
                "monthly" (monthly prices), "quarterly" (quarterly prices), "yearly" (yearly prices). Defaults
                to "daily".
            close_column (str, optional): The column name for closing prices in the historical data.
                Defaults to "Adj Close".
            window (int, optional): The number of periods of the moving average. Defaults to 60, as Pee uses.
            deviation_window (int, optional): The number of periods of the deviations. Defaults to 30, half the
                window, as Pee uses.
            signal_window (int, optional): The number of periods of the signal line. Defaults to 9.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the Trend Intensity Index.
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
            pd.DataFrame or pd.Series: The Trend Intensity Index and its Signal Line, between 0 and 100.

        Notes:
        - A window whose closes all equal the average has no index (NaN).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.technicals.get_trend_intensity_index().xs("MSFT", level=1, axis="columns").tail(5)
        ```

        Which returns:

        | Date       |   Signal Line |   Trend Intensity Index |
        |:-----------|--------------:|------------------------:|
        | 2025-12-24 |        2.4588 |                       0 |
        | 2025-12-26 |        1.967  |                       0 |
        | 2025-12-29 |        1.5736 |                       0 |
        | 2025-12-30 |        1.2589 |                       0 |
        | 2025-12-31 |        1.0071 |                       0 |
        """
        self._check_arguments(
            period,
            close_column,
            window=window,
            deviation_window=deviation_window,
            signal_window=signal_window,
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

        trend_intensity_index = calculate_per_ticker(
            historical_data,
            [close_column],
            momentum_model.get_trend_intensity_index,
            window,
            deviation_window,
            signal_window,
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=trend_intensity_index,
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
