"""Cycle Model Tests"""

import numpy as np
import pandas as pd
import pytest

from financetoolkit.technicals.cycle import cycle_model
from financetoolkit.utilities.error_model import InvalidArgumentError


def _cycle_prices() -> pd.Series:
    """A trend with a 20-period cycle and a smaller 7-period one, long enough for TA-Lib's lookback."""
    steps = np.arange(150)
    return pd.Series(
        100
        + 0.05 * steps
        + 3 * np.sin(2 * np.pi * steps / 20)
        + 0.5 * np.sin(2 * np.pi * steps / 7)
    )


def test_dominant_cycle_period_matches_talib():
    result = cycle_model.get_hilbert_dominant_cycle_period(_cycle_prices())

    assert result.iloc[:32].isna().all()
    assert result.iloc[32:].notna().all()
    # TA-Lib's HT_DCPERIOD; the period settles on the 20-period cycle.
    assert result.iloc[32] == pytest.approx(15.646696015449784)
    assert result.iloc[63] == pytest.approx(20.67183970960512)
    assert result.iloc[149] == pytest.approx(20.14381737990937)


def test_dominant_cycle_phase_matches_talib():
    result = cycle_model.get_hilbert_dominant_cycle_phase(_cycle_prices())

    assert result.iloc[:63].isna().all()
    assert result.iloc[63] == pytest.approx(18.673528277207062)
    assert result.iloc[149] == pytest.approx(165.24544650303184)
    assert result.dropna().between(-45, 315).all()


def test_phasor_components_match_talib():
    result = cycle_model.get_hilbert_phasor_components(_cycle_prices())

    assert list(result.columns) == ["In Phase", "Quadrature"]
    assert result.iloc[:32].isna().all().all()
    assert result.iloc[63].tolist() == pytest.approx(
        [1.8167821894897007, 2.9982875924747963]
    )
    assert result.iloc[149].tolist() == pytest.approx(
        [2.3371906315246505, -3.0862515574352436]
    )


def test_sine_wave_matches_talib():
    result = cycle_model.get_hilbert_sine_wave(_cycle_prices())

    assert list(result.columns) == ["Sine", "Lead Sine"]
    assert result.iloc[:63].isna().all().all()
    assert result.iloc[63].tolist() == pytest.approx(
        [0.32017532750058114, 0.896281627523067]
    )
    assert result.iloc[149].tolist() == pytest.approx(
        [0.2546788019409285, -0.5037053234110581]
    )


def test_instantaneous_trendline_matches_talib():
    result = cycle_model.get_hilbert_instantaneous_trendline(_cycle_prices())

    assert result.iloc[:63].isna().all()
    assert result.iloc[63] == pytest.approx(102.64828268146964)
    assert result.iloc[149] == pytest.approx(106.90944004585512)


def test_trend_mode_matches_talib():
    result = cycle_model.get_hilbert_trend_mode(_cycle_prices())

    # TA-Lib shows 0 during its lookback; the Toolkit leaves it empty.
    assert result.iloc[:63].isna().all()
    assert set(result.dropna().unique()) <= {0.0, 1.0}
    # TA-Lib's HT_TRENDMODE marks 52 of the 87 periods after its lookback as a trend.
    assert result.sum() == 52
    assert result.iloc[63] == 1
    assert result.iloc[149] == 1


def test_mesa_adaptive_moving_average_matches_talib():
    result = cycle_model.get_mesa_adaptive_moving_average(_cycle_prices())

    assert list(result.columns) == ["MAMA", "FAMA"]
    assert result.iloc[:32].isna().all().all()
    assert result["MAMA"].iloc[32] == pytest.approx(101.36021601058589)
    assert result.iloc[63].tolist() == pytest.approx(
        [102.99907871875766, 101.58197440707546]
    )
    assert result.iloc[149].tolist() == pytest.approx(
        [108.23342860292428, 106.45374060662009]
    )


def test_cycle_indicators_skip_missing_prices():
    prices = _cycle_prices()
    shifted = pd.concat([pd.Series([np.nan] * 5), prices], ignore_index=True)

    # Leading missing prices are left out, so the lookback counts from the first price, as
    # in TA-Lib.
    result = cycle_model.get_hilbert_dominant_cycle_period(shifted)
    expected = cycle_model.get_hilbert_dominant_cycle_period(prices)

    assert result.iloc[:37].isna().all()
    np.testing.assert_allclose(result.iloc[5:].to_numpy(), expected.to_numpy())

    # A series shorter than the lookback has no values.
    assert cycle_model.get_hilbert_trend_mode(prices.iloc[:40]).isna().all()
    assert (
        cycle_model.get_mesa_adaptive_moving_average(prices.iloc[:10])
        .isna()
        .all()
        .all()
    )


def test_swiss_army_knife_filters_match_talib():
    prices = _cycle_prices()

    # TA-Lib's SWAK_HP, SWAK_2PHP, SWAK_BP, SWAK_BUTTER and SWAK_GAUSS with a period of 20.
    expected = {
        "high_pass": [
            0.0,
            1.1809263632508717,
            -0.5002414658646386,
            -0.3983532283224965,
        ],
        "two_pole_high_pass": [
            0.0,
            0.8951209149289664,
            -0.6737373023236648,
            -0.7581624209599329,
        ],
        "band_pass": [0.0, 0.04168023215374073, 0.2327054799461198, 0.955742658385626],
        "butterworth": [
            100.0,
            100.04994903007196,
            102.39005265321173,
            109.26126235675781,
        ],
        "gaussian": [100.0, 100.19979612028784, 102.38746533742817, 109.30433044093685],
    }
    for filter_type, values in expected.items():
        result = cycle_model.get_swiss_army_knife_filter(prices, 20, filter_type)

        assert result.notna().all()
        assert result.iloc[[0, 1, 9, 149]].tolist() == pytest.approx(values)


def test_swiss_army_knife_filter_rejects_invalid_input():
    with pytest.raises(InvalidArgumentError, match="method must be one of"):
        cycle_model.get_swiss_army_knife_filter(_cycle_prices(), method="band_stop")
    with pytest.raises(ValueError, match="at least 5"):
        cycle_model.get_swiss_army_knife_filter(_cycle_prices(), window=4)
    with pytest.raises(ValueError, match="delta"):
        cycle_model.get_swiss_army_knife_filter(_cycle_prices(), delta=0.6)


def test_super_smoother_filter_matches_pandas_ta():
    prices = _cycle_prices()

    # pandas-ta-classic's ssf with three poles.
    three_poles = cycle_model.get_super_smoother_filter(prices, 10, 3)
    assert three_poles.iloc[[0, 1, 2, 63, 149]].tolist() == pytest.approx(
        [
            100.0,
            101.36796672435885,
            102.35081971296832,
            103.86503313418095,
            109.75173990544826,
        ]
    )

    # pandas-ta-classic's two-pole ssf applied to the average of the last two prices, Ehlers' 2013 form.
    two_poles = cycle_model.get_super_smoother_filter(prices, 10, 2)
    assert two_poles.iloc[[0, 1, 2, 63, 149]].tolist() == pytest.approx(
        [
            100.0,
            101.36796672435885,
            102.05495695336685,
            103.75969956047857,
            109.72074394230435,
        ]
    )

    with pytest.raises(ValueError, match="poles"):
        cycle_model.get_super_smoother_filter(prices, poles=4)


def test_even_better_sinewave_matches_pandas_ta():
    prices = _cycle_prices()
    # Flat before the 12th price, where pandas-ta-classic starts the filters.
    flat_start = prices.copy()
    flat_start.iloc[:11] = flat_start.iloc[0]

    result = cycle_model.get_even_better_sinewave(flat_start, 40, 10)

    assert result.iloc[:40].isna().all()
    assert result.iloc[[40, 63, 149]].tolist() == pytest.approx(
        [-0.7954201926449976, 0.94033245344123, 0.9850251715493064]
    )
    # From the first price the start differs, which fades.
    assert cycle_model.get_even_better_sinewave(prices).iloc[149] == pytest.approx(
        0.9850251715478667
    )


def test_detrended_synthetic_price_matches_pandas_ta_averages():
    result = cycle_model.get_detrended_synthetic_price(_cycle_prices(), 20)

    # pandas-ta-classic's ema(5) - ema(10).
    assert result.iloc[:9].isna().all()
    assert result.iloc[[9, 63, 149]].tolist() == pytest.approx(
        [0.09451196293056796, 0.9161444969996069, 0.4869817943215651]
    )


def test_mesa_sine_wave_matches_pandas_ta():
    result = cycle_model.get_mesa_sine_wave(_cycle_prices(), 5)

    assert list(result.columns) == ["Sine", "Lead Sine"]
    # The first full window ends on the 5th price, a price before pandas-ta-classic and Tulip start.
    assert result.iloc[:4].isna().all().all()
    assert result.iloc[4].notna().all()
    assert result.iloc[9].tolist() == pytest.approx(
        [-0.9816143074765472, -0.5591369676674672]
    )
    assert result.iloc[63].tolist() == pytest.approx(
        [0.7123444103506107, 0.007434764441586148]
    )
    assert result.dropna().abs().le(1).all().all()


def test_center_of_gravity_oscillator_matches_talib():
    result = cycle_model.get_center_of_gravity_oscillator(_cycle_prices(), 10)

    assert list(result.columns) == ["Center of Gravity", "Trigger"]
    assert result["Center of Gravity"].iloc[:9].isna().all()
    # TA-Lib's CG.
    assert result["Center of Gravity"].iloc[[9, 63, 149]].tolist() == pytest.approx(
        [-5.486768506497331, -5.443123592362679, -5.487616625075256]
    )
    assert result["Trigger"].iloc[64] == result["Center of Gravity"].iloc[63]

    # Flat prices balance in the middle of the window.
    flat = cycle_model.get_center_of_gravity_oscillator(pd.Series([10.0] * 12), 10)
    assert flat["Center of Gravity"].iloc[-1] == pytest.approx(-5.5)


def test_laguerre_relative_strength_index_matches_pandas_ta():
    result = cycle_model.get_laguerre_relative_strength_index(_cycle_prices(), 0.5)

    # pandas-ta-classic's lrsi divided by 100.
    assert np.isnan(result.iloc[0])
    assert result.iloc[[1, 2, 63, 149]].tolist() == pytest.approx(
        [0.7142857142857132, 0.8000000000000026, 1.0, 0.84145775443844]
    )

    # Without damping the elements are the last four prices; once they are equal the value
    # before is kept, as in Ehlers' listing.
    prices = pd.Series([10.0, 11.0, 12.0, 11.0, 12.0, 12.0, 12.0, 12.0])
    held = cycle_model.get_laguerre_relative_strength_index(prices, gamma=0)
    assert held.iloc[4] == pytest.approx(2 / 3)
    assert held.iloc[5:7].tolist() == pytest.approx([0.5, 1.0])
    assert held.iloc[7] == held.iloc[6]

    # Flat prices never move the elements apart, so there is no value to keep.
    assert (
        cycle_model.get_laguerre_relative_strength_index(pd.Series([5.0] * 6))
        .isna()
        .all()
    )


def _long_cycle_prices() -> pd.Series:
    """A trend with cycles of 7, 20 and 63 periods, long enough for the Reflex to forget its start."""
    steps = np.arange(400)
    return pd.Series(
        100
        + 0.05 * steps
        + 3 * np.sin(2 * np.pi * steps / 20)
        + 0.5 * np.sin(2 * np.pi * steps / 7)
        + 2 * np.sin(2 * np.pi * steps / 63)
    )


def test_reflex_matches_pandas_ta():
    result = cycle_model.get_reflex_oscillator(_long_cycle_prices())

    assert result.iloc[:20].isna().all()
    # pandas-ta's reflex(length=20, smooth=20, pi=180, sqrt2=√2·π/180), Ehlers' coefficients in degrees; the
    # two start the SuperSmoother differently, which fades.
    assert result.iloc[350] == pytest.approx(0.5092565863966325, abs=1e-4)
    assert result.iloc[399] == pytest.approx(-1.3332919698152357, abs=1e-4)


def test_trendflex_sums_every_lag_of_the_window():
    prices = _long_cycle_prices()
    result = cycle_model.get_reflex_oscillator(prices, 20, "trendflex")

    filtered = cycle_model.get_super_smoother_filter(prices, 10)
    total = sum(filtered - filtered.shift(k) for k in range(1, 21)) / 20
    mean_square = 0.0
    for t in range(20, 400):
        mean_square = 0.04 * total.iloc[t] ** 2 + 0.96 * mean_square
    assert result.iloc[399] == pytest.approx(total.iloc[399] / np.sqrt(mean_square))


def test_reflex_rejects_an_unknown_method():
    with pytest.raises(InvalidArgumentError):
        cycle_model.get_reflex_oscillator(_long_cycle_prices(), 20, "cycle")


def test_cyber_cycle_by_hand():
    prices = _long_cycle_prices()
    result = cycle_model.get_cyber_cycle(prices)
    price = prices.to_numpy()

    assert list(result.columns) == ["Cyber Cycle", "Trigger"]
    assert result["Cyber Cycle"].iloc[:2].isna().all()
    assert result["Cyber Cycle"].iloc[2] == pytest.approx(
        (price[2] - 2 * price[1] + price[0]) / 4
    )
    smooth = (prices + 2 * prices.shift(1) + 2 * prices.shift(2) + prices.shift(3)) / 6
    expected = (
        (1 - 0.035) ** 2 * (smooth[7] - 2 * smooth[6] + smooth[5])
        + 2 * 0.93 * result["Cyber Cycle"].iloc[6]
        - 0.93**2 * result["Cyber Cycle"].iloc[5]
    )
    assert result["Cyber Cycle"].iloc[7] == pytest.approx(expected)
    assert result["Trigger"].iloc[7] == result["Cyber Cycle"].iloc[6]


def test_decycler_and_roofing_filter():
    prices = _long_cycle_prices()

    # The decycler is the price minus the one-pole high-pass filter, and keeps a constant price.
    decycler = cycle_model.get_swiss_army_knife_filter(prices, 60, "decycler")
    high_pass = cycle_model.get_swiss_army_knife_filter(prices, 60, "high_pass")
    assert (decycler + high_pass - prices).abs().max() < 1e-9
    flat = cycle_model.get_swiss_army_knife_filter(
        pd.Series(50.0, index=range(100)), 60, "decycler"
    )
    assert flat.sub(50).abs().max() < 1e-9

    # The two-pole high-pass filter of the roofing filter removes a straight trend completely.
    trend = pd.Series(100 + 0.5 * np.arange(300))
    roofing = cycle_model.get_swiss_army_knife_filter(
        trend, 48, "roofing", smooth_window=10
    )
    assert roofing.iloc[-50:].abs().max() < 1e-6
    # And keeps a 20-period cycle, which lies between 10 and 48 periods.
    cycle = pd.Series(np.sin(2 * np.pi * np.arange(300) / 20))
    kept = cycle_model.get_swiss_army_knife_filter(
        cycle, 48, "roofing", smooth_window=10
    )
    assert kept.iloc[-40:].abs().max() > 0.5


def test_super_smoother_two_poles_match_talib_up_to_the_root_two_rounding():
    result = cycle_model.get_super_smoother_filter(_cycle_prices(), 10, 2)

    # TA-Lib's SSF, which writes Ehlers' 1.414 for the square root of two; the exact root gives a
    # gap of about 4e-6 relative after the start has settled.
    assert result.iloc[[63, 149]].tolist() == pytest.approx(
        [103.75938583808883, 109.72085381176358], rel=1e-5
    )


def test_cycle_indicators_match_talib_on_the_aapl_close():
    dataset = pd.read_pickle("tests/datasets/historical_dataset.pickle")
    close = dataset[("Close", "AAPL")].astype(float)
    close.index = close.index.to_timestamp()

    # TA-Lib's HT_DCPERIOD, HT_DCPHASE, MAMA and FAMA and HT_TRENDMODE on the same 757 closes.
    period = cycle_model.get_hilbert_dominant_cycle_period(close)
    assert period.iloc[[32, 200, 756]].tolist() == pytest.approx(
        [15.646696015449784, 22.607775748112292, 19.20270157138335]
    )
    phase = cycle_model.get_hilbert_dominant_cycle_phase(close)
    assert phase.iloc[[63, 400, 756]].tolist() == pytest.approx(
        [29.637809965383273, 215.88206248392459, 3.9770144601352513]
    )
    mama = cycle_model.get_mesa_adaptive_moving_average(close)
    assert mama["MAMA"].iloc[[100, 756]].tolist() == pytest.approx(
        [78.78249485770469, 131.93844799156403]
    )
    assert mama["FAMA"].iloc[756] == pytest.approx(138.43433147082945)
    trend_mode = cycle_model.get_hilbert_trend_mode(close)
    assert trend_mode.iloc[63:].sum() == 618
    assert trend_mode.iloc[63:].notna().sum() == 694


def test_dominant_cycle_period_finds_a_sine_wave_period_as_talib_does():
    steps = np.arange(500)
    sine = pd.Series(100 + 0.02 * steps + 3 * np.sin(2 * np.pi * steps / 20))

    # TA-Lib's HT_DCPERIOD on the last bar of a 20-period sine wave (20.15) and the period
    # the Toolkit measures there.
    result = cycle_model.get_hilbert_dominant_cycle_period(sine)
    assert result.iloc[499] == pytest.approx(20.15008633748719)
