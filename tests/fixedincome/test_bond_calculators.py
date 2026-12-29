"""Bond and Rate Calculator Tests, on fixed Treasury prices and curves"""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from financetoolkit.cache.cache_controller import clear_active_cache
from financetoolkit.economics.sources import treasury_model
from financetoolkit.fixedincome import fixedincome_controller, helpers
from financetoolkit.fixedincome.bonds import bond_model, bonds_controller
from financetoolkit.fixedincome.curves import yieldcurve_model
from financetoolkit.fixedincome.markets import bond_data_model
from financetoolkit.fixedincome.sources import treasurydirect_model
from financetoolkit.utilities.error_model import InvalidArgumentError

PRICE_DATE = date(2026, 11, 5)

# A FedInvest day: a bill, notes and bonds around the auctioned maturities, a TIPS and an FRN.
PRICES = pd.DataFrame(
    [
        ("912797VW4", "Bill", 0.0, "2026-11-10", 99.957556),
        ("912797WN3", "Bill", 0.0, "2027-01-05", 99.3367),
        ("91282CRU7", "Note", 0.04625, "2028-10-31", 100.3125),
        ("91282CLR0", "Note", 0.04125, "2029-10-31", 98.875),
        ("91282CRT0", "Note", 0.0475, "2031-10-31", 100.6875),
        ("91282CRV5", "Note", 0.04875, "2033-10-31", 101.0625),
        ("91282CPZ8", "Note", 0.04125, "2036-02-15", 94.90625),
        ("91282CRF0", "Note", 0.04625, "2036-08-15", 98.4375),
        ("912810FT0", "Bond", 0.045, "2036-02-15", 98.875),
        ("912810RU4", "Bond", 0.02875, "2046-11-15", 70.03125),
        ("912810UW6", "Bond", 0.05125, "2056-08-15", 98.125),
        ("91282CLY5", "TIPS", 0.01625, "2029-10-15", 101.28125),
        ("91282CMH1", "FRN", 0.00205, "2027-01-31", 100.03125),
    ],
    columns=["CUSIP", "Security Type", "Coupon", "Maturity", "Price"],
).assign(Maturity=lambda prices: pd.to_datetime(prices["Maturity"]))

# A Treasury par curve, as the yield curve of the price date gives it.
PAR_CURVE = pd.Series(
    {
        "1M": 0.039,
        "3M": 0.0395,
        "6M": 0.0405,
        "1Y": 0.042,
        "2Y": 0.0445,
        "3Y": 0.0452,
        "5Y": 0.046,
        "7Y": 0.047,
        "10Y": 0.0484,
        "20Y": 0.0527,
        "30Y": 0.0525,
    }
)

BENCHMARKS = [
    "91282CRU7",
    "91282CLR0",
    "91282CRT0",
    "91282CRV5",
    "91282CRF0",
    "912810RU4",
    "912810UW6",
]


@pytest.fixture
def fixedincome(monkeypatch):
    clear_active_cache()
    monkeypatch.setattr(
        treasurydirect_model,
        "get_treasury_prices",
        lambda price_date: (PRICES.copy(), PRICE_DATE),
    )
    monkeypatch.setattr(
        fixedincome_controller.FixedIncome,
        "_latest_yield_curve",
        lambda self, country, date=None: PAR_CURVE,
    )
    yield fixedincome_controller.FixedIncome(rounding=None)
    clear_active_cache()


def spot_curve(fixedincome):
    """The zero-coupon curve the bond calculators discount with, compounded twice a year."""
    zero_curve = fixedincome._latest_zero_curve("United States")
    return 2 * ((1 + zero_curve) ** 0.5 - 1)


def test_treasury_cusip():
    assert helpers.treasury_cusip("912810FT0") == "912810FT0"
    assert helpers.treasury_cusip("US912810FT08") == "912810FT0"
    assert helpers.treasury_cusip("US037833ET32") is None
    assert helpers.treasury_cusip("037833ET3") is None


def test_maturity_label():
    assert helpers.maturity_label(0.25) == "3M"
    assert helpers.maturity_label(1.5 / 12) == "1.5M"
    assert helpers.maturity_label(2) == "2Y"
    assert helpers.maturity_label(10.0) == "10Y"


def test_benchmark_treasuries_without_arguments(fixedincome):
    statistics = fixedincome.collect_bond_statistics()

    # The note (up to 10 years) or bond maturing closest to 2, 3, 5, 7, 10, 20 and 30 years.
    assert statistics.index.tolist() == BENCHMARKS
    assert set(statistics["Issuer"]) == {"United States Treasury"}
    assert set(statistics["Price Date"]) == {"2026-11-05"}

    bond = statistics.loc["91282CRF0"]
    years = bond_data_model.get_years_to_maturity(PRICE_DATE, date(2036, 8, 15))
    yield_to_maturity, duration = bond_data_model.get_bond_analytics(
        0.04625, years, 98.4375
    )
    assert bond["Years to Maturity"] == pytest.approx(years)
    assert bond["Yield to Maturity"] == pytest.approx(yield_to_maturity)
    assert bond["Modified Duration"] == pytest.approx(duration)
    assert bond["Accrued Interest"] == pytest.approx(
        bond_model.get_accrued_interest(100, 0.04625, years, 2)
    )
    assert bond["Current Yield"] == pytest.approx(4.625 / 98.4375)
    assert bond["Convexity"] == pytest.approx(
        bond_model.get_convexity(100, 0.04625, years, yield_to_maturity, 2)
    )

    curve = spot_curve(fixedincome)
    assert bond["Present Value"] == pytest.approx(
        bond_model.get_bond_price_from_curve(100, 0.04625, years, curve, 2)
    )
    assert bond["Z-Spread"] == pytest.approx(
        bond_model.get_z_spread(100, 0.04625, years, 98.4375, curve, 2)
    )


def test_every_bond_calculator_works_without_arguments(fixedincome):
    for method, column in [
        ("get_present_value", "Present Value"),
        ("get_duration", "Modified Duration"),
        ("get_convexity", "Convexity"),
        ("get_yield_to_maturity", "Yield to Maturity"),
        ("get_z_spread", "Z-Spread"),
        ("get_taylor_price_change", "Price Change"),
        ("get_key_rate_duration", "10Y"),
    ]:
        result = getattr(fixedincome, method)()
        assert result.index.tolist() == BENCHMARKS, method
        assert result[column].notna().all(), method
        assert result.columns[:6].tolist() == bonds_controller.BOND_COLUMNS


def test_maturity_range_selects_every_fixed_coupon_treasury(fixedincome):
    result = fixedincome.get_yield_to_maturity(
        maturity_start="2026-11-01", maturity_end="2030-01-01"
    )

    # The TIPS and the FRN are left out unless asked for by CUSIP.
    assert result.index.tolist() == [
        "912797VW4",
        "912797WN3",
        "91282CRU7",
        "91282CLR0",
    ]
    assert result.loc["912797VW4", "Yield to Maturity"] == pytest.approx(
        bond_data_model.get_bill_analytics(5, 99.957556)[0]
    )


def test_bill_measures_follow_the_bond_equivalent_yield(fixedincome):
    statistics = fixedincome.collect_bond_statistics(
        maturity_start="2026-11-01", maturity_end="2027-02-01"
    )
    bill = statistics.loc["912797WN3"]
    years = 61 / 365

    # Up to half a year the bond-equivalent yield is simple interest, so the modified
    # duration is t / (1 + y t), not the t / (1 + y / 2) of a semi-annual bond.
    assert bill["Macaulay's Duration"] == pytest.approx(years)
    assert bill["Modified Duration"] == pytest.approx(
        years / (1 + bill["Yield to Maturity"] * years)
    )
    assert bill["Modified Duration"] == pytest.approx(
        fixedincome.get_treasury_securities(bonds="912797WN3").loc[
            "912797WN3", "Modified Duration"
        ]
    )
    assert fixedincome.get_duration(bonds="912797WN3", method="modified").loc[
        "912797WN3", "Modified Duration"
    ] == pytest.approx(bill["Modified Duration"])

    # The Taylor price change uses the same duration and convexity.
    price_change = fixedincome.get_taylor_price_change(
        bonds="912797WN3", yield_change=0.01
    ).loc["912797WN3", "Price Change"]
    assert price_change == pytest.approx(
        -bill["Modified Duration"] * 0.01 + 0.5 * bill["Convexity"] * 0.01**2
    )


def test_bonds_by_cusip_and_isin(fixedincome):
    result = fixedincome.collect_bond_statistics(
        bonds="US912810FT08, 91282CLY5, 91282CMH1"
    )

    # The FRN is left out; the TIPS has a real yield but no measures on the nominal curve.
    assert result.index.tolist() == ["91282CLY5", "912810FT0"]
    assert np.isnan(result.loc["91282CLY5", "Z-Spread"])
    assert np.isnan(result.loc["91282CLY5", "Present Value"])
    assert result.loc["91282CLY5", "Yield to Maturity"] > 0

    key_rates = fixedincome.get_key_rate_duration(bonds="91282CLY5")
    assert key_rates.loc["91282CLY5", "10Y"] != key_rates.loc["91282CLY5", "10Y"]


def test_duration_types(fixedincome):
    bond = PRICES.set_index("CUSIP").loc["91282CPZ8"]
    years = bond_data_model.get_years_to_maturity(PRICE_DATE, date(2036, 2, 15))
    yield_to_maturity = bond_model.get_yield_to_maturity(
        100, bond["Coupon"], years, bond["Price"], 2
    )
    for duration_type, function in [
        ("macaulay", bond_model.get_macaulays_duration),
        ("effective", bond_model.get_effective_duration),
        ("dollar", bond_model.get_dollar_duration),
    ]:
        result = fixedincome.get_duration(duration_type, bonds="91282CPZ8")
        assert result.iloc[0, -1] == pytest.approx(
            function(100, bond["Coupon"], years, yield_to_maturity, 2), rel=1e-4
        )

    with pytest.raises(InvalidArgumentError, match="method must be one of"):
        fixedincome.get_duration("average")


def test_key_rate_durations_add_up_to_the_curve_duration(fixedincome):
    key_rates = fixedincome.get_key_rate_duration(bonds="91282CRF0")

    assert key_rates.columns[6:].tolist() == PAR_CURVE.index.tolist()
    # Summed over every maturity of the curve, the key rate durations are the duration of
    # a parallel shift of the curve.
    curve = spot_curve(fixedincome)
    years = bond_data_model.get_years_to_maturity(PRICE_DATE, date(2036, 8, 15))
    up = bond_model.get_bond_price_from_curve(
        100, 0.04625, years, curve + 0.0001, 2, clean=False
    )
    down = bond_model.get_bond_price_from_curve(
        100, 0.04625, years, curve - 0.0001, 2, clean=False
    )
    base = bond_model.get_bond_price_from_curve(
        100, 0.04625, years, curve, 2, clean=False
    )
    assert key_rates.iloc[0, 6:].sum() == pytest.approx(
        -(up - down) / (2 * base * 0.0001), rel=1e-4
    )

    chosen = fixedincome.get_key_rate_duration(
        key_rate_maturity="5Y, 10", bonds="91282CRF0"
    )
    assert chosen.columns[6:].tolist() == ["5Y", "10Y"]
    assert chosen.loc["91282CRF0", "10Y"] == pytest.approx(
        key_rates.loc["91282CRF0", "10Y"]
    )


def test_taylor_price_change(fixedincome):
    fall = fixedincome.get_taylor_price_change(yield_change=-0.01)
    rise = fixedincome.get_taylor_price_change(yield_change=0.01)

    # Convexity makes a fall in yields raise the price more than a rise lowers it.
    assert (fall["Price Change"] > -rise["Price Change"]).all()


def test_bond_equivalent_yield(fixedincome):
    bills = fixedincome.get_bond_equivalent_yield()

    assert bills.index.tolist() == ["912797VW4", "912797WN3"]
    assert bills.loc["912797WN3", "Days to Maturity"] == 61
    discount_yield = (100 - 99.3367) / 100 * 360 / 61
    assert bills.loc["912797WN3", "Discount Yield"] == pytest.approx(discount_yield)
    assert bills.loc["912797WN3", "Bond-Equivalent Yield"] == pytest.approx(
        bond_model.get_bond_equivalent_yield(discount_yield, 61)
    )

    one = fixedincome.get_bond_equivalent_yield(bonds="US912797VW43")
    assert one.index.tolist() == ["912797VW4"]


def test_corporate_bonds_by_issuer(fixedincome, monkeypatch):
    universe = pd.DataFrame(
        {
            "Issuer": ["APPLE INC"],
            "CUSIP": ["037833ET3"],
            "Coupon": [0.04],
            "Maturity": ["2033-05-10"],
            "Rule 144A": [False],
            "Price": [98.0],
            "Yield to Maturity": [0.0436],
            "Modified Duration": [5.4],
            "G-Spread": [0.0004],
            "Price Date": ["2026-11-05"],
            "Funds": ["LQD"],
        },
        index=pd.Index(["US037833ET32"], name="ISIN"),
    )
    requested = {}

    def get_bond_universe(self, **kwargs):
        requested.update(kwargs)
        return universe

    monkeypatch.setattr(
        fixedincome_controller.FixedIncome, "get_bond_universe", get_bond_universe
    )

    result = fixedincome.get_z_spread(issuer="Apple")

    assert requested["issuer"] == "Apple"
    assert result.index.tolist() == ["US037833ET32"]
    assert result.loc["US037833ET32", "Security Type"] == "Corporate"
    # A corporate bond counts its days on the 30/360 Bond Basis.
    years = bond_data_model.get_years_to_maturity(
        PRICE_DATE, date(2033, 5, 10), day_count="30/360"
    )
    assert result.loc["US037833ET32", "Z-Spread"] == pytest.approx(
        bond_model.get_z_spread(100, 0.04, years, 98.0, spot_curve(fixedincome), 2)
    )
    # The accrued interest is QuantLib's on Thirty360(BondBasis): 175 of 360 days of 4%.
    statistics = fixedincome.collect_bond_statistics(issuer="Apple")
    assert statistics.loc["US037833ET32", "Accrued Interest"] == pytest.approx(
        1.9444444444, abs=1e-9
    )

    # Treasuries and corporate bonds together, by identifier.
    mixed = fixedincome.get_yield_to_maturity(bonds="US037833ET32,912810FT0")
    assert requested["bonds"] == ["US037833ET32"]
    assert mixed.index.tolist() == ["US037833ET32", "912810FT0"]


def test_forward_rate(fixedincome):
    forward_rates = fixedincome.get_forward_rate(
        near_maturity=[1, 2], far_maturity="5Y, 10"
    )
    zero_curve = fixedincome._latest_zero_curve("United States")

    assert forward_rates.columns.tolist() == [5, 10]
    rate = yieldcurve_model.get_forward_rate(zero_curve[2], zero_curve[5], 2, 5)
    assert forward_rates.loc[2, 5] == pytest.approx(rate)

    # Without arguments: 1 to 5 years against 5 to 10 years.
    default = fixedincome.get_forward_rate()
    assert default.shape == (5, 6)
    assert np.isnan(default.loc[5, 5])


def test_par_yield_returns_the_par_curve(fixedincome):
    par_yields = fixedincome.get_par_yield(years_to_maturity=[2, 5, 10])

    # The zero-coupon curve is bootstrapped from the par curve, so at its maturities the
    # par yields come back.
    assert par_yields.tolist() == pytest.approx(
        PAR_CURVE[["2Y", "5Y", "10Y"]].tolist(), abs=1e-5
    )
    assert len(fixedincome.get_par_yield()) == 30


def test_yield_curve_spread(fixedincome):
    spreads = fixedincome.get_yield_curve_spread()

    assert spreads.index.tolist() == ["5Y", "10Y", "30Y"]
    assert spreads.columns.tolist() == ["3M", "2Y"]
    assert spreads.loc["10Y", "2Y"] == pytest.approx(0.0484 - 0.0445)
    assert spreads.loc["30Y", "3M"] == pytest.approx(0.0525 - 0.0395)

    between = fixedincome.get_yield_curve_spread(long_maturity=15, short_maturity="1Y")
    assert between.loc["15Y", "1Y"] == pytest.approx((0.0484 + 0.0527) / 2 - 0.042)


def test_breakeven_inflation_rate(fixedincome, monkeypatch):
    days = pd.period_range("2026-11-04", "2026-11-06", freq="D")
    curves = {
        "nominal": pd.DataFrame(
            {"5 Yr": [0.045, 0.046, 0.047], "10 Yr": [0.048, 0.0484, 0.049]},
            index=days,
        ),
        "real": pd.DataFrame(
            {"5 YR": [0.023, 0.0233, 0.024], "10 YR": [0.026, 0.026, 0.027]},
            index=days,
        ),
    }
    monkeypatch.setattr(
        treasury_model,
        "get_yield_curve",
        lambda kind, start_date, end_date: curves[kind],
    )

    rates = fixedincome.get_breakeven_inflation_rate(date="2026-11-05")

    # The Treasury serves the whole month: the day after the date is not used.
    assert set(rates["Date"]) == {"2026-11-05"}
    assert rates.loc["10 Year", "Breakeven Inflation Rate"] == pytest.approx(0.0224)
    assert rates.loc["5 Year", "Nominal Yield"] == pytest.approx(0.046)
    assert np.isnan(rates.loc["30 Year", "Breakeven Inflation Rate"])


def test_taylor_price_change_from_an_earlier_day(fixedincome, monkeypatch):
    earlier_day = date(2026, 10, 28)
    # A day before: every price a point lower, and the newest 2-year note not issued yet.
    earlier_prices = PRICES[PRICES["CUSIP"] != "91282CRU7"].assign(
        Price=lambda prices: prices["Price"] - 1
    )
    monkeypatch.setattr(
        treasurydirect_model,
        "get_treasury_prices",
        lambda price_date: (
            (earlier_prices.copy(), earlier_day)
            if price_date == "2026-10-28"
            else (PRICES.copy(), PRICE_DATE)
        ),
    )

    changes = fixedincome.get_taylor_price_change(
        from_date="2026-10-28", date="2026-11-05"
    )

    # The benchmarks of the earlier day: the newest 2-year note was not issued yet.
    assert "91282CRU7" not in changes.index
    assert set(changes["From Date"]) == {"2026-10-28"}
    assert set(changes["Price Date"]) == {"2026-11-05"}

    bond = changes.loc["91282CRF0"]
    years = bond_data_model.get_years_to_maturity(earlier_day, date(2036, 8, 15))
    earlier_yield, _ = bond_data_model.get_bond_analytics(0.04625, years, 97.4375)
    later_yield, _ = bond_data_model.get_bond_analytics(
        0.04625,
        bond_data_model.get_years_to_maturity(PRICE_DATE, date(2036, 8, 15)),
        98.4375,
    )
    assert bond["Yield Change"] == pytest.approx(later_yield - earlier_yield)
    # The Taylor estimate starts from the earlier day's yield, duration and convexity.
    assert bond["Price Change"] == pytest.approx(
        bond_model.get_taylor_price_change(
            100, 0.04625, years, earlier_yield, 2, later_yield - earlier_yield
        )
    )
    assert bond["Realised Price Change"] == pytest.approx(98.4375 / 97.4375 - 1)
    # A one-point rise in price is a fall in yield, which the estimate gets close to.
    assert (changes["Yield Change"] < 0).all()
    assert changes["Price Change"].to_numpy() == pytest.approx(
        changes["Realised Price Change"].to_numpy(), abs=0.002
    )

    # A yield change of your own or the bonds' own, not both; and the earlier day first.
    with pytest.raises(InvalidArgumentError):
        fixedincome.get_taylor_price_change(yield_change=0.01, from_date="2026-10-28")
    with pytest.raises(InvalidArgumentError):
        fixedincome.get_taylor_price_change(from_date="2026-11-05", date="2026-10-28")


def test_bucketed_delta(fixedincome, recorder):
    deltas = fixedincome.get_bucketed_delta()

    assert deltas.index.tolist() == BENCHMARKS
    assert deltas.columns[6:].tolist() == PAR_CURVE.index.tolist()
    # A note close to a quoted maturity is hedged almost entirely with that maturity.
    note = deltas.loc["91282CRT0"].iloc[6:].astype(float)
    assert note.idxmin() == "5Y"
    assert note["5Y"] / note.sum() > 0.98

    # Summed, a parallel shift of the par curve, against the ladder's delta on the zero curve.
    ladder = fixedincome.get_rate_shift_ladder(bonds="91282CRT0")
    assert note.sum() == pytest.approx(
        ladder.loc["91282CRT0", "Delta"] * 1e-4, rel=0.05
    )

    forward = fixedincome.get_bucketed_delta(method="forward", bonds="91282CRF0")
    assert forward.loc["91282CRF0", "20Y":].abs().max() == 0
    assert forward.loc["91282CRF0", "1M":"10Y"].lt(0).all()

    tips = fixedincome.get_bucketed_delta(bonds="91282CLY5")
    assert tips.loc["91282CLY5", "10Y"] != tips.loc["91282CLY5", "10Y"]

    recorder.capture(deltas.iloc[:, 6:].astype(float).round(8))
    recorder.capture(forward.iloc[:, 6:].astype(float).round(8))


def test_rate_shift_ladder(fixedincome, recorder):
    ladder = fixedincome.get_rate_shift_ladder()

    assert ladder.index.tolist() == BENCHMARKS
    assert ladder.columns[6:].tolist() == [
        "-200bp",
        "-100bp",
        "-50bp",
        "-25bp",
        "+25bp",
        "+50bp",
        "+100bp",
        "+200bp",
        "Delta",
        "Gamma",
    ]
    # Convexity: a fall in rates gains more than the same rise loses.
    assert (ladder["-100bp"] > -ladder["+100bp"]).all()
    assert (ladder["Gamma"] > 0).all()

    chosen = fixedincome.get_rate_shift_ladder(shifts="-0.01, 0.005", bonds="91282CRF0")
    assert chosen.columns[6:].tolist() == ["-100bp", "+50bp", "Delta", "Gamma"]
    assert chosen.loc["91282CRF0", "-100bp"] == pytest.approx(
        ladder.loc["91282CRF0", "-100bp"]
    )

    # The gamma is a second difference over 1 basis point, so it is recorded to 0.1.
    recorded = ladder.iloc[:, 6:].astype(float).round(6)
    recorded["Delta"] = recorded["Delta"].round(4)
    recorded["Gamma"] = recorded["Gamma"].round(1)
    recorder.capture(recorded)


def test_yield_curve_butterfly(fixedincome):
    butterflies = fixedincome.get_yield_curve_spread(middle_maturity="5Y")

    assert butterflies.index.tolist() == ["5Y"]
    assert butterflies.columns.tolist() == ["2Y/10Y"]
    assert butterflies.loc["5Y", "2Y/10Y"] == pytest.approx(2 * 0.046 - 0.0445 - 0.0484)

    several = fixedincome.get_yield_curve_spread(
        long_maturity="10Y", short_maturity="3Y, 7Y", middle_maturity="5Y, 15"
    )
    assert several.loc["15Y", "3Y/10Y"] != several.loc["15Y", "3Y/10Y"]
    assert several.loc["5Y", "7Y/10Y"] != several.loc["5Y", "7Y/10Y"]
    assert several.loc["5Y", "3Y/10Y"] == pytest.approx(2 * 0.046 - 0.0452 - 0.0484)


def test_rate_shift_ladder_leaves_out_a_zero_and_repeated_shifts(fixedincome):
    # The ladder always prices today's curve (a shift of 0) for the delta and gamma, so a 0 or
    # a repeated shift given here collided with it and emptied the result.
    ladder = fixedincome.get_rate_shift_ladder(
        shifts="-0.01,0,0.01,0.01", bonds="91282CRT0"
    )
    plain = fixedincome.get_rate_shift_ladder(shifts="-0.01,0.01", bonds="91282CRT0")

    assert ladder.columns[6:].tolist() == ["-100bp", "+100bp", "Delta", "Gamma"]
    pd.testing.assert_frame_equal(ladder, plain)


# QuantLib 1.44 BondFunctions (cleanPrice, duration, convexity) of bonds issued today, with a
# 30/360 Bond Basis schedule and the yield compounded at the coupon frequency: a zero-coupon,
# a par, a discount (4% at 4.5%) and a premium bond, and an annual 30-year bond.
QUANTLIB_BONDS = pd.DataFrame(
    [
        (0.0, 10, 2, 0.045, 64.081647, 10.0, 9.779951, 100.429816),
        (0.04, 10, 2, 0.04, 100.0, 8.339231, 8.175717, 78.897925),
        (0.04, 10, 2, 0.045, 96.009072, 8.297798, 8.115206, 78.005251),
        (0.06, 10, 2, 0.045, 111.972784, 7.810716, 7.638842, 71.588499),
        (0.05, 30, 1, 0.03, 139.200883, 18.252534, 17.720907, 433.738177),
    ],
    columns=[
        "Coupon",
        "Years",
        "Frequency",
        "Yield",
        "Price",
        "Macaulay",
        "Modified",
        "Convexity",
    ],
)


@pytest.mark.parametrize("given", ["yield_to_maturity", "price"])
def test_bond_analytics_matches_quantlib(given):
    fixedincome = fixedincome_controller.FixedIncome(rounding=None)
    terms = {
        "coupon_rate": QUANTLIB_BONDS["Coupon"].tolist(),
        "years_to_maturity": QUANTLIB_BONDS["Years"].tolist(),
        "frequency": QUANTLIB_BONDS["Frequency"].tolist(),
        given: QUANTLIB_BONDS[
            "Yield" if given == "yield_to_maturity" else "Price"
        ].tolist(),
    }

    analytics = fixedincome.get_bond_analytics(**terms)

    assert analytics.index.tolist() == [1, 2, 3, 4, 5]
    expected = QUANTLIB_BONDS.set_axis(analytics.index)
    np.testing.assert_allclose(analytics["Price"], expected["Price"], atol=1e-6)
    np.testing.assert_allclose(
        analytics["Yield to Maturity"], expected["Yield"], atol=1e-9
    )
    np.testing.assert_allclose(
        analytics["Macaulay's Duration"], expected["Macaulay"], atol=1e-6
    )
    np.testing.assert_allclose(
        analytics["Modified Duration"], expected["Modified"], atol=1e-6
    )
    # The one basis point repricing is within 1e-5 of QuantLib's analytical convexity.
    np.testing.assert_allclose(analytics["Convexity"], expected["Convexity"], rtol=1e-5)
    # On a coupon date the dirty price is the price, so the DV01 is Modified Duration * Price
    # / 10,000 up to third-order terms (QuantLib's basisPointValue is the one-sided change,
    # smaller by the convexity term).
    np.testing.assert_allclose(
        analytics["DV01"], expected["Modified"] * expected["Price"] / 10_000, rtol=1e-5
    )
    assert (analytics["Accrued Interest"] == 0).all()
    assert "Price Change" not in analytics.columns


def test_bond_analytics_of_the_ten_year_four_percent_bond_at_four_and_a_half():
    fixedincome = fixedincome_controller.FixedIncome(rounding=4)

    analytics = fixedincome.get_bond_analytics(
        coupon_rate=0.04, years_to_maturity=10, yield_to_maturity=0.045
    )

    assert analytics.loc[1, "Price"] == 96.0091
    assert analytics.loc[1, "Macaulay's Duration"] == 8.2978
    assert analytics.loc[1, "Modified Duration"] == 8.1152
    assert analytics.loc[1, "Convexity"] == 78.0053
    assert analytics.loc[1, "DV01"] == 0.0779


def test_bond_analytics_taylor_price_change_and_par_value():
    fixedincome = fixedincome_controller.FixedIncome(rounding=None)
    terms = {"coupon_rate": 0.05, "years_to_maturity": 2.75, "yield_to_maturity": 0.045}

    per_100 = fixedincome.get_bond_analytics(**terms, yield_change=-0.01)
    per_million = fixedincome.get_bond_analytics(
        **terms, par_value=1_000_000, yield_change=-0.01
    )

    assert per_100.loc[1, "Price Change"] == pytest.approx(
        bond_model.get_taylor_price_change(100, 0.05, 2.75, 0.045, 2, -0.01)
    )
    # Between coupon dates the price is clean: the accrued half coupon is on top of it.
    assert per_100.loc[1, "Accrued Interest"] == pytest.approx(1.25)
    assert per_100.loc[1, "Price"] == pytest.approx(
        bond_model.get_bond_price(100, 0.05, 2.75, 0.045, 2)
    )
    # Prices stay quoted per 100 of par, the amounts scale with the face value.
    for column in ["Price", "Accrued Interest", "Modified Duration", "Convexity"]:
        assert per_million.loc[1, column] == pytest.approx(per_100.loc[1, column])
    for column in ["DV01", "Dollar Duration"]:
        assert per_million.loc[1, column] == pytest.approx(
            per_100.loc[1, column] * 10_000
        )

    # A single price solves back to the yield it was priced at.
    from_price = fixedincome.get_bond_analytics(
        coupon_rate=0.05, years_to_maturity=2.75, price=per_100.loc[1, "Price"]
    )
    assert from_price.loc[1, "Yield to Maturity"] == pytest.approx(0.045, abs=1e-9)


def test_bond_analytics_leaves_a_price_without_a_yield_empty():
    fixedincome = fixedincome_controller.FixedIncome(rounding=None)

    analytics = fixedincome.get_bond_analytics(
        coupon_rate=0.05, years_to_maturity=10, price=[95, 1000]
    )

    assert analytics.loc[1, "Yield to Maturity"] > 0.05
    assert analytics.loc[2, ["Yield to Maturity", "Convexity"]].isna().all()


@pytest.mark.parametrize(
    ("terms", "message"),
    [
        (
            {"years_to_maturity": 10, "yield_to_maturity": 0.04},
            "coupon_rate is missing",
        ),
        (
            {"coupon_rate": 0.04, "yield_to_maturity": 0.04},
            "years_to_maturity is missing",
        ),
        ({"coupon_rate": 0.04, "years_to_maturity": 10}, "either yield_to_maturity"),
        (
            {
                "coupon_rate": 0.04,
                "years_to_maturity": 10,
                "yield_to_maturity": 0.04,
                "price": 99,
            },
            "not both",
        ),
        (
            {"coupon_rate": 4, "years_to_maturity": 10, "price": 99},
            "coupon_rate must be",
        ),
        (
            {"coupon_rate": 0.04, "years_to_maturity": 10, "yield_to_maturity": 4.5},
            "a decimal",
        ),
        (
            {"coupon_rate": 0.04, "years_to_maturity": 0, "price": 99},
            "years_to_maturity must",
        ),
        (
            {
                "coupon_rate": 0.04,
                "years_to_maturity": 10,
                "price": 99,
                "frequency": 1.5,
            },
            "frequency",
        ),
        (
            {"coupon_rate": 0.04, "years_to_maturity": 10, "price": -1},
            "price must be above 0",
        ),
        (
            {"coupon_rate": "four", "years_to_maturity": 10, "price": 99},
            "a number or a list",
        ),
        (
            {"coupon_rate": [0.04, 0.05], "years_to_maturity": [1, 2, 3], "price": 99},
            "equal length",
        ),
    ],
)
def test_bond_analytics_refuses_incomplete_terms(terms, message):
    fixedincome = fixedincome_controller.FixedIncome()

    with pytest.raises(InvalidArgumentError, match=message):
        fixedincome.get_bond_analytics(**terms)


def test_convexity_is_that_of_the_bond_statistics(fixedincome):
    convexity = fixedincome.get_convexity()
    statistics = fixedincome.collect_bond_statistics()

    assert convexity.index.tolist() == BENCHMARKS
    assert convexity.columns[:6].tolist() == bonds_controller.BOND_COLUMNS
    pd.testing.assert_series_equal(convexity["Convexity"], statistics["Convexity"])
    # Convexity grows with the maturity of the benchmark Treasuries.
    assert convexity["Convexity"].is_monotonic_increasing

    bill = fixedincome.get_convexity(bonds="912797WN3")
    years = (date(2027, 1, 5) - PRICE_DATE).days / 365
    bill_statistics = fixedincome.collect_bond_statistics(bonds="912797WN3")
    bill_yield = bill_statistics.loc["912797WN3", "Yield to Maturity"]
    # Priced as 100 / (1 + y * t), a bill's convexity is 2 * t^2 / (1 + y * t)^2.
    assert bill.loc["912797WN3", "Convexity"] == pytest.approx(
        2 * years**2 / (1 + bill_yield * years) ** 2, rel=1e-6
    )


# 30,000 at the end of four years, of which one has no Treasury maturing in it.
FOUR_YEARS = {f"{year}-12-31": 30_000 for year in range(2028, 2032)}


def test_dedicated_portfolio_is_paid_by_the_treasuries_before_each_date(fixedincome):
    portfolio = fixedincome.get_dedicated_portfolio(FOUR_YEARS)

    assert portfolio["Par Amount"].to_dict() == {
        "91282CRU7": 20_900,
        "91282CLR0": 55_100,
        "91282CRT0": 28_700,
    }
    accrued_interest = [
        bond_data_model.get_treasury_accrued_interest(
            coupon, PRICE_DATE, date.fromisoformat(maturity)
        )
        for coupon, maturity in zip(
            portfolio["Coupon"], portfolio["Maturity"], strict=True
        )
    ]
    assert portfolio["Accrued Interest"].tolist() == pytest.approx(accrued_interest)
    assert portfolio["Cost"].tolist() == pytest.approx(
        portfolio["Par Amount"] / 100 * (portfolio["Price"] + accrued_interest)
    )
    assert portfolio["Weight"].sum() == pytest.approx(1)
    assert set(portfolio["Price Date"]) == {"2026-11-05"}

    cash_flows = fixedincome.get_dedicated_cash_flows(FOUR_YEARS)
    assert cash_flows.index.astype(str).tolist() == list(FOUR_YEARS)
    assert (cash_flows["Cash"] >= 0).all()
    # The last note pays its principal and two coupons in 2031.
    assert cash_flows["Bond Payments"].iloc[-1] == pytest.approx(28_700 * 1.0475)
    # No note matures in 2030, so the money for it waits as cash.
    assert cash_flows["Cash"].idxmax() == pd.Period("2029-12-31", freq="D")
    assert cash_flows["Discount Factor"].iloc[2] == pytest.approx(
        cash_flows["Discount Factor"].iloc[1]
    )
    # Before the amounts are rounded up to 100 the portfolio costs what the factors say.
    cost = (cash_flows["Discount Factor"] * cash_flows["Liability"]).sum()
    assert cost < portfolio["Cost"].sum() < cost + 3 * 101


def test_dedicated_portfolio_without_arguments_is_a_ladder_of_ten_years(fixedincome):
    portfolio = fixedincome.get_dedicated_portfolio()
    cash_flows = fixedincome.get_dedicated_cash_flows()

    # Only securities whose payments are known: no TIPS and no floating rate note.
    assert set(portfolio["Security Type"]) <= {"Bill", "Note", "Bond"}
    assert portfolio["Maturity"].is_monotonic_increasing
    assert cash_flows.index.astype(str).tolist() == [
        f"{year}-11-05" for year in range(2027, 2037)
    ]
    assert (cash_flows["Liability"] == 10_000).all()
    assert (cash_flows["Cash"] >= 0).all()
    assert portfolio["Cost"].sum() < 100_000

    # Cash that earns interest makes it cheaper, and fewer bonds to choose from do not.
    interest = fixedincome.get_dedicated_portfolio(reinvestment_rate=0.03)
    notes = fixedincome.get_dedicated_portfolio(security_type="note")
    assert interest["Cost"].sum() < portfolio["Cost"].sum()
    assert notes["Cost"].sum() >= portfolio["Cost"].sum()


def test_dedicated_portfolio_sets_cash_aside_for_what_is_due_first(fixedincome):
    liabilities = pd.Series([500, 1_000], index=["2026-11-08", "2027-06-01"])
    portfolio = fixedincome.get_dedicated_portfolio(liabilities)

    assert portfolio.index.tolist() == ["912797WN3", "Cash"]
    assert portfolio.loc["Cash", "Cost"] == 500
    assert portfolio.loc["912797WN3", "Cost"] == pytest.approx(993.367)
    assert fixedincome.get_dedicated_cash_flows(liabilities)["Cash"].tolist() == [0, 0]


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"liabilities": {"next year": 100}}, "date they are due"),
        ({"liabilities": {"2026-11-05": 100}}, "after the price date"),
        ({"liabilities": {"2030-01-01": -100}}, "above 0"),
        ({"security_type": "TIPS"}, "security_type"),
        ({"reinvestment_rate": -1.5}, "above -1"),
    ],
)
def test_dedicated_portfolio_refuses_impossible_inputs(fixedincome, arguments, message):
    with pytest.raises(InvalidArgumentError, match=message):
        fixedincome.get_dedicated_portfolio(**arguments)


def test_immunized_portfolio_has_the_duration_of_the_liability(fixedincome):
    liabilities = {"2036-12-31": 100_000}
    portfolio = fixedincome.get_immunized_portfolio(liabilities)

    assert portfolio["Par Amount"].to_dict() == {
        "91282CRF0": 37_900,
        "912810RU4": 33_100,
    }
    assert portfolio["Cost"].tolist() == pytest.approx(
        portfolio["Par Amount"]
        / 100
        * (portfolio["Price"] + portfolio["Accrued Interest"])
    )
    assert portfolio["Weight"].sum() == pytest.approx(1)
    years = (date(2036, 12, 31) - PRICE_DATE).days / 365
    # Rounded up to 100, so the duration is off by less than a day.
    assert portfolio["Weight"] @ portfolio["Duration"] == pytest.approx(years, abs=0.01)
    assert portfolio["Weight"] @ portfolio["Convexity"] > years**2

    surplus = fixedincome.get_immunized_surplus(liabilities)
    assert surplus.index.tolist() == [
        *("-200bp", "-100bp", "-50bp", "-25bp", "0bp"),
        *("+25bp", "+50bp", "+100bp", "+200bp"),
    ]
    zero_curve = fixedincome._latest_zero_curve("United States")
    assert surplus.loc["0bp", "Liability Value"] == pytest.approx(
        100_000 * helpers.discount_factors(zero_curve, years)
    )
    assert (surplus["Surplus"] > 0).all()
    assert surplus["Liability Duration"].tolist() == pytest.approx([years] * 9)
    # Both ways the surplus grows with the shift.
    assert surplus["Surplus"].iloc[:5].is_monotonic_decreasing
    assert surplus["Surplus"].iloc[4:].is_monotonic_increasing


def test_immunized_portfolio_without_arguments_is_for_ten_years(fixedincome):
    portfolio = fixedincome.get_immunized_portfolio()
    surplus = fixedincome.get_immunized_surplus(shifts="0.01, -0.01, 0, 0.01")

    # Only securities whose payments are known: no TIPS and no floating rate note.
    assert set(portfolio["Security Type"]) <= {"Bill", "Note", "Bond"}
    assert portfolio["Maturity"].is_monotonic_increasing
    assert surplus.index.tolist() == ["-100bp", "0bp", "+100bp"]
    assert surplus["Bond Duration"].tolist() == pytest.approx(
        surplus["Liability Duration"].tolist(), abs=0.01
    )
    # At most three amounts are rounded up to 100.
    assert surplus["Surplus"].between(0, 300).all()

    # No bond has to mature before an amount, so it can cost less than the dedicated portfolio.
    dedicated = fixedincome.get_dedicated_portfolio()
    assert portfolio["Cost"].sum() < dedicated["Cost"].sum()


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"liabilities": {"2026-11-05": 100}}, "after the price date"),
        ({"liabilities": {"2030-01-01": -100}}, "above 0"),
        ({"liabilities": {"2050-01-01": 100}}, "duration of the liabilities, 23.17"),
        ({"security_type": "FRN"}, "security_type"),
    ],
)
def test_immunized_portfolio_refuses_impossible_inputs(fixedincome, arguments, message):
    with pytest.raises(InvalidArgumentError, match=message):
        fixedincome.get_immunized_portfolio(**arguments)
