"""Bond Immunization Model Tests"""

import itertools

import numpy as np
import pandas as pd
import pytest

from financetoolkit.fixedincome.bonds import immunization_model
from financetoolkit.utilities.error_model import InvalidArgumentError

# Danish government bonds in 2001: the price, the years to maturity and the coupon, with the spot
# rates (continuously compounded) and liabilities of one to ten years. From the GAMSPy model
# library, Immunization (Consiglio, Nielsen and Zenios, section 4.4).
DANISH_BONDS = {
    "DS-8-06": (112.35, 5, 8),
    "DS-8-03": (105.33, 2, 8),
    "DS-7-07": (111.25, 6, 7),
    "DS-7-04": (107.30, 3, 7),
    "DS-6-11": (107.62, 10, 6),
    "DS-6-09": (106.68, 8, 6),
    "DS-6-02": (101.93, 1, 6),
    "DS-5-05": (101.30, 4, 5),
    "DS-5-03": (101.61, 2, 5),
    "DS-4-02": (100.06, 1, 4),
}
YEARS = np.arange(1, 11)
SPOT_RATES = [
    *(0.0422, 0.0440, 0.0450, 0.0466, 0.0480),
    *(0.0482, 0.0485, 0.0488, 0.0491, 0.0493),
]
DANISH_CURVE = pd.Series(np.expm1(SPOT_RATES), index=YEARS)
DANISH_LIABILITIES = pd.Series(
    [80_000, 100_000, 110_000, 120_000, 140_000, 120_000, 90_000, 50_000, 75_000]
    + [150_000],
    index=YEARS,
)
DANISH_PRICES = pd.Series({bond: terms[0] for bond, terms in DANISH_BONDS.items()})
DANISH_CASH_FLOWS = pd.DataFrame(
    {
        bond: coupon * (years >= YEARS) + 100.0 * (years == YEARS)
        for bond, (_, years, coupon) in DANISH_BONDS.items()
    },
    index=YEARS,
)

# Example 3.10 of Luenberger's Investment Science: bonds with a yield of 9% (twice a year) for
# 1,000,000 in ten years, as Y.K. Kwok shows it with the solution:
# https://www.math.hkust.edu.hk/~maykwok/Web_ppt/Duration/Duration.pdf
HALF_YEARS = np.arange(1, 61) / 2
EXAMPLE_CASH_FLOWS = pd.DataFrame(
    {
        bond: coupon / 2 * (years >= HALF_YEARS) + 100.0 * (years == HALF_YEARS)
        for bond, coupon, years in [(1, 6, 30), (2, 11, 10), (3, 9, 20)]
    },
    index=HALF_YEARS,
)
EXAMPLE_CURVE = pd.Series([1.045**2 - 1], index=[10.0])
EXAMPLE_LIABILITY = pd.Series([1_000_000.0], index=[10.0])


def get_matches(bonds, target):
    """The weights of every one, two or three bonds that match, by solving for them directly."""
    solutions = []
    for count in (1, 2, 3):
        for chosen in itertools.combinations(bonds.index, count):
            table = bonds.loc[list(chosen)]
            conditions = np.vstack(
                [np.ones(count), table["Duration"], table["Convexity"]]
            )
            goals = np.array([1, target["Duration"], target["Convexity"]])
            weights = np.linalg.lstsq(conditions[:count], goals[:count], rcond=None)[0]
            found = conditions @ weights
            if (
                (weights >= -1e-12).all()
                and np.allclose(found[:2], goals[:2])
                and found[2] >= goals[2] - 1e-9
            ):
                solutions.append(pd.Series(weights, index=chosen))
    return solutions


def test_the_measures_match_the_published_model():
    measures = immunization_model.get_fisher_weil_measures(
        DANISH_CASH_FLOWS, DANISH_CURVE
    )

    assert (measures["Value"] / 100).tolist() == pytest.approx(
        [1.135806, 1.065716, 1.106813, 1.066087, 1.076158, 1.066936]
        + [1.016199, 1.008846, 1.009483, 0.997025],
        abs=1e-6,
    )
    assert measures["Duration"].tolist() == pytest.approx(
        [4.354864, 1.928035, 5.144674, 2.813976, 7.875151, 6.624282]
        + [1, 3.723383, 1.952516, 1],
        abs=1e-6,
    )
    assert measures["Convexity"].tolist() == pytest.approx(
        [20.514150, 3.784105, 28.935567, 8.195773, 71.461470, 49.065883]
        + [1, 14.439539, 3.857549, 1],
        abs=1e-6,
    )
    liabilities = immunization_model.get_fisher_weil_measures(
        DANISH_LIABILITIES.to_frame("Liabilities"), DANISH_CURVE
    )
    assert liabilities.loc["Liabilities"].tolist() == pytest.approx(
        [801_723.862858, 5.121221, 34.005355], rel=1e-7
    )


def test_the_portfolio_matches_the_textbook_example():
    prices = immunization_model.get_fisher_weil_measures(
        EXAMPLE_CASH_FLOWS, EXAMPLE_CURVE
    )["Value"]
    assert prices.tolist() == pytest.approx([69.04, 113.01, 100], abs=0.005)

    # The example uses the first two bonds, with durations rounded to 11.44 and 6.54.
    holdings = immunization_model.get_immunized_portfolio(
        prices[[1, 2]], EXAMPLE_CASH_FLOWS, EXAMPLE_LIABILITY, EXAMPLE_CURVE
    )
    assert (holdings * prices[[1, 2]]).tolist() == pytest.approx(
        [292_788.64, 121_854.78], rel=2e-3
    )

    # Bond 3 is closer to ten years than bond 2, so with it less convexity is enough.
    of_all = immunization_model.get_immunized_portfolio(
        prices, EXAMPLE_CASH_FLOWS, EXAMPLE_LIABILITY, EXAMPLE_CURVE
    )
    assert of_all[of_all > 0].index.tolist() == [1, 3]


def test_the_surplus_matches_the_textbook_example():
    yields = np.array([0.09, 0.08, 0.10])
    surplus = immunization_model.get_immunized_surplus(
        pd.Series({1: 4_241, 2: 1_078}),
        EXAMPLE_CASH_FLOWS,
        EXAMPLE_LIABILITY,
        EXAMPLE_CURVE,
        2 * np.log((1 + yields / 2) / 1.045),
    )

    assert surplus["Liability Value"].tolist() == pytest.approx(
        [414_642.86, 456_386.95, 376_889.48], abs=0.005
    )
    # The example rounds the prices to cents, which is up to 27 for so many bonds.
    assert surplus["Surplus"].tolist() == pytest.approx(
        [-19.44, 1_562.05, 1_162.20], abs=27
    )
    assert surplus["Liability Duration"].tolist() == pytest.approx([10, 10, 10])
    assert surplus["Bond Duration"].round(2).tolist() == [10, 10.72, 9.35]


def test_the_lowest_convexity_that_is_enough_comes_before_the_cost():
    # The liabilities are spread out further than the bonds have to be, so many portfolios have
    # just their convexity. The cheapest of them is chosen.
    bonds = immunization_model.get_fisher_weil_measures(DANISH_CASH_FLOWS, DANISH_CURVE)
    target = immunization_model.get_fisher_weil_measures(
        DANISH_LIABILITIES.to_frame("Liabilities"), DANISH_CURVE
    ).loc["Liabilities"]
    holdings = immunization_model.get_immunized_portfolio(
        DANISH_PRICES, DANISH_CASH_FLOWS, DANISH_LIABILITIES, DANISH_CURVE
    )
    weights = holdings * bonds["Value"] / target["Value"]
    assert weights.sum() == pytest.approx(1)
    assert weights @ bonds["Duration"] == pytest.approx(target["Duration"])
    assert weights @ bonds["Convexity"] == pytest.approx(target["Convexity"])

    costs = [
        (weights * DANISH_PRICES / bonds["Value"]).sum() * target["Value"]
        for weights in get_matches(bonds, target)
        if weights @ bonds.loc[weights.index, "Convexity"]
        <= target["Convexity"] * (1 + 1e-9)
    ]
    assert len(costs) > 5
    assert holdings @ DANISH_PRICES == pytest.approx(min(costs))

    # For one amount no portfolio of coupon bonds has as little convexity as the amount itself.
    one_amount = pd.Series([100_000.0], index=[4.0])
    target = immunization_model.get_fisher_weil_measures(
        one_amount.to_frame("Liabilities"), DANISH_CURVE
    ).loc["Liabilities"]
    holdings = immunization_model.get_immunized_portfolio(
        DANISH_PRICES, DANISH_CASH_FLOWS, one_amount, DANISH_CURVE
    )
    lowest = min(
        weights @ bonds.loc[weights.index, "Convexity"]
        for weights in get_matches(bonds, target)
    )
    weights = holdings * bonds["Value"] / target["Value"]
    assert target["Convexity"] < weights @ bonds["Convexity"] == pytest.approx(lowest)


@pytest.mark.parametrize("years", [1.5, 3, 5, 7.5])
def test_one_amount_is_covered_whichever_way_the_rates_go(years):
    liability = pd.Series([250_000.0], index=[years])
    holdings = immunization_model.get_immunized_portfolio(
        DANISH_PRICES, DANISH_CASH_FLOWS, liability, DANISH_CURVE
    )
    shifts = np.linspace(-0.05, 0.05, 41)
    surplus = immunization_model.get_immunized_surplus(
        holdings, DANISH_CASH_FLOWS, liability, DANISH_CURVE, shifts
    )["Surplus"]

    assert surplus[0] == pytest.approx(0, abs=0.01)
    assert (surplus.drop(0) > 0).all()


def test_the_shift_moves_the_continuously_compounded_rates():
    bonds = immunization_model.get_fisher_weil_measures(
        DANISH_CASH_FLOWS, DANISH_CURVE, rate_shift=0.01
    )
    shifted_curve = pd.Series(np.expm1(np.array(SPOT_RATES) + 0.01), index=YEARS)
    pd.testing.assert_frame_equal(
        bonds,
        immunization_model.get_fisher_weil_measures(DANISH_CASH_FLOWS, shifted_curve),
    )

    # Duration and convexity are the first two terms of the change in value.
    today = immunization_model.get_fisher_weil_measures(DANISH_CASH_FLOWS, DANISH_CURVE)
    change = -today["Duration"] * 0.01 + today["Convexity"] * 0.01**2 / 2
    assert (bonds["Value"] / today["Value"] - 1).tolist() == pytest.approx(
        change.tolist(), abs=2e-4
    )


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"bond_prices": DANISH_PRICES * 0}, "price must be above 0"),
        ({"liabilities": DANISH_LIABILITIES * 0}, "all above 0"),
        ({"liabilities": DANISH_LIABILITIES.iloc[:0]}, "at least one amount"),
        ({"liabilities": pd.Series([5.0], index=[0])}, "due in the future"),
        # No bond has a duration above 7.88 years.
        (
            {"liabilities": pd.Series([5.0], index=[9])},
            "duration of the liabilities, 9.00",
        ),
        # These two have the duration, but their payments are not spread out as far.
        (
            {"bond_prices": DANISH_PRICES[["DS-8-06", "DS-7-07"]]},
            "at least their convexity",
        ),
    ],
)
def test_impossible_inputs_are_refused(changes, message):
    arguments = {
        "bond_prices": DANISH_PRICES,
        "bond_cash_flows": DANISH_CASH_FLOWS,
        "liabilities": DANISH_LIABILITIES,
        "zero_curve": DANISH_CURVE,
        **changes,
    }
    with pytest.raises(InvalidArgumentError, match=message):
        immunization_model.get_immunized_portfolio(**arguments)
