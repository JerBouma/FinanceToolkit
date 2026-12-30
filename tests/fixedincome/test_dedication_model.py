"""Bond Dedication Model Tests"""

import numpy as np
import pandas as pd
import pytest

from financetoolkit.fixedincome.bonds import bond_model, dedication_model
from financetoolkit.utilities.error_model import InvalidArgumentError

# Example 3.1 of Cornuejols and Tütüncü (second edition), as AMPL publishes it with its solution:
# https://ampl.com/colab/notebooks/optimization-methods-in-finance-chapter-3.html
PRICES = pd.Series(
    [109, 94.8, 99.5, 93.1, 97.2, 92.9, 110, 104, 102, 95.2],
    index=[f"Bond {number}" for number in range(1, 11)],
)
COUPONS = [10, 7, 8, 6, 7, 5, 10, 8, 7, 0]
MATURITIES = [6, 6, 6, 5, 5, 4, 3, 3, 2, 1]
LIABILITIES = pd.Series([100, 200, 800, 100, 800, 1200], index=range(1, 7))


def yearly_cash_flows(coupons, maturities, bonds):
    """What bonds with a yearly coupon and a principal of 100 pay, by year."""
    years = np.arange(1, max(maturities) + 1)
    return pd.DataFrame(
        {
            bond: coupon * (years <= maturity) + 100 * (years == maturity)
            for bond, coupon, maturity in zip(bonds, coupons, maturities, strict=True)
        },
        index=years,
    )


CASH_FLOWS = yearly_cash_flows(COUPONS, MATURITIES, PRICES.index)


def get_cost(holdings, prices=PRICES):
    return (holdings[prices.index] * prices).sum() + holdings["Cash"]


def test_the_cheapest_portfolio_matches_the_published_solution():
    holdings, discount_factors = dedication_model.get_dedicated_portfolio(
        PRICES, CASH_FLOWS, LIABILITIES
    )

    bought = holdings[holdings > 0]
    assert bought.to_dict() == pytest.approx(
        {"Bond 2": 11.215, "Bond 4": 6.63385, "Bond 8": 6.00868}, abs=1e-4
    )
    assert get_cost(holdings) == pytest.approx(2305.691648, abs=1e-6)
    assert discount_factors.tolist() == pytest.approx(
        [0.83871, 0.83871, 0.83871, 0.696457, 0.696457, 0.630249], abs=1e-5
    )
    # The liabilities at their discount factors are worth what the portfolio costs.
    assert (discount_factors * LIABILITIES).sum() == pytest.approx(get_cost(holdings))


def test_the_cash_flows_match_the_published_solution():
    holdings, _ = dedication_model.get_dedicated_portfolio(
        PRICES, CASH_FLOWS, LIABILITIES
    )
    cash_flows = dedication_model.get_dedicated_cash_flows(
        holdings, CASH_FLOWS, LIABILITIES
    )

    assert cash_flows["Cash"].tolist() == pytest.approx(
        [66.3772, 32.7544, 0, 18.3077, 0, 0], abs=1e-4
    )
    assert (cash_flows["Reinvestment Income"] == 0).all()
    assert cash_flows["Bond Payments"].sum() == pytest.approx(LIABILITIES.sum())


def test_the_first_edition_example_of_eight_years():
    prices = pd.Series([102, 99, 101, 98, 98, 104, 100, 101, 102, 94], index=range(10))
    cash_flows = yearly_cash_flows(
        [5, 3.5, 5, 3.5, 4, 9, 6, 8, 9, 7], [1, 2, 2, 3, 4, 5, 5, 6, 7, 8], prices.index
    )
    liabilities = pd.Series(
        [12_000, 18_000, 20_000, 20_000, 16_000, 15_000, 12_000, 10_000],
        index=range(1, 9),
    )

    holdings, _ = dedication_model.get_dedicated_portfolio(
        prices, cash_flows, liabilities
    )

    # Every year is paid to the cent, so the holdings follow from the last year backwards.
    left = liabilities.astype(float)
    expected = pd.Series(0.0, index=prices.index)
    for bond in [9, 8, 7, 5, 4, 3, 2, 0]:
        year = cash_flows.index[cash_flows[bond] > 0][-1]
        expected[bond] = left[year] / cash_flows.loc[year, bond]
        left -= expected[bond] * cash_flows[bond]
    assert holdings[prices.index].tolist() == pytest.approx(expected.tolist())
    assert get_cost(holdings, prices) == pytest.approx(93_944.50, abs=0.01)


def test_cash_earns_the_reinvestment_rate():
    # One bond that pays after half a year, for amounts after one and two years.
    prices = pd.Series([97.0], index=["Bill"])
    cash_flows = pd.DataFrame({"Bill": [100.0]}, index=[0.5])
    liabilities = pd.Series([1_000.0, 500.0], index=[1.0, 2.0])

    holdings, discount_factors = dedication_model.get_dedicated_portfolio(
        prices, cash_flows, liabilities, reinvestment_rate=0.04
    )
    needed = 1_000 / 1.04**0.5 + 500 / 1.04**1.5
    assert holdings["Bill"] == pytest.approx(needed / 100)
    assert holdings["Cash"] == 0
    assert discount_factors.tolist() == pytest.approx(
        [0.97 / 1.04**0.5, 0.97 / 1.04**1.5]
    )

    table = dedication_model.get_dedicated_cash_flows(
        holdings, cash_flows, liabilities, reinvestment_rate=0.04
    )
    assert table["Bond Payments"].tolist() == pytest.approx([needed, 0])
    assert table["Cash"].tolist() == pytest.approx([500 / 1.04, 0], abs=1e-9)
    assert table["Reinvestment Income"].tolist() == pytest.approx(
        [needed * (1.04**0.5 - 1), 500 / 1.04 * 0.04]
    )


def test_cash_pays_what_is_due_before_the_first_bond():
    prices = pd.Series([98.0], index=["Bond"])
    cash_flows = pd.DataFrame({"Bond": [100.0]}, index=[1.0])
    liabilities = pd.Series([50.0, 300.0], index=[0.25, 1.0])

    holdings, _ = dedication_model.get_dedicated_portfolio(
        prices, cash_flows, liabilities
    )
    assert holdings.to_dict() == pytest.approx({"Bond": 3, "Cash": 50})

    table = dedication_model.get_dedicated_cash_flows(holdings, cash_flows, liabilities)
    assert table["Cash"].tolist() == pytest.approx([0, 0])
    # Without the cash the first amount is not covered.
    short = dedication_model.get_dedicated_cash_flows(
        holdings.drop("Cash"), cash_flows, liabilities
    )
    assert short["Cash"].tolist() == pytest.approx([-50, -50])


def test_the_size_and_order_of_the_liabilities_do_not_matter():
    small, _ = dedication_model.get_dedicated_portfolio(PRICES, CASH_FLOWS, LIABILITIES)
    split = pd.concat([LIABILITIES[::-1] * 1e6, LIABILITIES * 1e6])
    large, _ = dedication_model.get_dedicated_portfolio(PRICES, CASH_FLOWS, split)

    assert (large / 2e6).tolist() == pytest.approx(small.tolist())


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"bond_prices": PRICES * 0}, "price must be above 0"),
        ({"liabilities": LIABILITIES * 0}, "all above 0"),
        ({"liabilities": LIABILITIES.iloc[:0]}, "at least one amount"),
        ({"liabilities": pd.Series([5.0], index=[0])}, "due in the future"),
        ({"reinvestment_rate": -1}, "above -1"),
    ],
)
def test_impossible_inputs_are_refused(changes, message):
    arguments = {
        "bond_prices": PRICES,
        "bond_cash_flows": CASH_FLOWS,
        "liabilities": LIABILITIES,
        **changes,
    }
    with pytest.raises(InvalidArgumentError, match=message):
        dedication_model.get_dedicated_portfolio(**arguments)


def test_a_bond_that_matures_on_the_date_of_a_liability_pays_it():
    # The cash flows of bond_model put the last payment of the first bond at
    # 0.30000000000000004 years and the first coupon of the second one at 0.30000000000000004.
    maturities, coupons = [0.3, 1.3, 2.3], [0.03, 0.04, 0.045]
    cash_flows = pd.concat(
        {
            maturity: bond_model.get_bond_cash_flows(100, coupon, maturity)
            for maturity, coupon in zip(maturities, coupons, strict=True)
        },
        axis=1,
    ).fillna(0.0)
    prices = pd.Series([101.5, 102.5, 103.0], index=maturities)
    liabilities = pd.Series(1000.0, index=maturities)

    holdings, _ = dedication_model.get_dedicated_portfolio(
        prices, cash_flows, liabilities
    )

    # Each bond pays the liability on its maturity date, together with the coupons of the
    # longer ones, so no cash has to be set aside.
    longest = 1000 / 104.5
    middle = (1000 - 4.5 * longest) / 104
    shortest = (1000 - 4.5 * longest - 4 * middle) / 103
    assert holdings.tolist() == pytest.approx([shortest, middle, longest, 0.0])

    flows = dedication_model.get_dedicated_cash_flows(holdings, cash_flows, liabilities)
    assert flows["Bond Payments"].tolist() == pytest.approx([1000.0] * 3)
    assert flows["Cash"].tolist() == pytest.approx([0.0] * 3, abs=1e-6)
