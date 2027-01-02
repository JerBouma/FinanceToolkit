"""Bond Analytics Module"""

__docformat__ = "google"

from datetime import date as date_type
from typing import Literal

import numpy as np
import pandas as pd

from financetoolkit import helpers
from financetoolkit.fixedincome import helpers as fixedincome_helpers
from financetoolkit.fixedincome.bonds import (
    bond_model,
    curve_risk_model,
    dedication_model,
    immunization_model,
)
from financetoolkit.fixedincome.curves.curves_controller import BILL_CONVENTIONS
from financetoolkit.fixedincome.helpers import (
    days_in_year_after,
    parse_maturities,
)
from financetoolkit.fixedincome.markets import bond_data_model
from financetoolkit.fixedincome.markets.markets_controller import MarketsFixedIncome
from financetoolkit.utilities import logger_model
from financetoolkit.utilities.dataframe_model import filter_shown_columns
from financetoolkit.utilities.error_model import (
    InvalidArgumentError,
    check_option,
    handle_errors,
)
from financetoolkit.utilities.sources_model import track_sources
from financetoolkit.utilities.statistics_model import apply_rounding

# ruff: noqa: E501

logger = logger_model.get_logger()


def _benchmark_treasuries(treasuries: pd.DataFrame) -> pd.DataFrame:
    """
    The benchmark Treasuries: per maturity of `TREASURY_BENCHMARKS` the note (up to ten years)
    or bond maturing closest to that many years after the price date.

    The latest auction of each maturity sells the issue maturing closest to that date; until
    its first price is published the issue a few months shorter is the closest one.

    Args:
        treasuries (pd.DataFrame): The Treasuries, see the Treasury securities.

    Returns:
        pd.DataFrame: The benchmark Treasuries, from the shortest to the longest maturity.
    """
    maturities = pd.to_datetime(treasuries["Maturity"])
    price_date = pd.Timestamp(treasuries["Price Date"].iloc[0])
    benchmarks = []
    for years in TREASURY_BENCHMARKS:
        candidates = maturities[
            treasuries["Security Type"]
            == ("Note" if years <= 10 else "Bond")  # noqa: PLR2004
        ]
        if not candidates.empty:
            target = price_date + pd.DateOffset(years=years)
            benchmarks.append((candidates - target).abs().idxmin())

    return treasuries.loc[list(dict.fromkeys(benchmarks))]


def _bond_terms(bond: pd.Series) -> dict:
    """
    The terms `bond_model` takes for a bond: par of 100, coupons twice a year.

    Args:
        bond (pd.Series): A bond, see FixedIncome._select_bonds.

    Returns:
        dict: The par_value, coupon_rate, years_to_maturity and frequency.
    """
    return {
        "par_value": PAR_VALUE,
        "coupon_rate": float(bond["Coupon"]),
        "years_to_maturity": float(bond["Years to Maturity"]),
        "frequency": FREQUENCY,
    }


def _yield_measures(bond: pd.Series, terms: dict, yield_to_maturity: float) -> dict:
    """
    The duration and convexity measures of a bond at a yield to maturity. A bill is priced
    on its bond-equivalent yield, simple interest up to half a year, rather than as a
    semi-annual bond (see `bond_data_model.get_bill_measures`).

    Args:
        bond (pd.Series): A bond, see FixedIncome._select_bonds.
        terms (dict): The bond's terms, see _bond_terms.
        yield_to_maturity (float): The yield to maturity (decimal).

    Returns:
        dict: The measures of YIELD_MEASURES, by name.
    """
    if bond["Security Type"] == "Bill":
        return bond_data_model.get_bill_measures(
            terms["years_to_maturity"], yield_to_maturity
        )

    return {
        name: function(**terms, yield_to_maturity=yield_to_maturity)
        for name, function in YIELD_MEASURES.items()
    }


def _taylor_price_change(bond: pd.Series, yield_change: float) -> float:
    """
    The percentage price change of a bond for a change in its yield to maturity, from its
    modified duration and convexity (see `bond_model.get_taylor_price_change`).

    Args:
        bond (pd.Series): A bond, see FixedIncome._select_bonds.
        yield_change (float): The change in the yield to maturity (decimal).

    Returns:
        float: The estimated percentage price change (decimal).
    """
    measures = _yield_measures(bond, _bond_terms(bond), bond["Yield to Maturity"])

    return (
        -measures["Modified Duration"] * yield_change
        + 0.5 * measures["Convexity"] * yield_change**2
    )


def _curve_measures(bond: pd.Series, terms: dict, spot_rates: pd.Series) -> dict:
    """
    The present value of a bond on a spot curve and its Z-spread over it. TIPS are priced
    on their inflation-adjusted principal, so they have neither on a nominal curve.

    Args:
        bond (pd.Series): A bond, see FixedIncome._select_bonds.
        terms (dict): The bond's terms, see _bond_terms.
        spot_rates (pd.Series): The spot rates by maturity in years, compounded at the
            coupon frequency.

    Returns:
        dict: The Present Value and Z-Spread.
    """
    if bond["Security Type"] == "TIPS":
        return {"Present Value": np.nan, "Z-Spread": np.nan}

    return {
        "Present Value": bond_model.get_bond_price_from_curve(
            **terms, spot_rates=spot_rates
        ),
        "Z-Spread": bond_model.get_z_spread(
            **terms, bond_price=float(bond["Price"]), spot_rates=spot_rates
        ),
    }


def _years_until(dates: pd.Index, price_date: date_type) -> pd.Index:
    """The years of 365 days from the date of the price until each date."""
    return (pd.DatetimeIndex(dates) - pd.Timestamp(price_date)).days / 365


def _treasury_payments(security: pd.Series, price_date: date_type) -> pd.Series:
    """
    What 100 of par of a Treasury bill, note or bond still pays, by date: the principal at
    maturity and, for a note or bond, half the coupon on every coupon date.

    Args:
        security (pd.Series): The Security Type, Coupon and Maturity (a timestamp).
        price_date (date): The date of the price.

    Returns:
        pd.Series: The payments after the price date.
    """
    maturity = security["Maturity"].date()
    if security["Security Type"] == "Bill":
        return pd.Series({maturity: float(PAR_VALUE)})

    _, coupon_dates = bond_data_model.get_coupon_dates(price_date, maturity)
    payments = pd.Series(PAR_VALUE * security["Coupon"] / FREQUENCY, index=coupon_dates)
    payments.iloc[-1] += PAR_VALUE

    return payments


def _whole_units(holdings: pd.Series) -> pd.Series:
    """
    The holdings, each of 100 of par, rounded up to what can be bought, so the liabilities stay
    covered. The tolerance keeps the noise of the solver from adding a unit.
    """
    units = TREASURY_DENOMINATION / PAR_VALUE

    return np.ceil(holdings / units - 1e-6).clip(lower=0) * units


def _purchases(
    treasuries: pd.DataFrame,
    holdings: pd.Series,
    price_date: date_type,
    cash: float = 0.0,
) -> pd.DataFrame:
    """
    The Treasuries of a portfolio by maturity, with what is bought of each.

    Args:
        treasuries (pd.DataFrame): The Treasuries by CUSIP, with the Maturity (a timestamp) and
            the Full Price.
        holdings (pd.Series): What is bought of each, in units of 100 of par, by CUSIP.
        price_date (date): The date of the prices.
        cash (float, optional): The money to set aside, which gets a row of its own when there is
            any. Defaults to 0.

    Returns:
        pd.DataFrame: The Treasuries that are bought, with the Par Amount, Cost, Weight and Price
        Date added.
    """
    purchases = treasuries.assign(
        **{
            "Par Amount": holdings * PAR_VALUE,
            "Cost": holdings * treasuries["Full Price"],
            "Maturity": treasuries["Maturity"].dt.strftime("%Y-%m-%d"),
        }
    ).sort_values("Maturity", kind="stable")
    purchases = purchases[purchases["Par Amount"] > 0]
    if cash > 0:
        purchases.loc[dedication_model.CASH, ["Security Type", "Cost"]] = [
            dedication_model.CASH,
            cash,
        ]
    purchases["Weight"] = purchases["Cost"] / purchases["Cost"].sum()
    purchases["Price Date"] = str(price_date)

    return purchases.rename_axis("CUSIP")


def _described_bonds(
    coupon_rate: float | list[float] | None,
    years_to_maturity: float | list[float] | None,
    yield_to_maturity: float | list[float] | None,
    price: float | list[float] | None,
    frequency: int | list[int],
    par_value: float | list[float],
) -> pd.DataFrame:
    """
    The terms of bonds described by their coupon, maturity and yield or price, one row per
    bond: a single value applies to every bond, lists give one value per bond.

    Args:
        coupon_rate (float | list[float] | None): The annual coupon rates (decimal).
        years_to_maturity (float | list[float] | None): The years to maturity.
        yield_to_maturity (float | list[float] | None): The yields to maturity (decimal).
        price (float | list[float] | None): The clean prices per 100 of par.
        frequency (int | list[int]): The coupon payments per year.
        par_value (float | list[float]): The face values.

    Returns:
        pd.DataFrame: The Coupon, Years to Maturity, Frequency, Par Value and the Yield to
        Maturity or Price, indexed by Bond (1, 2, ...).

    Raises:
        InvalidArgumentError: If a term is missing, not a number or out of its range, both or
            neither of yield_to_maturity and price are given, or the lists differ in length.
    """
    for name, value in (
        ("coupon_rate", coupon_rate),
        ("years_to_maturity", years_to_maturity),
    ):
        if value is None:
            raise InvalidArgumentError(
                f"{name} is missing. Please pass the bond's coupon_rate (decimal, 0.04 for 4%), "
                "years_to_maturity (10 for ten years) and a yield_to_maturity or price."
            )
    if (yield_to_maturity is None) == (price is None):
        raise InvalidArgumentError(
            "Please pass either yield_to_maturity (decimal, 0.045 for 4.5%) or price (clean, per 100 "
            "of par), " + ("not both." if price is not None else "one of the two.")
        )

    terms = {
        "coupon_rate": coupon_rate,
        "years_to_maturity": years_to_maturity,
        "frequency": frequency,
        "par_value": par_value,
        "yield_to_maturity" if price is None else "price": (
            yield_to_maturity if price is None else price
        ),
    }
    values = {}
    for name, value in terms.items():
        try:
            values[name] = np.atleast_1d(np.asarray(value, dtype=float))
        except (TypeError, ValueError) as error:
            raise InvalidArgumentError(
                f"{name} must be a number or a list of numbers, not {value!r}."
            ) from error
    lengths = {name: array.size for name, array in values.items() if array.size != 1}
    if len(set(lengths.values())) > 1:
        raise InvalidArgumentError(
            "The lists of terms must be of equal length, one value per bond, got "
            + ", ".join(f"{length} for {name}" for name, length in lengths.items())
            + ". A single value applies to every bond."
        )
    count = max(lengths.values(), default=1)
    table = pd.DataFrame(
        {name: np.broadcast_to(array, count) for name, array in values.items()},
        index=pd.RangeIndex(1, count + 1, name="Bond"),
    )

    # Rates are decimals: a coupon or yield of 1 or more is almost surely a percentage (4 for 4%).  # noqa: E501
    checks = {
        "coupon_rate": (
            table["coupon_rate"].between(0, 1, inclusive="left"),
            "at least 0 and below 1, a decimal (0.04 for 4%)",
        ),
        "years_to_maturity": (
            table["years_to_maturity"] > 0,
            "above 0, as a matured bond has no cash flows left",
        ),
        "frequency": (
            (table["frequency"] >= 1)
            & (table["frequency"] == table["frequency"].round()),
            "a whole number of payments a year of at least 1 (2 for semi-annual coupons)",
        ),
        "par_value": (table["par_value"] > 0, "above 0"),
    }
    if price is None:
        checks["yield_to_maturity"] = (
            table["yield_to_maturity"].between(-1, 1, inclusive="neither"),
            "between -1 and 1, a decimal (0.045 for 4.5%)",
        )
    else:
        checks["price"] = (
            table["price"] > 0,
            "above 0, the clean price per 100 of par",
        )
    for name, (valid, requirement) in checks.items():
        if not valid.all():
            raise InvalidArgumentError(
                f"{name} must be {requirement}, not {float(table.loc[~valid, name].iloc[0])!r}. "
                f"Please pass a valid {name}."
            )
    table["frequency"] = table["frequency"].astype(int)

    return table


# The bond calculators price per 100 of par with coupons twice a year, as US Treasuries and
# corporate bonds pay them.
PAR_VALUE = 100

FREQUENCY = bond_data_model.FREQUENCY

# The maturities of the benchmark Treasuries, those the Treasury auctions notes (up to ten
# years) and bonds of.
TREASURY_BENCHMARKS = (2, 3, 5, 7, 10, 20, 30)

# The Treasuries whose payments are known today, which a dedicated portfolio can be built from.
FIXED_PAYMENT_TYPES = ("Bill", "Note", "Bond")

# The smallest amount of a Treasury that can be bought and traded, in par.
TREASURY_DENOMINATION = 100

# What the bond calculators show of every bond before its measures.
BOND_COLUMNS = ["Issuer", "Security Type", "Coupon", "Maturity", "Price", "Price Date"]

# The measures of a bond at its yield to maturity, by column name.
YIELD_MEASURES = {
    "Macaulay's Duration": bond_model.get_macaulays_duration,
    "Modified Duration": bond_model.get_modified_duration,
    "Effective Duration": bond_model.get_effective_duration,
    "Dollar Duration": bond_model.get_dollar_duration,
    "DV01": bond_model.get_dv01,
    "Convexity": bond_model.get_convexity,
}

DURATION_TYPES = {
    "macaulay": "Macaulay's Duration",
    "modified": "Modified Duration",
    "effective": "Effective Duration",
    "dollar": "Dollar Duration",
}


@filter_shown_columns
@track_sources
class BondsFixedIncome(MarketsFixedIncome):
    """
    Bond analytics: present value, duration, yield to maturity, Z-spread, key rate durations, bucketed deltas, the parallel shift ladder, the Taylor price change, convexity, the bond equivalent yield, bond statistics and the analytics of a bond described by its terms.
    """

    def _select_bonds(
        self,
        bonds: list[str] | str | None,
        issuer: list[str] | str | None,
        etfs: list[str] | str | None,
        maturity_start: str | None,
        maturity_end: str | None,
        date: str | None,
    ) -> pd.DataFrame:
        """
        The bonds the bond calculators work on, with their terms and market price.

        Treasuries (a CUSIP starting with 912, or its US912 ISIN) come from
        the Treasury securities, every other bond from the bond universe, which an issuer
        or a set of bond ETFs selects as well. Without any of these the benchmark Treasuries
        are used: per maturity of `TREASURY_BENCHMARKS` the note (up to ten years) or bond
        maturing closest to that many years after the price date, the issue the latest
        auction of that maturity sold or one that matures a few months earlier. With only a
        maturity range every fixed-coupon Treasury (bills, notes and bonds) maturing within
        it is used instead.

        Args:
            bonds (list[str] | str | None): CUSIPs or ISINs.
            issuer (list[str] | str | None): Part of the issuer names, see the bond universe.
            etfs (list[str] | str | None): The bond ETFs to read bonds from, see the bond universe.
            maturity_start (str | None): The earliest maturity (YYYY-MM-DD).
            maturity_end (str | None): The latest maturity (YYYY-MM-DD).
            date (str | None): The day of the Treasury prices, see the Treasury securities.

        Returns:
            pd.DataFrame: One row per bond, indexed by CUSIP (Treasuries) or ISIN, with the
            Issuer, Security Type, Coupon, Maturity, Price, Price Date, Years to Maturity
            and Yield to Maturity, unrounded.
        """
        identifiers = [value.upper() for value in helpers.split_values(bonds)]
        treasury_ids = [
            cusip
            for value in identifiers
            if (cusip := fixedincome_helpers.treasury_cusip(value))
        ]
        other_ids = [
            value
            for value in identifiers
            if fixedincome_helpers.treasury_cusip(value) is None
        ]
        use_universe = bool(other_ids) or issuer is not None or etfs is not None

        selections = []
        if use_universe:
            universe = self.get_bond_universe(
                etfs=etfs,
                issuer=issuer,
                maturity_start=maturity_start,
                maturity_end=maturity_end,
                bonds=other_ids or None,
                rounding=10,
            )
            if not isinstance(universe, pd.DataFrame) or universe.empty:
                raise ValueError(
                    "No bond in the bond ETF holdings matches the bonds, issuer and "
                    "maturities given."
                )
            selections.append(universe.assign(**{"Security Type": "Corporate"}))

        if treasury_ids or not use_universe:
            # Floating rate notes reset their coupon every week and are left out, so their
            # terms and index rates are not retrieved.
            treasuries = self.get_treasury_securities(
                date=date,
                security_type=["Bill", "Note", "Bond", "TIPS"],
                bonds=treasury_ids or None,
                rounding=10,
            )
            if not isinstance(treasuries, pd.DataFrame) or treasuries.empty:
                raise ValueError(
                    "No Treasury prices are available for the bonds and date given."
                )
            missing = [cusip for cusip in treasury_ids if cusip not in treasuries.index]
            if missing:
                logger.info(
                    "Left out %s: no fixed-rate Treasury is priced under that CUSIP "
                    "(floating rate notes reset their coupon every week).",
                    ", ".join(missing),
                )
            maturities = pd.to_datetime(treasuries["Maturity"])
            if maturity_start is not None:
                treasuries = treasuries[maturities >= pd.Timestamp(maturity_start)]
            if maturity_end is not None:
                treasuries = treasuries[
                    pd.to_datetime(treasuries["Maturity"]) <= pd.Timestamp(maturity_end)
                ]
            if not treasury_ids:
                treasuries = treasuries[
                    treasuries["Security Type"].isin(["Bill", "Note", "Bond"])
                ]
                if maturity_start is None and maturity_end is None:
                    treasuries = _benchmark_treasuries(treasuries)
            if treasuries.empty:
                raise ValueError("No Treasury matches the bonds and maturities given.")
            selections.append(treasuries.assign(Issuer="United States Treasury"))

        selection = pd.concat(selections)
        selection.index.name = "Bond"
        selection["Coupon"] = selection["Coupon"].fillna(0.0)
        selection["Years to Maturity"] = [
            (
                # A bill pays no coupon. Its years to maturity count the year its yield
                # is quoted on, so that the yield prices it back.
                (pd.Timestamp(maturity) - pd.Timestamp(price_date)).days
                / days_in_year_after(price_date)
                if security_type == "Bill"
                # A bond that matured by its price date has no years left.
                else (
                    np.nan
                    if pd.Timestamp(maturity) <= pd.Timestamp(price_date)
                    else bond_data_model.get_years_to_maturity(
                        pd.Timestamp(price_date).date(),
                        pd.Timestamp(maturity).date(),
                        day_count=(
                            "30/360" if security_type == "Corporate" else "act/act"
                        ),
                    )
                )
            )
            for security_type, maturity, price_date in zip(
                selection["Security Type"],
                selection["Maturity"],
                selection["Price Date"],
                strict=True,
            )
        ]

        return selection[
            [
                "Issuer",
                "Security Type",
                "Coupon",
                "Maturity",
                "Price",
                "Price Date",
                "Years to Maturity",
                "Yield to Maturity",
            ]
        ]

    def _bond_spot_curves(
        self, selection: pd.DataFrame, coupon_grid: bool = True
    ) -> dict[str, pd.Series]:
        """
        The Treasury zero-coupon curve of every price date of the bonds, compounded twice
        a year like the coupons, so that `bond_model` discounts with it directly. It holds
        the zero rate of every coupon date, on which each par bond of the par yield curve
        prices at par, see `_latest_zero_curve`.

        Args:
            selection (pd.DataFrame): The bonds, see _select_bonds.
            coupon_grid (bool): Whether the curves hold every coupon date or only the
                maturities the Treasury quotes, the key rates. Defaults to True.

        Returns:
            dict[str, pd.Series]: The spot rates by maturity in years, per price date.
        """
        curves = {}
        for price_date in selection["Price Date"].unique():
            zero_curve = self._latest_zero_curve(
                "United States", str(price_date), coupon_grid
            )
            curves[price_date] = FREQUENCY * ((1 + zero_curve) ** (1 / FREQUENCY) - 1)

        return curves

    @staticmethod
    def _bond_table(
        selection: pd.DataFrame, measures: pd.DataFrame, rounding: int | None
    ) -> pd.DataFrame:
        """
        The bonds' description followed by the measures calculated for them.

        Args:
            selection (pd.DataFrame): The bonds, see _select_bonds.
            measures (pd.DataFrame): The measures, with the same index.
            rounding (int | None): The number of decimals to round to.

        Returns:
            pd.DataFrame: The Issuer, Security Type, Coupon, Maturity, Price and Price Date,
            then the measures.
        """
        table = pd.concat([selection[BOND_COLUMNS], measures], axis=1)

        return apply_rounding(table, rounding)

    @handle_errors
    def collect_bond_statistics(
        self,
        bonds: list[str] | str | None = None,
        issuer: list[str] | str | None = None,
        etfs: list[str] | str | None = None,
        maturity_start: str | None = None,
        maturity_end: str | None = None,
        date: str | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Collect the statistics of individual bonds from their market price: the yield to
        maturity, current yield, the Macaulay, modified, effective and dollar duration, DV01
        and convexity, plus the present value on the Treasury zero-coupon curve and the
        Z-spread over it.

        Bond statistics describe what a bond yields at its market price and how its price
        responds to a change in yields. They cover US Treasuries, priced daily by the U.S.
        Treasury in FedInvest, and US corporate bonds, taken from the holdings of bond ETFs.
        Without a choice of bonds the statistics are those of the benchmark Treasuries: the note
        or bond maturing closest to 2, 3, 5, 7, 10, 20 and 30 years after the price date, which is
        the latest issue of that maturity or one that matures a few months earlier.

        The fields are the years to maturity, accrued interest, yield to maturity (compounded twice a year), current
        yield, Macaulay, modified, effective and dollar duration, DV01 (per 100 of par), convexity, present value and
        Z-spread.

        The sums run over the remaining payment times t in years, with coupons of $$100 * Coupon / 2$$
        and the principal repaid with the last coupon. The formula for the bond statistics is as follows:

        - PV(t) = Cash Flow(t) / (1 + YTM / 2)^(2 * t)
        - Dirty Price = sum(PV(t))
        - Macaulay Duration = sum(t * PV(t)) / Dirty Price
        - Effective Duration = (Dirty Price(YTM - 0.01) - Dirty Price(YTM + 0.01)) / (2 * Dirty Price * 0.01)
        - DV_01 = (Price(YTM - 0.0001) - Price(YTM + 0.0001)) / 2
        - Convexity = (Dirty Price(YTM + 0.0001) + Dirty Price(YTM - 0.0001) - 2 * Dirty Price) / (Dirty Price * 0.0001^2)
        - Price = sum(Cash Flow(t) / (1 + (Spot Rate(t) + Z Spread) / 2)^(2 * t)) - Accrued Interest

        Where the Dirty Price is the Price plus the Accrued Interest, the Z Spread is the spread that solves the
        equation of the Price and $$DV_01$$ is the DV01. The Present Value is the right-hand side of that equation
        with a Z Spread of 0, and the Current Yield is the annual coupon divided by the price, the Modified Duration
        Macaulay's duration divided by 1 + YTM / 2 and the Dollar Duration the Modified Duration times the Dirty
        Price, divided by 100. Spot $$Rate(t)$$ is the Treasury zero-coupon rate, restated from annual to semi-annual
        compounding, interpolated linearly between the bills and the half-yearly coupon dates of the bootstrap, on
        which every par bond of the par yield curve prices at par.

        TIPS are priced on their inflation-adjusted principal, so their yield is a real yield and they have no present
        value or Z-spread on the nominal curve.

        Also known as: bond data, fixed income statistics, bond analytics.

        Referenced against:
        - QuantLib, BondFunctions.duration: https://www.quantlib.org/reference/struct_quant_lib_1_1_bond_functions.html
        - QuantLib, BondFunctions.convexity: https://www.quantlib.org/reference/struct_quant_lib_1_1_bond_functions.html

        Shares similar logic:
        - QuantLib, BondFunctions.zSpread: https://www.quantlib.org/reference/struct_quant_lib_1_1_bond_functions.html

        Args:
            bonds (list[str] | str | None, optional): CUSIPs or ISINs, a list or a
                comma-separated string. Treasuries (CUSIPs starting with 912) come from
                FedInvest, other bonds from the bond ETF holdings. Defaults to None.
            issuer (list[str] | str | None, optional): Part of an issuer's name, such as
                "Apple", to select its bonds from the bond ETF holdings. Defaults to None.
            etfs (list[str] | str | None, optional): The bond ETFs whose holdings to select
                bonds from, see the bond universe. Defaults to None, which reads LQD, IGSB
                and USHY when bonds other than Treasuries or an issuer are given.
            maturity_start (str | None, optional): The earliest maturity (YYYY-MM-DD).
                Defaults to None.
            maturity_end (str | None, optional): The latest maturity (YYYY-MM-DD). Defaults
                to None.
            date (str | None, optional): The day of the Treasury prices (YYYY-MM-DD). The
                bond ETF holdings are always the latest. Defaults to None, the latest day
                with prices.
            rounding (int | None, optional): The number of decimals to round the results
                to. Defaults to None, which uses the rounding of the class.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: One row per bond, indexed by CUSIP (Treasuries) or ISIN, with the
            Issuer, Security Type, Coupon, Maturity, Price, Price Date and the statistics.

        Notes:
        - Treasuries come from the Treasury's daily FedInvest prices (as in the Treasury securities), corporate bonds
          from the holdings of bond ETFs (as in the bond universe). With only a maturity range the statistics are
          those of every bill, note and bond maturing within it. Floating rate notes are left out.
        - Spot $$Rate(t)$$ is the zero-coupon rate of the zero coupon curve and the bill yield that of
          the bond equivalent yield.
        - For a bond described by its coupon, maturity and yield or price, the bond analytics gives these statistics
          (apart from the curve measures, which `bond_model.get_bond_price_from_curve` and `bond_model.get_z_spread`
          give).
        - Bills pay no coupon and their yield is the bond-equivalent yield, simple interest up to half a year, so their
          durations and convexity follow from that pricing: a modified duration of $$t / (1 + YTM * t)$$ up to half a year
          rather than $$t / (1 + YTM / 2)$$.
        - The fields of the bond statistics:
          - Years to Maturity: counted on the bond's actual coupon dates, in actual days
              for Treasuries (actual/actual) and on the 30/360 Bond Basis for corporate
              bonds; a bill counts its days on the year following the price date (365 or 366 days).
          - Accrued Interest: the coupon earned since the previous coupon date.
          - Yield to Maturity: the rate that discounts the coupons and principal to the
              price plus the accrued interest, compounded twice a year.
          - Current Yield: the annual coupon divided by the price.
          - Macaulay's Duration: the weighted average time to receive the cash flows.
          - Modified Duration: Macaulay's duration divided by 1 + YTM / 2.
          - Effective Duration: the price change of a 1% move in the yield up and down.
          - Dollar Duration: the modified duration times the full price, divided by 100.
          - DV01: the price change, per 100 of par, of a one basis point move in the yield.
          - Convexity: the second derivative of the price to the yield, divided by the price.
          - Present Value: the clean price of the cash flows discounted with the Treasury
              zero-coupon curve of the price date.
          - Z-Spread: the spread over that zero-coupon curve that prices the bond at its
              market price.

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome()

        statistics = fixedincome.collect_bond_statistics(date="2026-11-05")

        statistics.iloc[[0, 2, 4, 6]].loc[:, "Maturity":].T
        ```

        Which returns:

        |                     | 91282CRU7   | 91282CRT0   | 91282CRF0   | 912810UW6   |
        |:--------------------|:------------|:------------|:------------|:------------|
        | Maturity            | 2028-10-31  | 2031-10-31  | 2036-08-15  | 2056-08-15  |
        | Price               | 100.3125    | 100.6875    | 98.4375     | 98.125      |
        | Price Date          | 2026-11-05  | 2026-11-05  | 2026-11-05  | 2026-11-05  |
        | Years to Maturity   | 1.9862      | 4.9862      | 9.7772      | 29.7772     |
        | Accrued Interest    | 0.0639      | 0.0656      | 1.0306      | 1.142       |
        | Yield to Maturity   | 0.0446      | 0.0459      | 0.0483      | 0.0525      |
        | Current Yield       | 0.0461      | 0.0472      | 0.047       | 0.0522      |
        | Macaulay's Duration | 1.9195      | 4.4973      | 7.8771      | 15.2706     |
        | Modified Duration   | 1.8777      | 4.3963      | 7.6914      | 14.8801     |
        | Effective Duration  | 1.8779      | 4.3985      | 7.7036      | 15.0246     |
        | Dollar Duration     | 1.8847      | 4.4294      | 7.6505      | 14.7715     |
        | DV01                | 0.0188      | 0.0443      | 0.0765      | 0.1477      |
        | Convexity           | 4.5145      | 22.7527     | 71.6857     | 333.2043    |
        | Present Value       | 100.3147    | 100.7083    | 98.4039     | 98.098      |
        | Z-Spread            | 0.0         | 0.0         | 0.0         | 0.0         |
        """
        selection = self._select_bonds(
            bonds, issuer, etfs, maturity_start, maturity_end, date
        )
        curves = self._bond_spot_curves(selection)

        statistics = {}
        for bond, row in selection.iterrows():
            terms = _bond_terms(row)
            yield_to_maturity = row["Yield to Maturity"]
            statistics[bond] = {
                "Years to Maturity": terms["years_to_maturity"],
                "Accrued Interest": bond_model.get_accrued_interest(**terms),
                "Yield to Maturity": yield_to_maturity,
                "Current Yield": bond_model.get_current_yield(
                    par_value=PAR_VALUE,
                    coupon_rate=terms["coupon_rate"],
                    bond_price=row["Price"],
                ),
                **_yield_measures(row, terms, yield_to_maturity),
                **_curve_measures(row, terms, curves[row["Price Date"]]),
            }

        return self._bond_table(
            selection,
            pd.DataFrame.from_dict(statistics, orient="index"),
            rounding if rounding is not None else self._rounding,
        )

    @handle_errors
    def get_present_value(
        self,
        bonds: list[str] | str | None = None,
        issuer: list[str] | str | None = None,
        etfs: list[str] | str | None = None,
        maturity_start: str | None = None,
        maturity_end: str | None = None,
        date: str | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the present value of individual bonds: what their coupons and principal
        are worth when discounted with the Treasury zero-coupon curve of the price date,
        next to the price they trade at.

        The present value of a bond is what its coupons and principal are worth when each is discounted at the Treasury
        zero-coupon rate of its own payment date. For a Treasury the present value and the market price differ by how
        far the issue trades off the curve. For a corporate bond the present value is the price it would have without
        any credit or liquidity risk, and the gap with its price is what the Z-spread measures. It answers what a bond
        is worth on the risk-free curve, the starting point for asking why it trades where it does.

        The present value is the clean price: the remaining coupons and the face value discounted on the Treasury
        zero-coupon curve, less the accrued interest. The formula for the present value is as follows:

        - Dirty Price = sum(i=1..n, C / (1 + s(t_i) / 2)^(2 * t_i)) + F / (1 + s(t_n) / 2)^(2 * t_n)
        - Accrued Interest = C * a
        - Present Value = Dirty Price - Accrued Interest

        Where C is the half-yearly coupon (100 * coupon / 2), F the face value of 100, n the number of remaining
        coupons, $$t_i$$ the time of the i-th payment in years on the bond's coupon dates, a the elapsed fraction of the
        current coupon period (0 on a coupon date) and $$s(t)$$ the zero-coupon rate at t years from the zero coupon curve
        on the price date, on semi-annual compounding.

        A corporate bond trades below its present value, as investors want compensation for default and illiquidity; the
        larger the gap, the more the market charges for the issuer's risk. A Treasury that trades above its present
        value is in demand (often the most recently auctioned issue, or one that is cheap to deliver into a futures
        contract), one that trades below it is cheap against the curve, which relative value traders look for. Compare
        the present value with the price shown next to it, and the gap across bonds of the same issuer.

        For more information, see the following book:

        - Tuckman, B. and Serrat, A. (2022). "Fixed Income Securities: Tools for Today's Markets." Wiley, 4th edition.

        Also known as: PV, theoretical price.

        Referenced against:
        - QuantLib, DiscountingBondEngine: https://www.quantlib.org/reference/class_quant_lib_1_1_discounting_bond_engine.html

        Data source:
        - U.S. Department of the Treasury, Bureau of the Fiscal Service, FedInvest security prices
          (selectSecurityPriceDate):
          https://www.treasurydirect.gov/GA-FI/FedInvest/selectSecurityPriceDate
        - FinancialModelingPrep, ETF & Fund Holdings (etf/holdings):
          https://site.financialmodelingprep.com/developer/docs/stable/holdings
        - U.S. Department of the Treasury, Daily Treasury Par Yield Curve Rates (par-yield-curve-rates):
          https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView?type=daily_treasury_yield_curve

        Args:
            bonds (list[str] | str | None, optional): CUSIPs or ISINs, see
                the bond statistics. Defaults to None.
            issuer (list[str] | str | None, optional): Part of an issuer's name, such as
                "Apple". Defaults to None.
            etfs (list[str] | str | None, optional): The bond ETFs to select bonds from,
                see the bond universe. Defaults to None.
            maturity_start (str | None, optional): The earliest maturity (YYYY-MM-DD).
                Defaults to None.
            maturity_end (str | None, optional): The latest maturity (YYYY-MM-DD). Defaults
                to None.
            date (str | None, optional): The day of the Treasury prices (YYYY-MM-DD).
                Defaults to None, the latest day with prices.
            rounding (int | None, optional): The number of decimals to round the results
                to. Defaults to None, which uses the rounding of the class.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: One row per bond with the Issuer, Security Type, Coupon, Maturity,
            Price, Price Date and Present Value (per 100 of par).

        Notes:
        - The bonds are selected as in the bond statistics: Treasuries by CUSIP from FedInvest, other bonds from
          the bond ETF holdings and, without bonds or an issuer, the benchmark Treasuries.
        - To price terms of your own, use `bond_model.get_bond_price` (at one yield) or
          `bond_model.get_bond_price_from_curve` (on a curve).
        - Related measures: the Z-spread.
        - The zero-coupon rates are restated from annual to semi-annual compounding and interpolated linearly between
          the bills and the half-yearly coupon dates of the bootstrap. Each payment is discounted at its own rate rather
          than at one yield, so the price reflects the shape of the curve. TIPS are left out, since their
          inflation-linked payments can't be discounted on the nominal curve.
        - The present value depends on the curve: the zero-coupon curve is bootstrapped from par yields of the most
          recently auctioned Treasuries and interpolated between them, so a bond whose payments fall between nodes is
          valued with interpolated rates, and small differences of a few cents per 100 can come from the curve rather
          than from the bond. Calls, puts and sinking funds are ignored, so a callable bond's present value is that of a
          bond that runs to maturity, too high when the call is likely. The yield to maturity, the Z-spread and the
          duration of the same module build on the same cash flows.

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome()

        present_values = fixedincome.get_present_value(date="2026-11-05")

        present_values[["Coupon", "Maturity", "Price", "Present Value"]]
        ```

        Which returns:

        |           |   Coupon | Maturity   |    Price |   Present Value |
        |:----------|---------:|:-----------|---------:|----------------:|
        | 91282CRU7 |   0.0462 | 2028-10-31 | 100.312  |        100.315  |
        | 91282CLR0 |   0.0412 | 2029-10-31 |  98.875  |         98.8812 |
        | 91282CRT0 |   0.0475 | 2031-10-31 | 100.688  |        100.708  |
        | 91282CRV5 |   0.0488 | 2033-10-31 | 101.062  |        101.04   |
        | 91282CRF0 |   0.0462 | 2036-08-15 |  98.4375 |         98.4039 |
        | 912810RU4 |   0.0288 | 2046-11-15 |  70.0312 |         69.9481 |
        | 912810UW6 |   0.0512 | 2056-08-15 |  98.125  |         98.098  |
        """
        selection = self._select_bonds(
            bonds, issuer, etfs, maturity_start, maturity_end, date
        )
        curves = self._bond_spot_curves(selection)
        present_values = {
            bond: _curve_measures(row, _bond_terms(row), curves[row["Price Date"]])[
                "Present Value"
            ]
            for bond, row in selection.iterrows()
        }

        return self._bond_table(
            selection,
            pd.Series(present_values, name="Present Value", dtype=float),
            rounding if rounding is not None else self._rounding,
        )

    @handle_errors
    def get_duration(
        self,
        method: str = "modified",
        bonds: list[str] | str | None = None,
        issuer: list[str] | str | None = None,
        etfs: list[str] | str | None = None,
        maturity_start: str | None = None,
        maturity_end: str | None = None,
        date: str | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the duration of individual bonds at their yield to maturity: how sensitive the price of each bond
        is to a change in its yield, or how long on average its cash flows take to arrive.

        Duration sums up the interest rate risk of a bond in one number. A bond's price is the present value of its
        coupons and principal, so when yields rise the price falls, and it falls further the later the cash flows
        arrive. Duration measures that lateness, or equivalently the sensitivity of the price to the yield, which makes
        bonds with different coupons and maturities comparable and lets a portfolio's interest rate risk be added up
        and hedged. All duration measures here are taken at the bond's yield to maturity, the one rate that discounts
        its cash flows to its market price, compounded twice a year (the bond-equivalent yield the Treasury and US
        corporate bond markets quote). Every duration is a first-order measure: it treats the price-yield relation as a
        straight line, so it understates the price for large yield moves in either direction, which convexity corrects,
        and it assumes the cash flows are fixed.

        The Macaulay Duration is the weighted average time until the bond's cash flows arrive, each weighted by its
        present value as a share of the price. Macaulay (1938) introduced it to compare the length of bonds with
        different coupons, as the maturity alone ignores that a high coupon returns much of the money early.

        The formula for the Macaulay Duration starts by discounting every remaining cash flow $$CF_t$$, paid t years from
        today, at the yield to maturity YTM, compounded twice a year:

        - PV_t = CF_t / (1 + YTM / 2)^(2 * t)

        These present values add up to the dirty price, the market price plus the accrued interest:

        - Dirty Price = sum(PV_t)

        The Macaulay Duration is then the average payment time t, weighted by each cash flow's share of that price:

        - Macaulay Duration = sum(t * PV_t) / Dirty Price

        Where the cash flows $$CF_t$$ are the coupons, 100 times the annual coupon rate divided by 2 per half year,
        and the principal of 100 repaid with the last coupon, on the bond's actual coupon dates. It is measured in
        years and never exceeds the maturity: a zero-coupon bond's Macaulay Duration equals its maturity, and the
        higher the coupon, the shorter the duration.

        A Macaulay Duration of 8 means the cash flows arrive on average 8 years out. The higher it is, the more the
        price moves with the yield (the Modified Duration measures by how much), and a higher coupon shortens it. It
        is also the holding period over which a parallel shift in yields leaves the bond's return about unchanged,
        which is why it is the target of immunisation.

        The Modified Duration is the percentage change in the bond's price for a change in its yield. Hicks (1939)
        showed that the elasticity of the price with respect to one plus the yield equals the Macaulay Duration;
        dividing that by one plus the per-period yield gives the derivative with respect to the yield itself, which
        turns the Macaulay Duration from a time into a price sensitivity.

        The formula for the Modified Duration divides the Macaulay Duration, the present-value weighted average time
        until the cash flows arrive, by one plus the per-period yield, the yield to maturity YTM, compounded twice a
        year, divided by the two coupon periods of a year:

        - Modified Duration = Macaulay Duration / (1 + YTM / 2)

        This equals minus the derivative of the dirty price with respect to the yield, divided by the dirty price.
        Modified duration is the first estimate of interest rate risk: a Modified Duration of 7 means the price falls
        by about 7% if the yield rises by one percentage point, and rises by about as much if it falls. The estimate
        worsens for larger moves, and it holds only for a bond whose cash flows do not change with the yield.

        The Effective Duration measures the same percentage sensitivity by repricing the bond with its yield shifted
        down and up, rather than from the formula of a fixed set of cash flows (Fabozzi, 2007). Here the bond's own
        fixed cash flows are repriced at the shifted yield to maturity. For a bond whose cash flows depend on rates, such
        as a callable bond or a mortgage-backed security, the effective duration is instead found by repricing with a
        model of the embedded option, which this measure does not include.

        The formula for the Effective Duration is as follows:

        - Effective Duration = (Dirty Price(YTM - 0.01) - Dirty Price(YTM + 0.01)) / (2 * Dirty Price * 0.01)

        Where Dirty Price is the price plus the accrued interest, Dirty Price(YTM - 0.01) and Dirty Price(YTM + 0.01)
        the dirty prices with the yield to maturity YTM, compounded twice a year, lowered and raised by one percentage
        point, and 0.01 that shift. Shifting the yield in both directions cancels most of the curvature of the
        price-yield relation, so for a bond with fixed cash flows the Effective Duration lies close to the Modified
        Duration; the gap grows with the convexity of the bond. It reads the same way: an Effective Duration of 7 means
        a price change of about 7% for a one percentage point move in the yield.

        The Dollar Duration is the price change, in currency per 100 of face value, for a one percentage point change in
        the yield (Fabozzi, 2007). Where the other measures are percentages of the price, it is an amount, so the
        Dollar Durations of positions add up to the interest rate risk of a portfolio and size a hedge.

        The formula for the Dollar Duration is as follows:

        - Dollar Duration = Modified Duration * Dirty Price / 100

        Where the Modified Duration is the percentage price change for a change in the yield to maturity, compounded
        twice a year, and the Dirty Price the price plus the accrued interest per 100 of face value. A Dollar Duration
        of 7 means the price of 100 of face value changes by about 7 for a one percentage point move in the yield; one
        hundredth of it is the price value of a basis point (PVBP), close to the DV01. Like the Modified Duration it is
        a first-order estimate that worsens for larger moves.

        For more information, see the following sources:

        - Macaulay Duration: Macaulay, F.R. (1938). "Some Theoretical Problems Suggested by the Movements of Interest
        Rates, Bond Yields and Stock Prices in the United States Since 1856." National Bureau of Economic Research.
        - Modified Duration: Hicks, J.R. (1939). "Value and Capital." Oxford University Press.
        - Effective Duration, Dollar Duration: Fabozzi, F.J. (2007). "Fixed Income Analysis." 2nd edition, CFA
        Institute Investment Series, Wiley.

        Also known as:
        - Macaulay Duration: Macaulay's duration, weighted average time to cash flows
        - Modified Duration: adjusted duration, volatility of a bond
        - Effective Duration: approximate modified duration
        - Dollar Duration: money duration

        Referenced against:
        - QuantLib, BondFunctions.duration (Modified Duration, Macaulay Duration): https://www.quantlib.org/reference/struct_quant_lib_1_1_bond_functions.html

        Args:
            method (str, optional): The duration measure. Options are: "modified" (Modified Duration, the
                percentage sensitivity), "macaulay" (Macaulay Duration, the weighted average time),
                "effective" (Effective Duration, from repricing at shifted yields), "dollar" (Dollar Duration,
                per 100 of face value). Defaults to "modified".
            bonds (list[str] | str | None, optional): CUSIPs or ISINs, see
                the bond statistics. Defaults to None.
            issuer (list[str] | str | None, optional): Part of an issuer's name, such as
                "Apple". Defaults to None.
            etfs (list[str] | str | None, optional): The bond ETFs to select bonds from,
                see the bond universe. Defaults to None.
            maturity_start (str | None, optional): The earliest maturity (YYYY-MM-DD).
                Defaults to None.
            maturity_end (str | None, optional): The latest maturity (YYYY-MM-DD). Defaults
                to None.
            date (str | None, optional): The day of the Treasury prices (YYYY-MM-DD).
                Defaults to None, the latest day with prices.
            rounding (int | None, optional): The number of decimals to round the results
                to. Defaults to None, which uses the rounding of the class.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: One row per bond with the Issuer, Security Type, Coupon, Maturity,
            Price, Price Date and the duration (in years, or per 100 of par for the dollar
            duration).

        Notes:
        - The bonds are selected as in the bond statistics, and the yield to maturity is that of
        the yield to maturity, compounded twice a year. The time t of each cash flow is in years on the bond's
        actual coupon dates.
        - A Treasury bill pays once, at maturity, and is priced on its bond-equivalent yield, simple interest up to
        half a year, rather than as a semi-annual bond: its Macaulay Duration is its maturity t (days to maturity
        divided by the 365 or 366 days following the price date) and its Modified
        Duration $$t / (1 + YTM * t)$$ up to half a year.
        - The Macaulay Duration is returned in the column "Macaulay's Duration".
        - The Effective Duration shifts the yield to maturity by 0.01 down and up. It reprices the fixed cash flows,
        so for a callable bond it does not include the embedded option, which needs a model that values the option.
        - The convexity is the second-order correction; the DV01 is part of
        the bond statistics. For a bond described by its terms, use the bond analytics.

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome()

        durations = fixedincome.get_duration(date="2026-11-05")

        durations[["Security Type", "Coupon", "Maturity", "Price", "Modified Duration"]]
        ```

        Which returns:

        |           | Security Type   |   Coupon | Maturity   |    Price |   Modified Duration |
        |:----------|:----------------|---------:|:-----------|---------:|--------------------:|
        | 91282CRU7 | Note            |   0.0462 | 2028-10-31 | 100.312  |              1.8777 |
        | 91282CLR0 | Note            |   0.0412 | 2029-10-31 |  98.875  |              2.7748 |
        | 91282CRT0 | Note            |   0.0475 | 2031-10-31 | 100.688  |              4.3963 |
        | 91282CRV5 | Note            |   0.0488 | 2033-10-31 | 101.062  |              5.8687 |
        | 91282CRF0 | Note            |   0.0462 | 2036-08-15 |  98.4375 |              7.6914 |
        | 912810RU4 | Bond            |   0.0288 | 2046-11-15 |  70.0312 |             13.6289 |
        | 912810UW6 | Bond            |   0.0512 | 2056-08-15 |  98.125  |             14.8801 |
        """
        method = method.lower()
        check_option("method", method, DURATION_TYPES)
        name = DURATION_TYPES[method]
        selection = self._select_bonds(
            bonds, issuer, etfs, maturity_start, maturity_end, date
        )
        durations = {
            bond: _yield_measures(row, _bond_terms(row), row["Yield to Maturity"])[name]
            for bond, row in selection.iterrows()
        }

        return self._bond_table(
            selection,
            pd.Series(durations, name=name, dtype=float),
            rounding if rounding is not None else self._rounding,
        )

    @handle_errors
    def get_convexity(
        self,
        bonds: list[str] | str | None = None,
        issuer: list[str] | str | None = None,
        etfs: list[str] | str | None = None,
        maturity_start: str | None = None,
        maturity_end: str | None = None,
        date: str | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the convexity of individual bonds at their yield to maturity: how much the duration of each bond
        changes with its yield, the curvature of the price-yield relation that duration leaves out.

        Convexity is the second-order measure of a bond's interest rate risk. Duration treats the relation between the
        price and the yield as a straight line, while the true relation curves upwards: when yields fall the price
        rises by more than duration predicts, and when yields rise it falls by less. Convexity measures that curvature,
        so a bond with more convexity gains more and loses less for the same move in yields, and the duration of a
        portfolio holds over a wider range of yields. Redington (1952) made it the second condition of immunisation:
        assets whose convexity exceeds that of the liabilities they match keep their surplus for a small parallel
        shift in either direction. Convexity grows with the maturity and is larger for low coupons and low yields, as
        more of the value sits in distant cash flows.

        The convexity is measured at the bond's yield to maturity, compounded twice a year, by repricing the bond one
        basis point below and above it, which is the effective convexity of Fabozzi (2007) and equals the second
        derivative of the price to the yield divided by the price for a bond with fixed cash flows. The formula is
        as follows:

        - Convexity = (Dirty Price(YTM + 0.0001) + Dirty Price(YTM - 0.0001) - 2 * Dirty Price) / (Dirty Price * 0.0001^2)

        Where Dirty Price is the market price plus the accrued interest per 100 of face value and Dirty Price(YTM +
        0.0001) and Dirty Price(YTM - 0.0001) the dirty prices with the yield to maturity YTM raised and lowered by
        one basis point. It is the second term of the Taylor estimate of the price change for a change $$Delta y$$ in
        the yield:

        - Price Change = -Modified Duration * Delta y + 0.5 * Convexity * Delta y^2

        A Convexity of 80 adds $$0.5 * 80 * 0.01^2 = 0.4$$% to the price change of a one percentage point move in either
        direction, on top of what the Modified Duration gives.

        For more information, see the following sources:

        - Redington, F.M. (1952). "Review of the Principles of Life-office Valuations." Journal of the Institute of
        Actuaries, 78(3), 286-340.
        - Fabozzi, F.J. (2007). "Fixed Income Analysis." 2nd edition, CFA Institute Investment Series, Wiley.

        Also known as: bond convexity, effective convexity, second-order price sensitivity.

        Referenced against:
        - QuantLib, BondFunctions.convexity: https://www.quantlib.org/reference/struct_quant_lib_1_1_bond_functions.html

        Args:
            bonds (list[str] | str | None, optional): CUSIPs or ISINs, see
                the bond statistics. Defaults to None.
            issuer (list[str] | str | None, optional): Part of an issuer's name, such as
                "Apple". Defaults to None.
            etfs (list[str] | str | None, optional): The bond ETFs to select bonds from,
                see the bond universe. Defaults to None.
            maturity_start (str | None, optional): The earliest maturity (YYYY-MM-DD).
                Defaults to None.
            maturity_end (str | None, optional): The latest maturity (YYYY-MM-DD). Defaults
                to None.
            date (str | None, optional): The day of the Treasury prices (YYYY-MM-DD).
                Defaults to None, the latest day with prices.
            rounding (int | None, optional): The number of decimals to round the results
                to. Defaults to None, which uses the rounding of the class.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: One row per bond with the Issuer, Security Type, Coupon, Maturity,
            Price, Price Date and Convexity (in years squared).

        Notes:
        - The bonds are selected as in the bond statistics, and the yield to maturity is that of
        the yield to maturity, compounded twice a year.
        - A Treasury bill pays once, at maturity, and is priced on its bond-equivalent yield, simple interest up to
        half a year, so its convexity follows from that pricing: $$2 * t^2 / (1 + YTM * t)^2$$ up to half a year.
        - The convexity agrees with QuantLib's analytical BondFunctions.convexity to within about 1e-5 of its value;
        the difference is that of the one basis point repricing.
        - Related measures: the duration, the Taylor price change. For a bond described by its coupon, maturity and
        yield or price, use the bond analytics.

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome()

        convexity = fixedincome.get_convexity(date="2026-11-05")

        convexity[["Security Type", "Coupon", "Maturity", "Price", "Convexity"]]
        ```

        Which returns:

        |           | Security Type   |   Coupon | Maturity   |    Price |   Convexity |
        |:----------|:----------------|---------:|:-----------|---------:|------------:|
        | 91282CRU7 | Note            |   0.0462 | 2028-10-31 | 100.312  |      4.5145 |
        | 91282CLR0 | Note            |   0.0412 | 2029-10-31 |  98.875  |      9.2977 |
        | 91282CRT0 | Note            |   0.0475 | 2031-10-31 | 100.688  |     22.7527 |
        | 91282CRV5 | Note            |   0.0488 | 2033-10-31 | 101.062  |     40.7069 |
        | 91282CRF0 | Note            |   0.0462 | 2036-08-15 |  98.4375 |     71.6857 |
        | 912810RU4 | Bond            |   0.0288 | 2046-11-15 |  70.0312 |    241.459  |
        | 912810UW6 | Bond            |   0.0512 | 2056-08-15 |  98.125  |    333.204  |
        """
        selection = self._select_bonds(
            bonds, issuer, etfs, maturity_start, maturity_end, date
        )
        convexity = {
            bond: _yield_measures(row, _bond_terms(row), row["Yield to Maturity"])[
                "Convexity"
            ]
            for bond, row in selection.iterrows()
        }

        return self._bond_table(
            selection,
            pd.Series(convexity, name="Convexity", dtype=float),
            rounding if rounding is not None else self._rounding,
        )

    @handle_errors
    def get_yield_to_maturity(
        self,
        bonds: list[str] | str | None = None,
        issuer: list[str] | str | None = None,
        etfs: list[str] | str | None = None,
        maturity_start: str | None = None,
        maturity_end: str | None = None,
        date: str | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the yield to maturity of individual bonds from their market price: the internal rate of return of
        the bond, the discount rate that equates the present value of the bond's cash flows to its price.

        The yield to maturity (YTM) is the internal rate of return of a bond: the one discount rate that equates the
        present value of its coupons and principal to the price an investor pays. It is the return of a bond bought
        at this price and held to maturity, if every coupon is reinvested at the same yield and the issuer pays in
        full. The yield is a nominal annual rate compounded twice a year (bond-equivalent), as the Treasury and US
        corporate bond markets quote it.

        The formula for the yield to maturity is as follows, solved for YTM:

        - Price + C * a = sum(i=1..n, C / (1 + YTM / 2)^(2 * t_i)) + F / (1 + YTM / 2)^(2 * t_n)

        Where C is the half-yearly coupon (100 * coupon / 2), F the face value of 100, n the number of remaining coupons,
        $$t_i$$ the time of the i-th payment in years on the bond's coupon dates and a the elapsed fraction of the current
        coupon period (0 on a coupon date). The elapsed fraction is counted in actual days for Treasuries (actual/actual)
        and on the 30/360 Bond Basis for corporate bonds.

        The yield to maturity puts bonds of different prices and coupons on one rate, but it is one average rate for
        all cash flows: bonds with the same maturity but different coupons have different yields even when both are
        priced in line with the same spot curve, which the Z-spread accounts for. For callable bonds the yield to worst
        is quoted instead.

        Also known as: YTM, bond return to maturity, redemption yield.

        For more information, see the following books:

        - Fabozzi, F.J. (2016). "Bond Markets, Analysis, and Strategies." Pearson, 9th edition.
        - Tuckman, B. and Serrat, A. (2022). "Fixed Income Securities: Tools for Today's Markets." Wiley, 4th edition.

        Referenced against:
        - QuantLib, BondFunctions.yield: https://www.quantlib.org/reference/struct_quant_lib_1_1_bond_functions.html

        Data source:
        - U.S. Department of the Treasury, Bureau of the Fiscal Service, FedInvest security prices
          (selectSecurityPriceDate):
          https://www.treasurydirect.gov/GA-FI/FedInvest/selectSecurityPriceDate
        - FinancialModelingPrep, ETF & Fund Holdings (etf/holdings):
          https://site.financialmodelingprep.com/developer/docs/stable/holdings

        Args:
            bonds (list[str] | str | None, optional): CUSIPs or ISINs, see
                the bond statistics. Defaults to None.
            issuer (list[str] | str | None, optional): Part of an issuer's name, such as
                "Apple". Defaults to None.
            etfs (list[str] | str | None, optional): The bond ETFs to select bonds from,
                see the bond universe. Defaults to None.
            maturity_start (str | None, optional): The earliest maturity (YYYY-MM-DD).
                Defaults to None.
            maturity_end (str | None, optional): The latest maturity (YYYY-MM-DD). Defaults
                to None.
            date (str | None, optional): The day of the Treasury prices (YYYY-MM-DD).
                Defaults to None, the latest day with prices.
            rounding (int | None, optional): The number of decimals to round the results
                to. Defaults to None, which uses the rounding of the class.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: One row per bond with the Issuer, Security Type, Coupon, Maturity,
            Price, Price Date and Yield to Maturity (decimal).

        Notes:
        - The yield is solved with the secant method. For a bill it is the bond-equivalent yield of its discount price
          (as in the bond equivalent yield), for TIPS the real yield.
        - The bonds are selected as in the bond statistics. For a bond described by its terms, use
          the bond analytics with a price, and for the yield to worst of a call schedule
          `bond_model.get_yield_to_worst`.
        - Related measures: the Z-spread.

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome()

        yields = fixedincome.get_yield_to_maturity(date="2026-11-05")

        yields[["Security Type", "Coupon", "Maturity", "Price", "Yield to Maturity"]]
        ```

        Which returns:

        | Bond      | Security Type   |   Coupon | Maturity   |    Price |   Yield to Maturity |
        |:----------|:----------------|---------:|:-----------|---------:|--------------------:|
        | 91282CRU7 | Note            |   0.0462 | 2028-10-31 | 100.312  |              0.0446 |
        | 91282CLR0 | Note            |   0.0412 | 2029-10-31 |  98.875  |              0.0453 |
        | 91282CRT0 | Note            |   0.0475 | 2031-10-31 | 100.688  |              0.0459 |
        | 91282CRV5 | Note            |   0.0488 | 2033-10-31 | 101.062  |              0.0469 |
        | 91282CRF0 | Note            |   0.0462 | 2036-08-15 |  98.4375 |              0.0483 |
        | 912810RU4 | Bond            |   0.0288 | 2046-11-15 |  70.0312 |              0.0533 |
        | 912810UW6 | Bond            |   0.0512 | 2056-08-15 |  98.125  |              0.0525 |
        """
        selection = self._select_bonds(
            bonds, issuer, etfs, maturity_start, maturity_end, date
        )

        return self._bond_table(
            selection,
            selection["Yield to Maturity"],
            rounding if rounding is not None else self._rounding,
        )

    @handle_errors
    def get_z_spread(
        self,
        bonds: list[str] | str | None = None,
        issuer: list[str] | str | None = None,
        etfs: list[str] | str | None = None,
        maturity_start: str | None = None,
        maturity_end: str | None = None,
        date: str | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the zero-volatility spread (Z-spread) of individual bonds over the Treasury
        zero-coupon curve: the constant spread that, when added uniformly to every point of the
        curve, makes the present value of the bond's cash flows equal to its price.

        The zero-volatility spread (Z-spread) is the constant spread that, added to every point of
        the Treasury zero-coupon curve, discounts a bond's cash flows to its price. Unlike a simple
        yield spread (the bond's yield to maturity minus a Treasury yield of the same maturity, the
        G-spread), it is measured against the entire curve rather than a single point, so it
        discounts every cash flow at the rate of its own maturity. For a Treasury it shows how far
        the issue trades off the curve.

        The formula for the Z-spread is as follows, solved for the Z-Spread with the secant method:

        - Price = sum(Cash Flow(t) / (1 + (Spot Rate(t) + Z Spread) / 2)^(2 * t)) - Accrued Interest

        Where each coupon is $$100 * Coupon / 2$$, the principal is repaid with the last coupon, t is
        each remaining payment time in years on the bond's actual coupon dates and Spot $$Rate(t)$$ is
        the Treasury zero-coupon rate of the price date, restated from annual to semi-annual
        compounding, interpolated linearly between the bills and the half-yearly coupon dates of the
        bootstrap and held flat beyond its first and last maturity.

        For a bond with an embedded option the Z-spread includes the option's value, which an
        option-adjusted spread removes. TIPS have no Z-spread on the nominal curve.

        Also known as: zero-volatility spread, static spread.

        Shares similar logic:
        - QuantLib, BondFunctions.zSpread: https://www.quantlib.org/reference/struct_quant_lib_1_1_bond_functions.html

        Args:
            bonds (list[str] | str | None, optional): CUSIPs or ISINs, see
                the bond statistics. Defaults to None.
            issuer (list[str] | str | None, optional): Part of an issuer's name, such as
                "Apple". Defaults to None.
            etfs (list[str] | str | None, optional): The bond ETFs to select bonds from,
                see the bond universe. Defaults to None.
            maturity_start (str | None, optional): The earliest maturity (YYYY-MM-DD).
                Defaults to None.
            maturity_end (str | None, optional): The latest maturity (YYYY-MM-DD). Defaults
                to None.
            date (str | None, optional): The day of the Treasury prices (YYYY-MM-DD).
                Defaults to None, the latest day with prices.
            rounding (int | None, optional): The number of decimals to round the results
                to. Defaults to None, which uses the rounding of the class.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: One row per bond with the Issuer, Security Type, Coupon, Maturity,
            Price, Price Date and Z-Spread (decimal, compounded twice a year).

        Notes:
        - The G-spread is part of the bond universe and Spot $$Rate(t)$$ the zero-coupon rate of the zero coupon curve.
        - The bonds are selected as in the bond statistics. For terms of your own, use `bond_model.get_z_spread`.
        - The ICE BofA option-adjusted spreads of bond indices are in the ICE BofA option-adjusted spread, and
          `short_rate_model.get_option_adjusted_spread` calculates one for a call schedule of your own.

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome(api_key="FINANCIAL_MODELING_PREP_KEY")

        z_spreads = fixedincome.get_z_spread(
            issuer="Apple", maturity_start="2030-01-01", maturity_end="2035-12-31"
        )

        z_spreads[["Issuer", "Coupon", "Maturity", "Price", "Price Date", "Z-Spread"]]
        ```

        Which returns:

        |              | Issuer    |   Coupon | Maturity   |   Price | Price Date   |   Z-Spread |
        |:-------------|:----------|---------:|:-----------|--------:|:-------------|-----------:|
        | US037833EU05 | APPLE INC |   0.0415 | 2030-05-10 |  97.47  | 2026-11-20   |     0.0029 |
        | US037833DU14 | APPLE INC |   0.0165 | 2030-05-11 |  89.625 | 2026-11-20   |     0.0027 |
        | US037833EZ91 | APPLE INC |   0.042  | 2030-05-12 |  97.865 | 2026-11-20   |     0.0021 |
        | US037833DY36 | APPLE INC |   0.0125 | 2030-08-20 |  87.44  | 2026-11-20   |     0.0029 |
        | US037833ED89 | APPLE INC |   0.0165 | 2031-02-08 |  87.36  | 2026-11-20   |     0.0032 |
        | US037833EJ59 | APPLE INC |   0.017  | 2031-08-05 |  86.265 | 2026-11-20   |     0.0031 |
        | US037833FG02 | APPLE INC |   0.049  | 2031-11-09 |  99.495 | 2026-11-20   |     0.0031 |
        | US037833FA32 | APPLE INC |   0.045  | 2032-05-12 |  97.5   | 2026-11-20   |     0.003  |
        | US037833EP10 | APPLE INC |   0.0335 | 2032-08-08 |  91.8   | 2026-11-20   |     0.0027 |
        | US037833EV87 | APPLE INC |   0.043  | 2033-05-10 |  95.59  | 2026-11-20   |     0.0033 |
        | US037833FH84 | APPLE INC |   0.051  | 2033-11-09 |  98.93  | 2026-11-20   |     0.0049 |
        | US037833FB15 | APPLE INC |   0.0475 | 2035-05-12 |  96.88  | 2026-11-20   |     0.0035 |
        """
        selection = self._select_bonds(
            bonds, issuer, etfs, maturity_start, maturity_end, date
        )
        curves = self._bond_spot_curves(selection)
        z_spreads = {
            bond: _curve_measures(row, _bond_terms(row), curves[row["Price Date"]])[
                "Z-Spread"
            ]
            for bond, row in selection.iterrows()
        }

        return self._bond_table(
            selection,
            pd.Series(z_spreads, name="Z-Spread", dtype=float),
            rounding if rounding is not None else self._rounding,
        )

    @handle_errors
    def get_key_rate_duration(
        self,
        key_rate_maturity: float | str | list | None = None,
        yield_change: float = 0.0001,
        bonds: list[str] | str | None = None,
        issuer: list[str] | str | None = None,
        etfs: list[str] | str | None = None,
        maturity_start: str | None = None,
        maturity_end: str | None = None,
        date: str | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the key rate durations of individual bonds on the Treasury zero-coupon curve:
        the price sensitivity to a shock at a single maturity ("key rate") of the curve while every
        other point is held fixed.

        Key rate durations measure the price sensitivity of a bond to a shock at a single maturity
        ("key rate") of the zero-coupon curve while every other point is held fixed. Whereas the
        effective duration assumes the entire curve shifts in parallel, key rate durations show which
        segment of the curve a bond's price is exposed to. Because cash flows are discounted using
        linear interpolation between the curve's maturities, a shock at an inner maturity tapers off
        towards its neighbours and has no effect beyond them. The curve is held flat beyond its first
        and last maturities, so a shock at the first maturity moves every cash flow paid before it in
        full (and a shock at the last maturity every cash flow paid after it).

        The formula for the key rate duration is as follows:

        - Dirty Price = sum(Cash Flow(t) / (1 + Spot Rate(t) / 2)^(2 * t))
        - Key Rate Duration = -(Dirty Price(Key Rate + Delta y) - Dirty Price(Key Rate - Delta y)) / (2 * Dirty Price
          * Delta y)

        Where each coupon is $$100 * Coupon / 2$$, the principal is repaid with the last coupon, t is each
        remaining payment time in years on the bond's actual coupon dates, Spot $$Rate(t)$$ is the Treasury
        zero-coupon rate of the price date, restated from annual to semi-annual compounding and
        interpolated linearly between the maturities the Treasury quotes (the key rates), and $$Delta y$$ is
        the shock applied to the key rate only.

        Summing the key rate durations across every maturity of the curve approximately reproduces the
        bond's effective (parallel-shift) duration on the curve. A barbell and a bullet with the same
        duration have very different key rate profiles and react differently when the curve steepens
        or flattens, which is why key rate durations are hedged with instruments at each key maturity.
        The profile also depends on which maturities the curve contains: the same bond shows different
        key rate durations on a curve with more or fewer points.

        Also known as: partial duration, rate-specific duration, curve risk.

        For more information, see the following sources:

        - Ho, T.S.Y. (1992). "Key Rate Durations: Measures of Interest Rate Risks." The Journal of Fixed Income, 2(2),
          29-44.
        - Tuckman, B. and Serrat, A. (2022). "Fixed Income Securities: Tools for Today's Markets." Wiley, 4th edition.

        Data source:
        - U.S. Department of the Treasury, Bureau of the Fiscal Service, FedInvest security prices
          (selectSecurityPriceDate):
          https://www.treasurydirect.gov/GA-FI/FedInvest/selectSecurityPriceDate
        - FinancialModelingPrep, ETF & Fund Holdings (etf/holdings):
          https://site.financialmodelingprep.com/developer/docs/stable/holdings
        - U.S. Department of the Treasury, Daily Treasury Par Yield Curve Rates (par-yield-curve-rates):
          https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView?type=daily_treasury_yield_curve

        Args:
            key_rate_maturity (float | str | list | None, optional): The maturities of the Treasury
                curve to shock, in years or as labels such as '2Y' (one of the curve's maturities:
                1M, 1.5M, 2M, 3M, 4M, 6M, 1Y, 2Y, 3Y, 5Y, 7Y, 10Y, 20Y and 30Y). Defaults to None,
                which shocks every maturity of the curve.
            yield_change (float, optional): The shock to each key rate (decimal). Defaults to 0.0001.
            bonds (list[str] | str | None, optional): CUSIPs or ISINs, see
                the bond statistics. Defaults to None.
            issuer (list[str] | str | None, optional): Part of an issuer's name, such as
                "Apple". Defaults to None.
            etfs (list[str] | str | None, optional): The bond ETFs to select bonds from,
                see the bond universe. Defaults to None.
            maturity_start (str | None, optional): The earliest maturity (YYYY-MM-DD).
                Defaults to None.
            maturity_end (str | None, optional): The latest maturity (YYYY-MM-DD). Defaults
                to None.
            date (str | None, optional): The day of the Treasury prices (YYYY-MM-DD).
                Defaults to None, the latest day with prices.
            rounding (int | None, optional): The number of decimals to round the results
                to. Defaults to None, which uses the rounding of the class.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: One row per bond with the Issuer, Security Type, Coupon, Maturity,
            Price, Price Date and a key rate duration per key rate maturity (in years).

        Notes:
        - The shock $$Delta y$$ is 1 basis point by default, and Spot $$Rate(t)$$ is the zero-coupon rate of
          the zero coupon curve.
        - The bonds are selected as in the bond statistics; TIPS have no key rate durations on the nominal curve.
          For terms or a curve of your own, use `bond_model.get_key_rate_duration`.
        - Related measures: the duration (the effective duration), the bucketed delta.

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome()

        key_rates = fixedincome.get_key_rate_duration(
            key_rate_maturity=["2Y", "5Y", "10Y", "30Y"], date="2026-11-05"
        )

        key_rates[["Coupon", "Maturity", "2Y", "5Y", "10Y", "30Y"]]
        ```

        Which returns:

        |           |   Coupon | Maturity   |     2Y |     5Y |    10Y |    30Y |
        |:----------|---------:|:-----------|-------:|-------:|-------:|-------:|
        | 91282CRU7 |   0.0462 | 2028-10-31 | 1.8043 | 0      | 0      | 0      |
        | 91282CLR0 |   0.0412 | 2029-10-31 | 0.1101 | 0      | 0      | 0      |
        | 91282CRT0 |   0.0475 | 2031-10-31 | 0.0842 | 4.0372 | 0      | 0      |
        | 91282CRV5 |   0.0488 | 2033-10-31 | 0.0861 | 0.4068 | 0      | 0      |
        | 91282CRF0 |   0.0462 | 2036-08-15 | 0.083  | 0.3598 | 5.9559 | 0      |
        | 912810RU4 |   0.0288 | 2046-11-15 | 0.072  | 0.3122 | 1.6649 | 0.0255 |
        | 912810UW6 |   0.0512 | 2056-08-15 | 0.0922 | 0.3998 | 2.1327 | 7.5183 |
        """
        selection = self._select_bonds(
            bonds, issuer, etfs, maturity_start, maturity_end, date
        )
        # The key rates are the maturities the Treasury quotes, so the curve holds only those
        # and a shock tapers off to the neighbouring quoted maturities.
        curves = self._bond_spot_curves(selection, coupon_grid=False)

        # The maturities of the curve to shock, all of them when none are given.
        key_rates = (
            None
            if key_rate_maturity is None
            else parse_maturities(key_rate_maturity, [])
        )

        durations: dict[str, dict] = {}
        for bond, row in selection.iterrows():
            curve = curves[row["Price Date"]]
            durations[bond] = {
                fixedincome_helpers.maturity_label(key_rate): (
                    np.nan
                    if row["Security Type"] == "TIPS"
                    else bond_model.get_key_rate_duration(
                        **_bond_terms(row),
                        spot_rates=curve,
                        key_rate_maturity=key_rate,
                        yield_change=yield_change,
                    )
                )
                for key_rate in (curve.index if key_rates is None else key_rates)
            }

        return self._bond_table(
            selection,
            pd.DataFrame.from_dict(durations, orient="index"),
            rounding if rounding is not None else self._rounding,
        )

    @handle_errors
    def get_bucketed_delta(
        self,
        method: Literal["par", "forward"] = "par",
        bump: float = 0.0001,
        bonds: list[str] | str | None = None,
        issuer: list[str] | str | None = None,
        etfs: list[str] | str | None = None,
        maturity_start: str | None = None,
        maturity_end: str | None = None,
        date: str | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the bucketed delta of individual bonds on the Treasury curve: the change in
        each bond's present value, per 100 of par, when one maturity of the curve rises by a
        basis point, for every maturity the Treasury quotes.

        The bucketed delta of a bond is the change in its present value when one maturity of the
        curve rises by a basis point, one bucket at a time. Where key rate durations shock a
        zero-coupon rate with a tent around it, these deltas move the par yields of the quoted
        maturities or the forward rates between them.

        For the par-rate delta one par yield of the Treasury par curve rises by a
        basis point and the zero-coupon curve is bootstrapped again, so the deltas are the
        sensitivities to the notes and bonds of each maturity: a par bond maturing at a quoted
        maturity has a delta to that maturity only. They follow from the chain rule through the
        par-to-zero Jacobian of the bootstrap:

        - PV = SUM(CF(t) * (1 + Zero Rate(t))^(-t))
        - Par Rate Delta(i) = SUM_j(dPV / dZero Rate(j) * dZero Rate(j) / dPar Yield(i)) * 0.0001

        For the forward-rate $$delta$$ the continuously compounded instantaneous
        forward rate between two neighbouring quoted maturities rises by a basis point, which moves
        every discount factor beyond it as well:

        - Forward Rate Delta(i) = SUM(CF(t) * (1 + Zero Rate(t))^(-t) * -Overlap(t, i)) * 0.0001

        Where $$CF(t)$$ are the bond's coupons ($$100 * Coupon / 2$$) and principal on its actual coupon
        dates, Zero $$Rate(t)$$ is the Treasury zero-coupon curve of the price date (annually
        compounded, bootstrapped from the par yields with the zero rate of every coupon date and
        interpolated linearly), and $$Overlap(t, i)$$ is the part of the bucket of maturity i (from the
        previous quoted maturity to i, the first from today and the last without an end) before t.
        The par yields are bond-equivalent yields, compounded twice a year beyond a year.

        The deltas are per +1 basis point, in dollars per 100 of par, negative for a long position.
        Summed over the maturities they give the change for a parallel shift of the par curve (par)
        or of the continuously compounded zero rates (forward).

        Also known as: bucketed PV01, par-rate risk, forward-rate risk, DV01 ladder, partial DV01.

        Shares similar logic:
        - rateslib, Solver.delta (par): https://rateslib.com/py/en/3.0.x/api/rateslib.solver.Solver.html#rateslib.solver.Solver.delta
        - FinancePy, par_rate_risk_report (par): https://github.com/domokane/FinancePy/blob/V1.1.2/financepy/market/curves/ibor_curve_risk_engine.py#L25
        - FinancePy, forward_rate_risk_report (forward): https://github.com/domokane/FinancePy/blob/V1.1.2/financepy/market/curves/ibor_curve_risk_engine.py#L84

        Args:
            method (Literal["par", "forward"], optional): The delta. Options are: "par" (the par-rate
                delta), "forward" (the forward-rate delta). Defaults to "par".
            bump (float, optional): The move of a rate up and down in the differences (decimal).
                Defaults to 0.0001.
            bonds (list[str] | str | None, optional): CUSIPs or ISINs, see
                the bond statistics. Defaults to None.
            issuer (list[str] | str | None, optional): Part of an issuer's name, such as
                "Apple". Defaults to None.
            etfs (list[str] | str | None, optional): The bond ETFs to select bonds from,
                see the bond universe. Defaults to None.
            maturity_start (str | None, optional): The earliest maturity (YYYY-MM-DD).
                Defaults to None.
            maturity_end (str | None, optional): The latest maturity (YYYY-MM-DD). Defaults
                to None.
            date (str | None, optional): The day of the Treasury prices (YYYY-MM-DD).
                Defaults to None, the latest day with prices.
            rounding (int | None, optional): The number of decimals to round the results
                to. Defaults to None, which uses the rounding of the class.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: One row per bond with the Issuer, Security Type, Coupon, Maturity,
            Price, Price Date and a delta per maturity of the Treasury curve.

        Notes:
        - The bump of the differences is 1 basis point by default; the deltas are always per +1 basis point.
        - The zero-coupon curve is calculated as in the zero coupon curve. The par-rate delta is that of
          `curve_risk_model.get_par_rate_delta`, the forward-rate delta that of `curve_risk_model.get_forward_rate_delta`.
        - The bonds are discounted on the Treasury curve without a spread and selected as in the bond statistics;
          TIPS have no delta on the nominal curve. For cash flows or a curve of your own, use `curve_risk_model`.
        - Related measures: the key rate duration.

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome()

        deltas = fixedincome.get_bucketed_delta(date="2026-11-05")

        deltas[["Maturity", "2Y", "3Y", "5Y", "7Y", "10Y", "20Y", "30Y"]]
        ```

        Which returns:

        |           | Maturity   |      2Y |      3Y |      5Y |      7Y |     10Y |     20Y |     30Y |
        |:----------|:-----------|--------:|--------:|--------:|--------:|--------:|--------:|--------:|
        | 91282CRU7 | 2028-10-31 | -0.0186 |  0      |  0      |  0      |  0      |  0      |  0      |
        | 91282CLR0 | 2029-10-31 | -0.0003 | -0.0272 |  0      |  0      |  0      |  0      |  0      |
        | 91282CRT0 | 2031-10-31 |  0      | -0.0004 | -0.044  |  0      |  0      |  0      |  0      |
        | 91282CRV5 | 2033-10-31 |  0      | -0.0001 | -0.0005 | -0.0589 |  0      |  0      |  0      |
        | 91282CRF0 | 2036-08-15 |  0      |  0.0001 |  0.0001 | -0.0054 | -0.0718 |  0      |  0      |
        | 912810RU4 | 2046-11-15 |  0.0002 |  0.0005 |  0.001  |  0.0019 |  0.0097 | -0.1131 | -0.0003 |
        | 912810UW6 | 2056-08-15 |  0      |  0      |  0      |  0.0001 |  0.0003 | -0.0024 | -0.1471 |
        """
        check_option("method", method, ("par", "forward"))

        selection = self._select_bonds(
            bonds, issuer, etfs, maturity_start, maturity_end, date
        )

        deltas: dict[str, pd.Series] = {}
        for price_date in selection["Price Date"].unique():
            par_curve = self._latest_yield_curve("United States", str(price_date))
            labels = list(par_curve.index)
            par_curve = pd.Series(
                par_curve.to_numpy(dtype=float),
                index=[
                    fixedincome_helpers.maturity_in_years(label) for label in labels
                ],
            )
            zero_curve = self._latest_zero_curve("United States", str(price_date))
            for bond, row in selection[
                selection["Price Date"] == price_date
            ].iterrows():
                if row["Security Type"] == "TIPS":
                    deltas[bond] = pd.Series(np.nan, index=labels)
                    continue
                cash_flows = bond_model.get_bond_cash_flows(**_bond_terms(row))
                delta = (
                    curve_risk_model.get_par_rate_delta(
                        cash_flows,
                        par_curve,
                        FREQUENCY,
                        BILL_CONVENTIONS["United States"],
                        bump,
                    )
                    if method == "par"
                    else curve_risk_model.get_forward_rate_delta(
                        cash_flows, zero_curve, par_curve.index, bump
                    )
                )
                deltas[bond] = pd.Series(delta.to_numpy(), index=labels)

        return self._bond_table(
            selection,
            pd.DataFrame(deltas).T,
            rounding if rounding is not None else self._rounding,
        )

    @handle_errors
    def get_rate_shift_ladder(
        self,
        shifts: list[float] | str | None = None,
        bonds: list[str] | str | None = None,
        issuer: list[str] | str | None = None,
        etfs: list[str] | str | None = None,
        maturity_start: str | None = None,
        maturity_end: str | None = None,
        date: str | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the parallel shift ladder of individual bonds on the Treasury zero-coupon curve:
        the profit or loss, per 100 of par, when the whole curve shifts up or down by each of a range
        of amounts, with the bond's delta and gamma to the shift.

        A parallel shift ladder shows the profit or loss of a bond when the whole zero-coupon curve
        shifts up or down by each of a range of amounts. Where duration and convexity extrapolate
        from today's curve, the ladder reprices the bond at every shift, so it shows the full,
        asymmetric response to large moves.

        The formula for the parallel shift ladder is as follows:

        - PV(Shift) = sum(CF(t) * (1 + Zero Rate(t) + Shift)^(-t))
        - PL(Shift) = PV(Shift) - PV(0)
        - Delta = (PV(h) - PV(-h)) / (2 * h)
        - Gamma = (PV(h) - 2 * PV(0) + PV(-h)) / h^2

        Where $$CF(t)$$ are the bond's coupons ($$100 * Coupon / 2$$) and principal on its actual coupon
        dates, Zero $$Rate(t)$$ is the Treasury zero-coupon curve of the price date (annually compounded,
        interpolated linearly), so Shift moves annually compounded zero rates, PL(Shift) is the profit
        and loss and h is 1 basis point.

        Delta and Gamma are per unit of rate, so PL(Shift) ≈ Delta * Shift + 0.5 * Gamma * Shift^2 with
        Shift as a decimal: a Delta of -700 loses 0.07 for a 1 basis point rise.

        Also known as: parallel shift report, scenario ladder, PV ladder, dollar gamma.

        Shares similar logic:
        - FinancePy, parallel_shift_ladder_report: https://github.com/domokane/FinancePy/blob/V1.1.2/financepy/market/curves/ibor_curve_risk_engine.py#L291

        Args:
            shifts (list[float] | str | None, optional): The parallel shifts (decimals), e.g.
                [-0.01, 0.01]; a shift of 0 (today's curve, the P&L of which is 0) and repeated
                shifts are left out. Defaults to None, -200, -100, -50, -25, 25, 50, 100 and 200
                basis points.
            bonds (list[str] | str | None, optional): CUSIPs or ISINs, see
                the bond statistics. Defaults to None.
            issuer (list[str] | str | None, optional): Part of an issuer's name, such as
                "Apple". Defaults to None.
            etfs (list[str] | str | None, optional): The bond ETFs to select bonds from,
                see the bond universe. Defaults to None.
            maturity_start (str | None, optional): The earliest maturity (YYYY-MM-DD).
                Defaults to None.
            maturity_end (str | None, optional): The latest maturity (YYYY-MM-DD). Defaults
                to None.
            date (str | None, optional): The day of the Treasury prices (YYYY-MM-DD).
                Defaults to None, the latest day with prices.
            rounding (int | None, optional): The number of decimals to round the results
                to. Defaults to None, which uses the rounding of the class.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: One row per bond with the Issuer, Security Type, Coupon, Maturity,
            Price, Price Date, the P&L of every shift (labelled in basis points, such as '-100bp')
            and the Delta and Gamma.

        Notes:
        - The zero-coupon curve is calculated as in the zero coupon curve.
        - The bonds are discounted on the Treasury curve without a spread and selected as in the bond statistics;
          TIPS have no ladder on the nominal curve. For cash flows or a curve of your own, and the delta and gamma
          at every shift, use `curve_risk_model.get_parallel_shift_ladder`.

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome()

        ladder = fixedincome.get_rate_shift_ladder(date="2026-11-05")

        ladder[["Maturity", "-200bp", "-50bp", "+50bp", "+200bp", "Delta", "Gamma"]]
        ```

        Which returns:

        |           | Maturity   |   -200bp |   -50bp |   +50bp |   +200bp |     Delta |     Gamma |
        |:----------|:-----------|---------:|--------:|--------:|---------:|----------:|----------:|
        | 91282CRU7 | 2028-10-31 |   3.7943 |  0.9284 | -0.9153 |  -3.5854 |  -184.36  |   521.782 |
        | 91282CLR0 | 2029-10-31 |   5.5767 |  1.3548 | -1.3296 |  -5.1732 |  -268.428 |  1007.8   |
        | 91282CRT0 | 2031-10-31 |   9.1613 |  2.1953 | -2.1354 |  -8.2008 |  -433.002 |  2397.28  |
        | 91282CRV5 | 2033-10-31 |  12.4756 |  2.9498 | -2.8448 | -10.791  |  -579.318 |  4200.65  |
        | 91282CRF0 | 2036-08-15 |  16.4436 |  3.8178 | -3.6394 | -13.579  |  -745.4   |  7130.76  |
        | 912810RU4 | 2046-11-15 |  22.4745 |  4.8882 | -4.4764 | -15.7994 |  -935.114 | 16459.8   |
        | 912810UW6 | 2056-08-15 |  35.7437 |  7.4714 | -6.6913 | -22.9696 | -1412.9   | 31157.5   |
        """
        # The ladder is keyed by shift and always holds 0 (the delta and gamma of today's curve),
        # so a 0 or a repeated shift given here would otherwise collide with it.
        shift_values = list(
            dict.fromkeys(
                shift
                for shift in (
                    curve_risk_model.DEFAULT_SHIFTS
                    if shifts is None
                    else [float(value) for value in helpers.split_values(shifts)]
                )
                if shift != 0
            )
        )
        selection = self._select_bonds(
            bonds, issuer, etfs, maturity_start, maturity_end, date
        )
        zero_curves = {
            price_date: self._latest_zero_curve("United States", str(price_date))
            for price_date in selection["Price Date"].unique()
        }
        labels = [f"{shift * 10_000:+g}bp" for shift in shift_values]

        ladders = {}
        for bond, row in selection.iterrows():
            if row["Security Type"] == "TIPS":
                ladders[bond] = pd.Series(np.nan, index=[*labels, "Delta", "Gamma"])
                continue
            ladder = curve_risk_model.get_parallel_shift_ladder(
                bond_model.get_bond_cash_flows(**_bond_terms(row)),
                zero_curves[row["Price Date"]],
                [0.0, *shift_values],
            )
            ladders[bond] = pd.Series(
                [
                    *ladder["P&L"].iloc[1:],
                    ladder["Delta"].iloc[0],
                    ladder["Gamma"].iloc[0],
                ],
                index=[*labels, "Delta", "Gamma"],
            )

        return self._bond_table(
            selection,
            pd.DataFrame(ladders).T,
            rounding if rounding is not None else self._rounding,
        )

    @handle_errors
    def get_taylor_price_change(
        self,
        yield_change: float | None = None,
        bonds: list[str] | str | None = None,
        issuer: list[str] | str | None = None,
        etfs: list[str] | str | None = None,
        maturity_start: str | None = None,
        maturity_end: str | None = None,
        date: str | None = None,
        from_date: str | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Estimate the percentage change in the price of individual bonds for a change in their
        yield, using a second-order Taylor series expansion that combines modified duration and
        convexity.

        The duration-convexity approximation estimates how much a bond's price changes for a change
        in its yield with a second-order Taylor series. Modified duration alone only captures the
        first-order (linear) relationship between a bond's price and its yield, which understates the
        price increase for a yield decrease and overstates the price decrease for a yield increase
        because the true price-yield relationship is curved (convex), not linear. Adding a convexity
        term corrects for this and produces a substantially more accurate estimate, especially for
        larger yield changes.

        The formula for the price change is as follows:

        - Modified Duration = sum(t * PV(t)) / Dirty Price / (1 + YTM / 2)
        - Convexity = (Dirty Price(YTM + 0.0001) + Dirty Price(YTM - 0.0001) - 2 * Dirty Price) / (Dirty Price *
          0.0001^2)
        - Price Change = -Modified Duration * Delta y + 0.5 * Convexity * Delta y^2

        Where YTM is the bond's yield to maturity at its market price, compounded twice a year, Delta y
        is the yield change and Price Change is the approximate change of the full (dirty) price as a
        decimal.

        The estimate can be compared with what happened. Each Treasury's own change in yield between
        an earlier day and the price date then sets the yield change, and the realised change of its
        market price sits next to the estimate:

        - Yield Change = YTM(date) - YTM(from_date)
        - Price Change = the Taylor estimate above, with the modified duration, convexity and YTM of
          from_date and Δy = Yield Change
        - Realised Price Change = Price(date) / Price(from_date) - 1, on the clean FedInvest prices

        The Taylor estimate holds the time to maturity fixed, while the realised change also includes
        the pull of the price towards par over the period and is measured on the clean price, so the two
        differ slightly even for a small yield change; over a few days the difference is mostly the
        approximation itself.

        Also known as: duration-convexity approximation, second-order price approximation, realised
        bond price change.

        Referenced against:
        - QuantLib, BondFunctions.duration: https://www.quantlib.org/reference/struct_quant_lib_1_1_bond_functions.html
        - QuantLib, BondFunctions.convexity: https://www.quantlib.org/reference/struct_quant_lib_1_1_bond_functions.html

        Args:
            yield_change (float | None, optional): The change in the yield to maturity (decimal),
                negative for a fall. Defaults to None, which is 0.01, or each bond's own yield change
                since from_date when that is given.
            bonds (list[str] | str | None, optional): CUSIPs or ISINs, see
                the bond statistics. Defaults to None.
            issuer (list[str] | str | None, optional): Part of an issuer's name, such as
                "Apple". Defaults to None.
            etfs (list[str] | str | None, optional): The bond ETFs to select bonds from,
                see the bond universe. Defaults to None.
            maturity_start (str | None, optional): The earliest maturity (YYYY-MM-DD).
                Defaults to None.
            maturity_end (str | None, optional): The latest maturity (YYYY-MM-DD). Defaults
                to None.
            date (str | None, optional): The day of the Treasury prices (YYYY-MM-DD); a weekend or
                holiday uses the business day before it. Defaults to None, the latest day with prices.
            from_date (str | None, optional): The day (YYYY-MM-DD) to measure each Treasury's yield
                and price change from, up to `date`; a weekend or holiday uses the business day before
                it. Defaults to None, which estimates the price change for yield_change instead.
            rounding (int | None, optional): The number of decimals to round the results
                to. Defaults to None, which uses the rounding of the class.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: One row per bond with the Issuer, Security Type, Coupon, Maturity,
            Price, Price Date and Price Change (decimal); with a from_date the From Price and
            From Date before the Price and Price Date, followed by the Yield Change, Price Change
            and Realised Price Change, all decimals.

        Notes:
        - With a `from_date`, each benchmark Treasury gets its own yield change between the two days,
        and the Realised Price Change next to the estimated Price Change shows how well the Taylor
        expansion tracked the actual move.
        - The modified duration is calculated as in the duration and the YTM as in the yield to maturity. $$Delta y$$ is
          0.01 by default.
        - With a `from_date`, the yield change is each bond's own change in yield from that day to the price date. The
          Treasuries are selected on `from_date` (so the benchmark Treasuries are those that already traded then) and
          priced again on the price date (date). Only Treasuries have prices on earlier days, so other bonds are
          left out.
        - The bonds are selected as in the bond statistics. For a bond described by its terms, use
          the bond analytics with a `yield_change`.

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome()

        price_changes = fixedincome.get_taylor_price_change(yield_change=0.01, date="2026-11-05")

        price_changes[["Security Type", "Coupon", "Maturity", "Price", "Price Change"]]
        ```

        Which returns:

        |           | Security Type   |   Coupon | Maturity   |    Price |   Price Change |
        |:----------|:----------------|---------:|:-----------|---------:|---------------:|
        | 91282CRU7 | Note            |   0.0462 | 2028-10-31 | 100.312  |        -0.0186 |
        | 91282CLR0 | Note            |   0.0412 | 2029-10-31 |  98.875  |        -0.0273 |
        | 91282CRT0 | Note            |   0.0475 | 2031-10-31 | 100.688  |        -0.0428 |
        | 91282CRV5 | Note            |   0.0488 | 2033-10-31 | 101.062  |        -0.0567 |
        | 91282CRF0 | Note            |   0.0462 | 2036-08-15 |  98.4375 |        -0.0733 |
        | 912810RU4 | Bond            |   0.0288 | 2046-11-15 |  70.0312 |        -0.1242 |
        | 912810UW6 | Bond            |   0.0512 | 2056-08-15 |  98.125  |        -0.1321 |
        """
        if yield_change is not None and from_date is not None:
            raise InvalidArgumentError(
                "Pass a yield_change to estimate the price change for, or a from_date to use "
                "each bond's own yield change since that day, not both."
            )

        rounding = rounding if rounding is not None else self._rounding

        if from_date is None:
            selection = self._select_bonds(
                bonds, issuer, etfs, maturity_start, maturity_end, date
            )
            price_changes = {
                bond: _taylor_price_change(
                    row, 0.01 if yield_change is None else yield_change
                )
                for bond, row in selection.iterrows()
            }

            return self._bond_table(
                selection,
                pd.Series(price_changes, name="Price Change", dtype=float),
                rounding,
            )

        # The bonds are selected on the earlier day, so the benchmark Treasuries are those
        # that already traded then, and priced again on the later day.
        earlier = self._select_bonds(
            bonds, issuer, etfs, maturity_start, maturity_end, from_date
        )
        treasuries = earlier.index[earlier["Issuer"] == "United States Treasury"]
        if treasuries.empty:
            raise InvalidArgumentError(
                "Only Treasuries have prices on earlier days, so a from_date needs Treasuries."
            )
        if len(treasuries) < len(earlier):
            logger.info(
                "Only Treasuries have prices on earlier days, so the other bonds are left out."
            )
        earlier = earlier.loc[treasuries]
        later = self._select_bonds(
            list(treasuries), None, None, None, None, date
        ).reindex(earlier.index)
        if (later["Price Date"].dropna() <= earlier["Price Date"].max()).any():
            raise InvalidArgumentError(
                f"The from_date {earlier['Price Date'].max()} must be a business day before "
                f"the price date {later['Price Date'].max()}."
            )

        yield_changes = later["Yield to Maturity"] - earlier["Yield to Maturity"]
        price_changes = {
            bond: (
                _taylor_price_change(row, yield_changes[bond])
                if np.isfinite(yield_changes[bond])
                else np.nan
            )
            for bond, row in earlier.iterrows()
        }

        table = pd.concat(
            [
                earlier[["Issuer", "Security Type", "Coupon", "Maturity"]],
                earlier[["Price", "Price Date"]].rename(
                    columns={"Price": "From Price", "Price Date": "From Date"}
                ),
                later[["Price", "Price Date"]],
                pd.DataFrame(
                    {
                        "Yield Change": yield_changes,
                        "Price Change": pd.Series(price_changes, dtype=float),
                        "Realised Price Change": later["Price"] / earlier["Price"] - 1,
                    }
                ),
            ],
            axis=1,
        )

        return apply_rounding(table, rounding)

    @handle_errors
    def get_bond_equivalent_yield(
        self,
        bonds: list[str] | str | None = None,
        date: str | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the bond-equivalent yield (BEY) of every Treasury bill from its price:
        the return of the bill on a basis comparable to coupon-bearing notes and bonds.

        The bond-equivalent yield (BEY) restates the yield of a Treasury bill on a basis that is
        comparable to coupon-bearing notes and bonds. Bills are quoted on a discount-yield basis,
        which understates the return an investor earns because it is computed on face value rather
        than the (lower) purchase price, and uses a 360-day rather than a full year. The prices
        are the U.S. Treasury's daily FedInvest prices.

        The formula for the bond-equivalent yield is as follows:

        - Discount Yield = (100 - Price) / 100 * 360 / Days to Maturity
        - BEY = y * Discount Yield / (360 - Days to Maturity * Discount Yield) if Days to Maturity <= y / 2
        - BEY = (-2 * t + 2 * sqrt(t^2 - (2 * t - 1) * (1 - 100 / Price))) / (2 * t - 1) if Days to Maturity > y / 2
        - t = Days to Maturity / y

        Where y is the number of days in the year following the price date: 366 when it contains a 29 February,
        else 365, as the Treasury counts it for its daily bill rates.

        The bond-equivalent yield is the figure to set against a coupon yield or a Treasury note, since it puts a bill
        on the same basis. It is above the discount yield quoted for the bill, and the gap grows with the days to
        maturity, with the semi-annual solution taking over beyond half a year. A value below the discount yield would
        point to a price or day-count problem in the input.

        Also known as: BEY, coupon-equivalent yield, investment rate, T-bill yield.

        For more information, see the following book:

        - Fabozzi, F.J. (2016). "Bond Markets, Analysis, and Strategies." Pearson, 9th edition.

        Data source:
        - U.S. Department of the Treasury, Bureau of the Fiscal Service, FedInvest security prices
          (selectSecurityPriceDate):
          https://www.treasurydirect.gov/GA-FI/FedInvest/selectSecurityPriceDate

        Args:
            bonds (list[str] | str | None, optional): The CUSIPs (or US ISINs) of the bills,
                a list or a comma-separated string. Defaults to None, every bill.
            date (str | None, optional): The day of the prices (YYYY-MM-DD). Defaults to None,
                the latest day with prices.
            rounding (int | None, optional): The number of decimals to round the results
                to. Defaults to None, which uses the rounding of the class.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: One row per bill, indexed by CUSIP, with the Maturity, Days to
            Maturity, Price, Discount Yield, Bond-Equivalent Yield and Price Date.

        Notes:
        - The prices come from the Treasury securities. To convert a discount yield of your own, use
          `bond_model.get_bond_equivalent_yield`.
        - A bill with half a year or less remaining takes the simple restatement onto the purchase price and a full
          year. Beyond that an equivalent coupon-bearing note would have paid a coupon at the six month point, so the
          U.S. Treasury's semi-annually compounded solution (31 CFR 356, Appendix B) is used instead. Applying the
          simple formula to a 52-week bill instead overstates its yield, by about 4 to 7 basis points at discount yields
          of 4 to 5% (4.2265% instead of 4.1829% at a 4% discount yield).

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome()

        bills = fixedincome.get_bond_equivalent_yield(date="2026-11-05")

        bills.iloc[::4, :-1]
        ```

        Which returns:

        | CUSIP     | Maturity   |   Days to Maturity |   Price |   Discount Yield |   Bond-Equivalent Yield |
        |:----------|:-----------|-------------------:|--------:|-----------------:|------------------------:|
        | 912797VW4 | 2026-11-10 |                  5 | 99.9576 |           0.0306 |                  0.031  |
        | 912797VY0 | 2026-11-24 |                 19 | 99.8075 |           0.0365 |                  0.0371 |
        | 912797WE3 | 2026-12-08 |                 33 | 99.6551 |           0.0376 |                  0.0383 |
        | 912797WG8 | 2026-12-22 |                 47 | 99.4978 |           0.0385 |                  0.0392 |
        | 912797WN3 | 2027-01-05 |                 61 | 99.3367 |           0.0391 |                  0.04   |
        | 912797WQ6 | 2027-01-19 |                 75 | 99.1819 |           0.0393 |                  0.0401 |
        | 912797WS2 | 2027-02-02 |                 89 | 99.0271 |           0.0394 |                  0.0403 |
        | 912797WZ6 | 2027-02-16 |                103 | 98.8582 |           0.0399 |                  0.0409 |
        | 912797XB8 | 2027-03-02 |                117 | 98.6982 |           0.0401 |                  0.0411 |
        | 912797WL7 | 2027-03-25 |                140 | 98.4401 |           0.0401 |                  0.0413 |
        | 912797WV5 | 2027-04-22 |                168 | 98.1073 |           0.0406 |                  0.0419 |
        | 912797VF1 | 2027-06-10 |                217 | 97.57   |           0.0403 |                  0.0418 |
        | 912797WJ2 | 2027-09-30 |                329 | 96.2827 |           0.0407 |                  0.0424 |
        """
        bills = self.get_treasury_securities(
            date=date,
            security_type="Bill",
            bonds=bonds,
            rounding=10,
        )
        if not isinstance(bills, pd.DataFrame) or bills.empty:
            raise ValueError(
                "No Treasury bill prices are available for the date given."
            )

        days = (
            pd.to_datetime(bills["Maturity"]) - pd.to_datetime(bills["Price Date"])
        ).dt.days
        discount_yield = (100 - bills["Price"]) / 100 * 360 / days
        result = pd.DataFrame(
            {
                "Maturity": bills["Maturity"],
                "Days to Maturity": days,
                "Price": bills["Price"],
                "Discount Yield": discount_yield,
                "Bond-Equivalent Yield": [
                    bond_model.get_bond_equivalent_yield(
                        value, day, days_in_year_after(price_date)
                    )
                    for value, day, price_date in zip(
                        discount_yield, days, bills["Price Date"], strict=True
                    )
                ],
                "Price Date": bills["Price Date"],
            }
        )

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_bond_analytics(
        self,
        coupon_rate: float | list[float] | None = None,
        years_to_maturity: float | list[float] | None = None,
        yield_to_maturity: float | list[float] | None = None,
        price: float | list[float] | None = None,
        frequency: int | list[int] = 2,
        par_value: float | list[float] = 100,
        yield_change: float | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the price, yield, durations, DV01 and convexity of bonds described by their terms: what a bond
        with a given coupon and maturity is worth at a yield, or yields at a price, and how its price responds to a
        change in that yield.

        A fixed-rate bond is described by its coupon rate, its years to maturity and how often it pays, and priced by
        discounting its coupons and principal at one rate, the yield to maturity. Given the yield, that gives the price;
        given the price, the yield is the rate that discounts the cash flows to it.

        From the same discounting follow the measures of interest rate risk: the Macaulay Duration, the average time
        until the cash flows arrive, the Modified and Effective Duration, the percentage price change for a change in
        the yield, the Dollar Duration and DV01, that change as an amount, and the Convexity, how much the duration
        itself changes with the yield.

        The sums run over the remaining payment times t in years, with m coupons a year of Par Value * Coupon / m
        and the principal repaid with the last coupon, all discounted at the yield to maturity YTM compounded m times a
        year. The formula for the bond analytics is as follows:

        - PV(t) = Cash Flow(t) / (1 + YTM / m)^(m * t)
        - Dirty Price = sum(PV(t))
        - Macaulay Duration = sum(t * PV(t)) / Dirty Price
        - Effective Duration = (Dirty Price(YTM - 0.01) - Dirty Price(YTM + 0.01)) / (2 * Dirty Price * 0.01)
        - DV_01 = (Price(YTM - 0.0001) - Price(YTM + 0.0001)) / 2
        - Convexity = (Dirty Price(YTM + 0.0001) + Dirty Price(YTM - 0.0001) - 2 * Dirty Price) / (Dirty Price * 0.0001^2)
        - Price Change = -Modified Duration * Delta y + 0.5 * Convexity * Delta y^2

        Where the Dirty Price is the Price plus the Accrued Interest, the Modified Duration is the Macaulay Duration
        divided by $$1 + YTM / m$$ and the Dollar Duration the Modified Duration times the Dirty Price divided by 100.
        $$DV_01$$ is the DV01, $$Delta y$$ the yield change and the Price Change the estimated change of the dirty price
        as a decimal. A maturity that is not a whole number of coupon periods places today inside a coupon period: the
        coupon schedule runs back from maturity, the next coupon is paid after the remaining part of the period and the
        Accrued Interest is the coupon earned over the part that has passed. Given a price, the yield to maturity is the
        YTM at which the first two lines give that price, solved with the secant method.

        The duration columns are sensitivities to the yield, in years, so a modified duration of 8 means a price change
        of about 8% for a one-point change in yield. Convexity adds the curvature that the duration leaves out, and the
        Price Change row combines the two for the yield change given, so it is an estimate for that move and not an
        exact price for a large one.

        For more information, see the following sources:

        - Macaulay Duration: Macaulay, F.R. (1938). "Some Theoretical Problems Suggested by the Movements of Interest
        Rates, Bond Yields and Stock Prices in the United States Since 1856." National Bureau of Economic Research.
        - Modified Duration: Hicks, J.R. (1939). "Value and Capital." Oxford University Press.
        - Convexity: Redington, F.M. (1952). "Review of the Principles of Life-office Valuations." Journal of the
        Institute of Actuaries, 78(3), 286-340.
        - Effective Duration, Dollar Duration: Fabozzi, F.J. (2007). "Fixed Income Analysis." 2nd edition, CFA
        Institute Investment Series, Wiley.

        Also known as: bond calculator, price-yield calculator.

        Referenced against:
        - QuantLib, BondFunctions.cleanPrice: https://www.quantlib.org/reference/struct_quant_lib_1_1_bond_functions.html
        - QuantLib, BondFunctions.yield: https://www.quantlib.org/reference/struct_quant_lib_1_1_bond_functions.html
        - QuantLib, BondFunctions.duration (Modified Duration, Macaulay Duration): https://www.quantlib.org/reference/struct_quant_lib_1_1_bond_functions.html
        - QuantLib, BondFunctions.convexity: https://www.quantlib.org/reference/struct_quant_lib_1_1_bond_functions.html

        Args:
            coupon_rate (float | list[float] | None, optional): The annual coupon rate (decimal, 0.04 for 4%), 0 for a
                zero-coupon bond. Required. Defaults to None.
            years_to_maturity (float | list[float] | None, optional): The years until the bond matures, above 0.
                Required. Defaults to None.
            yield_to_maturity (float | list[float] | None, optional): The yield to maturity (decimal), compounded
                frequency times a year. Pass it or a price. Defaults to None.
            price (float | list[float] | None, optional): The clean (quoted) price per 100 of par, to solve the yield
                to maturity from. Pass it or a yield_to_maturity. Defaults to None.
            frequency (int | list[int], optional): The number of coupon payments a year, which is also the
                compounding of the yield. Defaults to 2, the semi-annual bond-equivalent convention of US Treasuries
                and corporate bonds.
            par_value (float | list[float], optional): The face value, the currency of the Dollar Duration and DV01.
                Defaults to 100.
            yield_change (float | None, optional): The change in the yield to maturity (decimal, 0.01 for one
                percentage point, negative for a fall) to estimate the price change for. Defaults to None, which
                leaves out the Price Change.
            rounding (int | None, optional): The number of decimals to round the results
                to. Defaults to None, which uses the rounding of the class.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: One row per bond, indexed by Bond (1, 2, ...), with the Coupon, Years to Maturity,
            Frequency, Par Value, Price and Accrued Interest (per 100 of par), Yield to Maturity (decimal), Macaulay's
            Duration, Modified Duration and Effective Duration (in years), Dollar Duration and DV01 (per Par Value of
            face), Convexity and, with a yield_change, the Price Change (decimal).

        Notes:
        - Several bonds go in as lists of equal length, one value per bond; a single value applies to every bond.
        - The bond is priced on a coupon date when the years to maturity are a whole number of coupon periods, so
          the price is then also the dirty price. The periods are of equal length (a 30/360-style count).
        - The DV01 is the symmetric one basis point repricing, Modified Duration * Dirty Price / 10,000. QuantLib's
          BondFunctions.basisPointValue is the price change of a one basis point rise alone, which is smaller by the
          convexity term 0.5 * Convexity * 0.0001^2 * Dirty Price.
        - A price that no yield gives (such as one far above the sum of the cash flows) leaves the yield and the
          measures of that bond empty, with a warning.
        - For real bonds priced in the market, use the bond statistics, the duration and the convexity.
        - The Macaulay Duration weighs each payment time by its present value as a share of the price; Macaulay (1938)
          introduced it to compare bonds with different coupons. Hicks (1939) showed that it is also the elasticity of
          the price with respect to one plus the yield, and divided by one plus the per-period yield it becomes the
          Modified Duration.
        - The Effective Duration reprices the bond at a yield one percentage point lower and higher. The curvature that
          the Convexity measures makes the price rise more when yields fall than it falls when they rise (Redington,
          1952). With a yield change, the Taylor estimate of the price change combines the Modified Duration and
          Convexity.

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome()

        analytics = fixedincome.get_bond_analytics(
            coupon_rate=[0, 0.04, 0.04, 0.06],
            years_to_maturity=10,
            yield_to_maturity=[0.045, 0.04, 0.045, 0.045],
            yield_change=0.01,
        )

        analytics.T
        ```

        Which returns:

        |                     |        1 |        2 |        3 |        4 |
        |:--------------------|---------:|---------:|---------:|---------:|
        | Coupon              |   0      |   0.04   |   0.04   |   0.06   |
        | Years to Maturity   |  10      |  10      |  10      |  10      |
        | Frequency           |   2      |   2      |   2      |   2      |
        | Par Value           | 100      | 100      | 100      | 100      |
        | Price               |  64.0816 | 100      |  96.0091 | 111.973  |
        | Accrued Interest    |   0      |   0      |   0      |   0      |
        | Yield to Maturity   |   0.045  |   0.04   |   0.045  |   0.045  |
        | Macaulay's Duration |  10      |   8.3392 |   8.2978 |   7.8107 |
        | Modified Duration   |   9.78   |   8.1757 |   8.1152 |   7.6388 |
        | Effective Duration  |   9.798  |   8.1895 |   8.1287 |   7.6511 |
        | Dollar Duration     |   6.2672 |   8.1757 |   7.7913 |   8.5534 |
        | DV01                |   0.0627 |   0.0818 |   0.0779 |   0.0855 |
        | Convexity           | 100.43   |  78.8979 |  78.0053 |  71.5885 |
        | Price Change        |  -0.0928 |  -0.0778 |  -0.0773 |  -0.0728 |
        """
        bonds = _described_bonds(
            coupon_rate,
            years_to_maturity,
            yield_to_maturity,
            price,
            frequency,
            par_value,
        )

        analytics = {}
        for bond, row in bonds.iterrows():
            terms = {
                "par_value": row["par_value"],
                "coupon_rate": row["coupon_rate"],
                "years_to_maturity": row["years_to_maturity"],
                "frequency": int(row["frequency"]),
            }
            # Prices are quoted per 100 of par, while the model prices in units of the par value.
            per_100 = 100 / terms["par_value"]
            if price is None:
                bond_yield = row["yield_to_maturity"]
                bond_price = (
                    bond_model.get_bond_price(**terms, yield_to_maturity=bond_yield)
                    * per_100
                )
            else:
                bond_price = row["price"]
                # A tight tolerance, so the yield prices the bond at its price to well below a cent per 100.
                bond_yield = bond_model.get_yield_to_maturity(
                    **terms,
                    bond_price=bond_price / per_100,
                    guess=max(terms["coupon_rate"], 0.03),
                    tolerance=1e-10,
                )
                if not np.isfinite(bond_yield):
                    logger.warning(
                        "No yield to maturity prices bond %s (coupon %s, %s years) at %s, so its yield and "
                        "measures are left empty.",
                        bond,
                        terms["coupon_rate"],
                        terms["years_to_maturity"],
                        bond_price,
                        extra=logger_model.QUALIFIES_ANSWER,
                    )

            analytics[bond] = {
                "Coupon": terms["coupon_rate"],
                "Years to Maturity": terms["years_to_maturity"],
                "Frequency": terms["frequency"],
                "Par Value": terms["par_value"],
                "Price": bond_price,
                "Accrued Interest": bond_model.get_accrued_interest(**terms) * per_100,
                "Yield to Maturity": bond_yield,
                **{
                    name: function(**terms, yield_to_maturity=bond_yield)
                    for name, function in YIELD_MEASURES.items()
                },
            }
            if yield_change is not None:
                analytics[bond]["Price Change"] = bond_model.get_taylor_price_change(
                    **terms, yield_to_maturity=bond_yield, yield_change=yield_change
                )

        return apply_rounding(
            pd.DataFrame.from_dict(analytics, orient="index").rename_axis("Bond"),
            rounding if rounding is not None else self._rounding,
        )

    def _treasuries_for_liabilities(
        self,
        liabilities: dict[str, float] | pd.Series | None,
        security_type: list[str] | str | None,
        bonds: list[str] | str | None,
        date: str | None,
        in_time: bool,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, date_type]:
        """
        The Treasuries with fixed payments to pay a series of future amounts with.

        Args:
            liabilities (dict[str, float] | pd.Series | None): The amounts by the date they are
                due, or None for 10,000 a year for the next ten years.
            security_type (list[str] | str | None): The kinds of Treasury to choose from.
            bonds (list[str] | str | None): The CUSIPs or ISINs to choose from.
            date (str | None): The day of the prices.
            in_time (bool): Whether to leave out the Treasuries that mature after the last amount.

        Returns:
            tuple[pd.DataFrame, pd.DataFrame, pd.Series, date]: The Treasuries by CUSIP with
            their Accrued Interest and Full Price, what 100 of par of each pays by the years until
            then, the amounts by date and the price date.

        Raises:
            InvalidArgumentError: If a security type has no fixed payments or a liability has no
                date or is not due after the price date.
            ValueError: If no Treasury matures by the last liability.
        """
        kinds = helpers.split_values(security_type) or list(FIXED_PAYMENT_TYPES)
        for kind in kinds:
            check_option("security_type", kind.title(), FIXED_PAYMENT_TYPES)
        treasuries, price_date = self._treasury_prices(date, kinds, bonds)

        if liabilities is None:
            liabilities = {
                pd.Timestamp(price_date) + pd.DateOffset(years=year): 10_000
                for year in range(1, 11)
            }
        amounts = pd.Series(liabilities, dtype=float)
        amounts.index = pd.to_datetime(amounts.index, errors="coerce").normalize()
        if amounts.index.hasnans:
            raise InvalidArgumentError(
                "The liabilities must be amounts by the date they are due (YYYY-MM-DD)."
            )
        amounts = amounts.groupby(level=0).sum()
        if not amounts.index.min() > pd.Timestamp(price_date):
            raise InvalidArgumentError(
                f"Every liability must be due after the price date, {price_date}."
            )

        usable = treasuries["Price"] > 0
        if in_time:
            usable &= treasuries["Maturity"] <= amounts.index.max()
        treasuries = treasuries[usable].set_index("CUSIP")
        if treasuries.empty:
            raise ValueError("No Treasury matures by the date of the last liability.")

        payments = pd.DataFrame(
            {
                cusip: _treasury_payments(security, price_date)
                for cusip, security in treasuries.iterrows()
            }
        ).fillna(0.0)
        payments.index = _years_until(payments.index, price_date)

        treasuries["Accrued Interest"] = [
            (
                0.0
                if security["Security Type"] == "Bill"
                else bond_data_model.get_treasury_accrued_interest(
                    security["Coupon"], price_date, security["Maturity"].date()
                )
            )
            for _, security in treasuries.iterrows()
        ]
        treasuries["Full Price"] = treasuries["Price"] + treasuries["Accrued Interest"]

        return treasuries, payments, amounts, price_date

    def _get_dedicated_portfolio(
        self,
        liabilities: dict[str, float] | pd.Series | None,
        reinvestment_rate: float,
        security_type: list[str] | str | None,
        bonds: list[str] | str | None,
        date: str | None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        The dedicated portfolio and its cash flows, unrounded, see the methods that show them.

        Raises:
            InvalidArgumentError: If a security type has no fixed payments, a liability has no
                date, is not above zero or not after the price date, or the reinvestment rate
                is not above -1.
            ValueError: If no Treasury matures by the last liability.
        """
        treasuries, payments, amounts, price_date = self._treasuries_for_liabilities(
            liabilities, security_type, bonds, date, in_time=True
        )
        due = pd.Series(
            amounts.to_numpy(), index=_years_until(amounts.index, price_date)
        )

        holdings, discount_factors = dedication_model.get_dedicated_portfolio(
            treasuries["Full Price"], payments, due, reinvestment_rate
        )
        holdings = _whole_units(holdings)
        portfolio = _purchases(
            treasuries,
            holdings.drop(dedication_model.CASH),
            price_date,
            cash=holdings[dedication_model.CASH],
        )

        cash_flows = dedication_model.get_dedicated_cash_flows(
            holdings, payments, due, reinvestment_rate
        )
        cash_flows["Discount Factor"] = discount_factors
        cash_flows.index = pd.PeriodIndex(amounts.index, freq="D", name="Date")

        return portfolio, cash_flows

    @handle_errors
    def get_dedicated_portfolio(
        self,
        liabilities: dict[str, float] | pd.Series | None = None,
        reinvestment_rate: float = 0.0,
        security_type: list[str] | str | None = None,
        bonds: list[str] | str | None = None,
        date: str | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Find the cheapest portfolio of US Treasuries that pays a series of future amounts on time: how much of which
        bill, note and bond to buy today for pensions, tuition fees or a yearly income, without selling a bond or
        adding money later.

        An amount that is due in the future can be paid with a bond that matures just before it. Every bond also pays
        coupons on the way, which cover a part of the earlier amounts, so many combinations work. A dedicated portfolio
        is the one of them that costs the least today. Pension funds and insurers match what they have to pay this way,
        a city or company sets the money for its own debt aside with it (defeasance), and for the same amount every year
        the result is a bond ladder.

        As no bond is sold before it matures, a change in interest rates does not affect whether the amounts are paid.
        Only the interest on cash that waits for the next amount is unknown, which is why none is counted on by default.

        The formula for the dedicated portfolio is as follows:

        - Cost = sum(Bonds_j * (Price_j + Accrued Interest_j)) + Cash_0
        - Cash_t = Cash_{t-1} * (1 + r)^(Years_t - Years_{t-1}) + sum(Bonds_j * Payments_{j,t}) - Liability_t

        Where the Cost is as low as possible while no $$Bonds_j$$, the amount bought of bond j in units of 100 of par,
        and no $$Cash_t$$, what is left after the liability on date t, is below zero. $$Payments_{j,t}$$ is what 100 of
        par of bond j has paid since the previous liability and r is the reinvestment rate.

        Compare the total cost with the sum of the liabilities: the difference is the interest the portfolio earns. The
        weights show where the money goes. For the same amount every year the later bonds weigh more, because their
        coupons already pay a part of the earlier amounts.

        Also known as: cash flow matching, bond dedication, bond ladder, liability-driven investing, LDI, defeasance.

        For more information, see the following book:

        - Cornuejols, G. and Tütüncü, R. (2006). "Optimization Methods in Finance." Cambridge University Press.

        Referenced against:
        - AMPL, Bond dedication (example 3.1 of the second edition):
          https://ampl.com/colab/notebooks/optimization-methods-in-finance-chapter-3.html

        Data source:
        - U.S. Department of the Treasury, Bureau of the Fiscal Service, FedInvest security prices
          (selectSecurityPriceDate):
          https://www.treasurydirect.gov/GA-FI/FedInvest/selectSecurityPriceDate

        Args:
            liabilities (dict[str, float] | pd.Series | None, optional): The amounts to pay by the date they are due
                (YYYY-MM-DD), such as {"2028-12-31": 30000, "2029-12-31": 30000}. Defaults to None, 10,000 a year for
                the next ten years, counted from the date of the prices.
            reinvestment_rate (float, optional): The annual rate that cash earns until it is needed, as a decimal.
                Defaults to 0, so the portfolio does not depend on future interest rates.
            security_type (list[str] | str | None, optional): The kind of Treasury to choose from, or several (a list
                or a comma-separated string). Options are: "Bill", "Note", "Bond", None (all three). Defaults to None.
            bonds (list[str] | str | None, optional): The CUSIPs (or US ISINs) to choose from, a list or a
                comma-separated string. Defaults to None, every Treasury bill, note and bond.
            date (str | None, optional): The day of the prices (YYYY-MM-DD). Defaults to None, the latest day with
                prices.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which
                uses the rounding of the class.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: One row per Treasury to buy, indexed by CUSIP, with the Security Type, Coupon, Maturity,
            Price, Accrued Interest, Par Amount, Cost, Weight (the share of the total cost) and Price Date, sorted by
            maturity. A row Cash follows when amounts are due before the first Treasury pays, or when cash is
            cheaper than the Treasuries, as with negative yields.

        Notes:
        - The par amounts are rounded up to 100, the smallest amount of a Treasury, so the liabilities stay covered.
        - TIPS and floating rate notes are left out, because what they pay is not known today.
        - A payment that falls on a weekend or holiday arrives on the next business day. Leave a few days between the
          maturity of the bonds and a liability that cannot wait by giving an earlier date for it.
        - Taxes and the costs of trading are not part of the cost.
        - For bonds of your own use `dedication_model.get_dedicated_portfolio`.
        - Related measures: the dedicated cash flows, the Treasury securities.

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome()

        fixedincome.get_dedicated_portfolio(
            liabilities={"2028-12-31": 30000, "2029-12-31": 30000, "2030-12-31": 30000, "2031-12-31": 30000},
            bonds=["912797WN3", "91282CRU7", "91282CLR0", "91282CRT0"],
            date="2026-11-05",
        )
        ```

        Which returns:

        | CUSIP     | Security Type   |   Coupon | Maturity   |   Price |   Accrued Interest |   Par Amount |    Cost |   Weight | Price Date   |
        |:----------|:----------------|---------:|:-----------|--------:|-------------------:|-------------:|--------:|---------:|:-------------|
        | 91282CRU7 | Note            |   0.0462 | 2028-10-31 | 100.312 |             0.0639 |        20900 | 20978.7 |   0.2009 | 2026-11-05   |
        | 91282CLR0 | Note            |   0.0412 | 2029-10-31 |  98.875 |             0.057  |        55100 | 54511.5 |   0.5221 | 2026-11-05   |
        | 91282CRT0 | Note            |   0.0475 | 2031-10-31 | 100.688 |             0.0656 |        28700 | 28916.1 |   0.277  | 2026-11-05   |
        """
        portfolio, _ = self._get_dedicated_portfolio(
            liabilities, reinvestment_rate, security_type, bonds, date
        )

        return apply_rounding(
            portfolio[
                [
                    "Security Type",
                    "Coupon",
                    "Maturity",
                    "Price",
                    "Accrued Interest",
                    "Par Amount",
                    "Cost",
                    "Weight",
                    "Price Date",
                ]
            ],
            rounding if rounding is not None else self._rounding,
        )

    @handle_errors
    def get_dedicated_cash_flows(
        self,
        liabilities: dict[str, float] | pd.Series | None = None,
        reinvestment_rate: float = 0.0,
        security_type: list[str] | str | None = None,
        bonds: list[str] | str | None = None,
        date: str | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Follow the money of a dedicated portfolio of US Treasuries from one future amount to the next: what the bonds
        pay before each of them, what is left after it, and what one more dollar on that date would cost today.

        A dedicated portfolio (see the dedicated portfolio of the same module) is the cheapest set of Treasuries whose
        coupons and principal pay a series of amounts on time. This table shows that it does. The cash is never below
        zero and is close to zero after most of the amounts, since money that waits earns less than money in a bond.

        The formula for the dedicated cash flows is as follows:

        - Reinvestment Income_t = Cash_{t-1} * ((1 + r)^(Years_t - Years_{t-1}) - 1) + sum(CF_s * ((1 + r)^(Years_t - s) - 1))
        - Cash_t = Cash_{t-1} + sum(CF_s) + Reinvestment Income_t - Liability_t

        Where $$CF_s$$ is what the bonds pay s years after the date of the prices, for every s after the previous
        liability and up to liability t, and r is the reinvestment rate.

        The discount factor is what one more dollar on that date adds to the cost of the cheapest portfolio, so it shows
        which amounts are expensive to pay. It normally falls from one date to the next. It stays the same when the
        money for a date waits as cash, usually because no bond matures in between.

        Also known as: cash flow matching, bond ladder cash flows, liability schedule, defeasance schedule.

        For more information, see the following book:

        - Cornuejols, G. and Tütüncü, R. (2006). "Optimization Methods in Finance." Cambridge University Press.

        Referenced against:
        - AMPL, Bond dedication (example 3.1 of the second edition):
          https://ampl.com/colab/notebooks/optimization-methods-in-finance-chapter-3.html

        Data source:
        - U.S. Department of the Treasury, Bureau of the Fiscal Service, FedInvest security prices
          (selectSecurityPriceDate):
          https://www.treasurydirect.gov/GA-FI/FedInvest/selectSecurityPriceDate

        Args:
            liabilities (dict[str, float] | pd.Series | None, optional): The amounts to pay by the date they are due
                (YYYY-MM-DD), such as {"2028-12-31": 30000, "2029-12-31": 30000}. Defaults to None, 10,000 a year for
                the next ten years, counted from the date of the prices.
            reinvestment_rate (float, optional): The annual rate that cash earns until it is needed, as a decimal.
                Defaults to 0, so the portfolio does not depend on future interest rates.
            security_type (list[str] | str | None, optional): The kind of Treasury to choose from, or several (a list
                or a comma-separated string). Options are: "Bill", "Note", "Bond", None (all three). Defaults to None.
            bonds (list[str] | str | None, optional): The CUSIPs (or US ISINs) to choose from, a list or a
                comma-separated string. Defaults to None, every Treasury bill, note and bond.
            date (str | None, optional): The day of the prices (YYYY-MM-DD). Defaults to None, the latest day with
                prices.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which
                uses the rounding of the class.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: By the date of each liability the Bond Payments since the one before, the Reinvestment Income,
            the Liability, the Cash left after it and the Discount Factor.

        Notes:
        - The par amounts are rounded up to 100, which leaves a small amount of cash after each liability.
        - The discount factors belong to the portfolio before this rounding. Multiplied with the liabilities they add up
          to its cost.
        - Related measures: the dedicated portfolio, the Treasury securities.

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome()

        fixedincome.get_dedicated_cash_flows(
            liabilities={"2028-12-31": 30000, "2029-12-31": 30000, "2030-12-31": 30000, "2031-12-31": 30000},
            bonds=["912797WN3", "91282CRU7", "91282CLR0", "91282CRT0"],
            date="2026-11-05",
        )
        ```

        Which returns:

        | Date       |   Bond Payments |   Reinvestment Income |   Liability |      Cash |   Discount Factor |
        |:-----------|----------------:|----------------------:|------------:|----------:|------------------:|
        | 2028-12-31 |        30105.5  |                     0 |       30000 |   105.5   |            0.9188 |
        | 2029-12-31 |        58736.1  |                     0 |       30000 | 28841.6   |            0.8773 |
        | 2030-12-31 |         1363.25 |                     0 |       30000 |   204.875 |            0.8773 |
        | 2031-12-31 |        30063.2  |                     0 |       30000 |   268.125 |            0.799  |
        """
        _, cash_flows = self._get_dedicated_portfolio(
            liabilities, reinvestment_rate, security_type, bonds, date
        )

        return apply_rounding(
            cash_flows, rounding if rounding is not None else self._rounding
        )

    def _get_immunized_holdings(
        self,
        liabilities: dict[str, float] | pd.Series | None,
        security_type: list[str] | str | None,
        bonds: list[str] | str | None,
        date: str | None,
    ) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.Series, date_type]:
        """
        The immunized portfolio and what it was solved with, see the methods that show it.

        Returns:
            tuple: The Treasuries by CUSIP, what is bought of each in units of 100 of par, what one
            unit pays and the liabilities by the years until then, the Treasury zero-coupon curve
            and the price date.

        Raises:
            InvalidArgumentError: If a security type has no fixed payments, a liability has no
                date, is not above zero or not after the price date, or no mix of the Treasuries
                has the duration and the convexity of the liabilities.
        """
        treasuries, payments, amounts, price_date = self._treasuries_for_liabilities(
            liabilities, security_type, bonds, date, in_time=False
        )
        due = pd.Series(
            amounts.to_numpy(), index=_years_until(amounts.index, price_date)
        )
        zero_curve = self._latest_zero_curve("United States", str(price_date))
        holdings = immunization_model.get_immunized_portfolio(
            treasuries["Full Price"], payments, due, zero_curve
        )

        return treasuries, _whole_units(holdings), payments, due, zero_curve, price_date

    @handle_errors
    def get_immunized_portfolio(
        self,
        liabilities: dict[str, float] | pd.Series | None = None,
        security_type: list[str] | str | None = None,
        bonds: list[str] | str | None = None,
        date: str | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Find the US Treasuries that keep up with the value of a series of future amounts when interest rates change:
        how much of which bill, note and bond to buy today, matched to the amounts by duration and convexity.

        What a future amount is worth today falls when rates rise and goes up when they fall. Bonds with the same value
        and the same duration gain or lose about as much, so the money for the amount is still there, whatever the rates
        do. That is what immunization means. Banks, insurers and pension funds use it for liabilities that no bond
        pays on the exact date. It takes only a few bonds of any maturity, where a dedicated portfolio needs bonds that
        mature before every amount, and in return it has to be rebalanced from time to time.

        The formula for the immunized portfolio is as follows:

        - Portfolio Convexity = sum(Weight_j * Convexity_j)
        - Portfolio Convexity >= Liability Convexity
        - sum(Weight_j * Duration_j) = Liability Duration
        - sum(Weight_j) = 1

        Where the Portfolio Convexity is as low as possible and $$Weight_j$$ is the value of bond j on the Treasury
        zero-coupon curve as a share of the value of the liabilities. The Fisher-Weil duration is the average time until
        the payments and the convexity the average of that time squared, both weighted with the value of each payment on
        the curve.

        With at least the convexity of the liabilities the bonds do not fall behind when all rates move up or down
        together. Much more of it means that the payments are spread out further than the amounts, which goes wrong when
        short and long rates move differently. The portfolio therefore has the lowest convexity that is enough. Among
        the portfolios with that convexity it is the cheapest one.

        Also known as: duration matching, Redington immunization, asset-liability matching, liability-driven investing,
        LDI, asset-liability management, ALM.

        For more information, see the following:

        - Redington, F.M. (1952). "Review of the Principles of Life-Office Valuations." Journal of the Institute of
          Actuaries, 78(3), 286-340.
        - Fisher, L. and Weil, R.L. (1971). "Coping with the Risk of Interest-Rate Fluctuations." The Journal of
          Business, 44(4), 408-431.
        - Zenios, S.A. (2007). "Practical Financial Optimization." Blackwell.

        Referenced against:
        - Y.K. Kwok, Duration and immunization (example 3.10 of Luenberger's Investment Science):
          https://www.math.hkust.edu.hk/~maykwok/Web_ppt/Duration/tsld016.htm
        - GAMSPy model library, Immunization (Consiglio, Nielsen and Zenios, section 4.4):
          https://gamspy.readthedocs.io/en/latest/examples/model_lib/Immunization.html

        Data source:
        - U.S. Department of the Treasury, Bureau of the Fiscal Service, FedInvest security prices
          (selectSecurityPriceDate):
          https://www.treasurydirect.gov/GA-FI/FedInvest/selectSecurityPriceDate
        - U.S. Department of the Treasury, Daily Treasury par yield curve rates:
          https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView?type=daily_treasury_yield_curve

        Args:
            liabilities (dict[str, float] | pd.Series | None, optional): The amounts to pay by the date they are due
                (YYYY-MM-DD), such as {"2036-12-31": 100000}. Defaults to None, 10,000 a year for the next ten years,
                counted from the date of the prices.
            security_type (list[str] | str | None, optional): The kind of Treasury to choose from, or several (a list
                or a comma-separated string). Options are: "Bill", "Note", "Bond", None (all three). Defaults to None.
            bonds (list[str] | str | None, optional): The CUSIPs (or US ISINs) to choose from, a list or a
                comma-separated string. Defaults to None, every Treasury bill, note and bond.
            date (str | None, optional): The day of the prices (YYYY-MM-DD). Defaults to None, the latest day with
                prices.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which
                uses the rounding of the class.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: One row per Treasury to buy, indexed by CUSIP, with the Security Type, Coupon, Maturity,
            Price, Accrued Interest, Duration, Convexity, Par Amount, Cost, Weight (the share of the total cost) and
            Price Date, sorted by maturity.

        Notes:
        - The par amounts are rounded up to 100, the smallest amount of a Treasury, so the bonds are worth slightly more
          than the liabilities.
        - The durations of the bonds and the liabilities move apart as time passes and rates change, so the portfolio
          has to be solved for again from time to time. The immunized surplus shows both after a change of the rates.
        - Only a move of all rates by the same amount is covered. The dedicated portfolio does not depend on the rates
          at all, but needs bonds that mature before every amount.
        - TIPS and floating rate notes are left out, because what they pay is not known today.
        - For bonds or a curve of your own use `immunization_model.get_immunized_portfolio`.
        - Related measures: the immunized surplus, the dedicated portfolio, the duration, the convexity.

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome()

        fixedincome.get_immunized_portfolio(liabilities={"2036-12-31": 100000}, date="2026-11-05")
        ```

        Which returns:

        | CUSIP     | Security Type   |   Coupon | Maturity   |   Price |   Accrued Interest |   Duration |   Convexity |   Par Amount |    Cost |   Weight | Price Date   |
        |:----------|:----------------|---------:|:-----------|--------:|-------------------:|-----------:|------------:|-------------:|--------:|---------:|:-------------|
        | 91282CRF0 | Note            |   0.0462 | 2036-08-15 | 98.4375 |             1.0306 |     7.8676 |     71.1491 |        37900 | 37698.4 |   0.6147 | 2026-11-05   |
        | 912810RU4 | Bond            |   0.0288 | 2046-11-15 | 70.0312 |             1.3594 |    13.8286 |    243.226  |        33100 | 23630.3 |   0.3853 | 2026-11-05   |
        """
        treasuries, holdings, payments, _, zero_curve, price_date = (
            self._get_immunized_holdings(liabilities, security_type, bonds, date)
        )
        measures = immunization_model.get_fisher_weil_measures(payments, zero_curve)
        portfolio = _purchases(treasuries.join(measures), holdings, price_date)

        return apply_rounding(
            portfolio[
                [
                    "Security Type",
                    "Coupon",
                    "Maturity",
                    "Price",
                    "Accrued Interest",
                    "Duration",
                    "Convexity",
                    "Par Amount",
                    "Cost",
                    "Weight",
                    "Price Date",
                ]
            ],
            rounding if rounding is not None else self._rounding,
        )

    @handle_errors
    def get_immunized_surplus(
        self,
        liabilities: dict[str, float] | pd.Series | None = None,
        shifts: list[float] | str | None = None,
        security_type: list[str] | str | None = None,
        bonds: list[str] | str | None = None,
        date: str | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Test an immunized portfolio of US Treasuries: what its bonds and the future amounts they are for are worth when
        all interest rates rise or fall by the same amount at once, and what is left.

        An immunized portfolio (see the immunized portfolio of the same module) has the value, the duration and at least
        the convexity of a series of future amounts, so the surplus should stay close to zero or above it for every
        shift. For a single amount it grows with the size of the shift in both directions.

        The formula for the immunized surplus is as follows:

        - Value_h = sum(CF_t * P(t) * e^(-h * t))
        - Surplus_h = Bond Value_h - Liability Value_h

        Where $$CF_t$$ is what the bonds pay, or what is due, t years from the date of the prices, $$P(t)$$ the discount
        factor of the Treasury zero-coupon curve and h the shift of the continuously compounded zero rates.

        The two durations are equal for the rates of today. How far they are apart after a shift tells how soon the
        portfolio has to be rebalanced. The longer duration is the side that gains more when rates fall further.

        Also known as: immunization test, duration gap analysis, asset-liability stress test, interest rate stress test.

        For more information, see the following:

        - Redington, F.M. (1952). "Review of the Principles of Life-Office Valuations." Journal of the Institute of
          Actuaries, 78(3), 286-340.
        - Luenberger, D.G. (1998). "Investment Science." Oxford University Press.

        Referenced against:
        - Y.K. Kwok, Duration and immunization (table of example 3.10 of Luenberger's Investment Science):
          https://www.math.hkust.edu.hk/~maykwok/Web_ppt/Duration/Duration.pdf

        Data source:
        - U.S. Department of the Treasury, Bureau of the Fiscal Service, FedInvest security prices
          (selectSecurityPriceDate):
          https://www.treasurydirect.gov/GA-FI/FedInvest/selectSecurityPriceDate
        - U.S. Department of the Treasury, Daily Treasury par yield curve rates:
          https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView?type=daily_treasury_yield_curve

        Args:
            liabilities (dict[str, float] | pd.Series | None, optional): The amounts to pay by the date they are due
                (YYYY-MM-DD), such as {"2036-12-31": 100000}. Defaults to None, 10,000 a year for the next ten years,
                counted from the date of the prices.
            shifts (list[float] | str | None, optional): The shifts of the zero rates as decimals, e.g. [-0.01, 0.01].
                Defaults to None, -200, -100, -50, -25, 0, 25, 50, 100 and 200 basis points.
            security_type (list[str] | str | None, optional): The kind of Treasury to choose from, or several (a list
                or a comma-separated string). Options are: "Bill", "Note", "Bond", None (all three). Defaults to None.
            bonds (list[str] | str | None, optional): The CUSIPs (or US ISINs) to choose from, a list or a
                comma-separated string. Defaults to None, every Treasury bill, note and bond.
            date (str | None, optional): The day of the prices (YYYY-MM-DD). Defaults to None, the latest day with
                prices.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which
                uses the rounding of the class.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: One row per shift (labelled in basis points, such as '-100bp') with the Bond Value, the
            Liability Value, the Surplus, the Bond Duration and the Liability Duration.

        Notes:
        - The bonds are valued on the Treasury zero-coupon curve, like the liabilities, so their value for no shift
          differs slightly from the cost of the portfolio.
        - The par amounts are rounded up to 100, which leaves a small surplus for no shift.
        - Related measures: the immunized portfolio, the rate shift ladder, the dedicated cash flows.

        As an example:

        ```python
        from financetoolkit import FixedIncome

        fixedincome = FixedIncome()

        fixedincome.get_immunized_surplus(liabilities={"2036-12-31": 100000}, date="2026-11-05")
        ```

        Which returns:

        | Rate Shift   |   Bond Value |   Liability Value |   Surplus |   Bond Duration |   Liability Duration |
        |:-------------|-------------:|------------------:|----------:|----------------:|---------------------:|
        | -200bp       |      75597.6 |           74980.4 |  617.28   |         10.8606 |              10.1616 |
        | -100bp       |      67937.4 |           67735.5 |  201.98   |         10.5081 |              10.1616 |
        | -50bp        |      64488.1 |           64379.9 |  108.236  |         10.3346 |              10.1616 |
        | -25bp        |      62850.1 |           62765   |   85.1154 |         10.2485 |              10.1616 |
        | 0bp          |      61266.8 |           61190.6 |   76.2356 |         10.1629 |              10.1616 |
        | +25bp        |      59736.2 |           59655.7 |   80.4871 |         10.0779 |              10.1616 |
        | +50bp        |      58256.1 |           58159.3 |   96.8264 |          9.9933 |              10.1616 |
        | +100bp       |      55440   |           55278.1 |  161.899  |          9.8259 |              10.1616 |
        | +200bp       |      50334.6 |           49936.9 |  397.646  |          9.4975 |              10.1616 |
        | CUSIP     | Security Type   |   Coupon | Maturity   |    Price |   Accrued Interest |   Duration |   Convexity |   Par Amount |    Cost |   Weight | Price Date   |
        |:----------|:----------------|---------:|:-----------|---------:|-------------------:|-----------:|------------:|-------------:|--------:|---------:|:-------------|
        | 91282CLR0 | Note            |   0.0412 | 2029-10-31 |  98.875  |             0.057  |     2.8398 |      8.319  |        36400 | 36011.2 |   0.4601 | 2026-11-05   |
        | 91282CRV5 | Note            |   0.0488 | 2033-10-31 | 101.062  |             0.0673 |     6.0059 |     39.6525 |        16100 | 16281.9 |   0.208  | 2026-11-05   |
        | 91282CPZ8 | Note            |   0.0412 | 2036-02-15 |  94.9062 |             0.9192 |     7.6766 |     66.6166 |        27100 | 25968.7 |   0.3318 | 2026-11-05   |
        """
        shift_values = (
            [0.0, *curve_risk_model.DEFAULT_SHIFTS]
            if shifts is None
            else [float(value) for value in helpers.split_values(shifts)]
        )
        _, holdings, payments, due, zero_curve, _ = self._get_immunized_holdings(
            liabilities, security_type, bonds, date
        )
        surplus = immunization_model.get_immunized_surplus(
            holdings, payments, due, zero_curve, sorted(set(shift_values))
        )
        surplus.index = [
            f"{shift * 10_000:+g}bp" if shift else "0bp" for shift in surplus.index
        ]

        return apply_rounding(
            surplus.rename_axis("Rate Shift"),
            rounding if rounding is not None else self._rounding,
        )
