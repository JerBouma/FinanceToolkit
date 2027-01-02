"""Bond Model Module"""

import math

import numpy as np
import pandas as pd

from financetoolkit.helpers import get_annuity_factor
from financetoolkit.utilities.error_model import InvalidArgumentError

# The largest gap between the price at a solved yield or spread and the price it solves for,
# as a share of that price (0.1%).
RESIDUAL_PRICE_TOLERANCE = 0.001

# A price far above the cash flows of a bond, such as ten times par, only has a yield that is
# too negative to be realistic.
LOWEST_REALISTIC_RATE = -0.1


def get_number_of_periods(years_to_maturity: float, frequency: int) -> int:
    """
    The number of coupons until maturity.

    A maturity that is a whole number of periods is not truncated: 0.29 years of 100
    periods a year is 28.999999999999996 periods in floating point, and 29 coupons. A
    maturity between coupon dates counts the coupon of the current, partial period too
    (2.75 years of semi-annual coupons is 6 coupons); `get_cash_flow_periods` gives the
    fractional time at which each of them is paid.

    Args:
        years_to_maturity (float): The number of years until the bond matures.
        frequency (int): The number of coupon payments per year, at least 1.

    Returns:
        int: The number of coupon periods.

    Raises:
        ValueError: If the years to maturity are not positive, as a bond that has matured
            has no cash flows left to price, or the frequency is below 1.
    """
    if not frequency >= 1:
        raise InvalidArgumentError(
            f"The frequency must be at least 1 payment a year, got {frequency}."
        )
    if not years_to_maturity > 0:
        raise InvalidArgumentError(
            f"The years to maturity must be positive, got {years_to_maturity}: a matured bond has no "
            "cash flows left to price."
        )

    periods = years_to_maturity * frequency
    whole_periods = round(periods)

    if math.isclose(periods, whole_periods, abs_tol=1e-9):
        return whole_periods

    return math.ceil(periods)


def get_accrued_fraction(years_to_maturity: float, frequency: int) -> float:
    """
    The share of the current coupon period that has already elapsed.

    The coupon schedule is counted back from maturity, so a maturity of 2.75 years with
    semi-annual coupons has its next coupon in 0.25 years and lies half a period past
    the previous coupon date: the accrued fraction is 0.5. On a coupon date it is 0.

    Referenced against:
    - QuantLib, FixedRateBond: https://www.quantlib.org/reference/class_quant_lib_1_1_fixed_rate_bond.html

    Args:
        years_to_maturity (float): The number of years until the bond matures.
        frequency (int): The number of coupon payments per year, at least 1.

    Returns:
        float: The elapsed fraction of the current coupon period, from 0 up to (not including) 1.

    Raises:
        ValueError: If the frequency is below 1.
    """
    if not frequency >= 1:
        raise InvalidArgumentError(
            f"The frequency must be at least 1 payment a year, got {frequency}."
        )
    periods = years_to_maturity * frequency

    # Floating point noise on a coupon date (28.999999999999996 periods) is not a partial period.  # noqa: E501
    if math.isclose(periods, round(periods), abs_tol=1e-9):
        return 0.0

    return get_number_of_periods(years_to_maturity, frequency) - periods


def get_cash_flow_periods(years_to_maturity: float, frequency: int) -> np.ndarray:
    """
    The time, in coupon periods from today, at which each remaining coupon is paid.

    The schedule runs back from maturity in whole periods, so the first coupon falls
    after the unexpired part of the current period: for 2.75 years of semi-annual coupons
    the coupons are paid after 0.5, 1.5, ..., 5.5 periods (0.25, 0.75, ..., 2.75 years).
    On a coupon date these are simply 1, 2, ..., n. Dividing by `frequency` gives the
    times in years.

    Referenced against:
    - QuantLib, FixedRateBond: https://www.quantlib.org/reference/class_quant_lib_1_1_fixed_rate_bond.html

    Args:
        years_to_maturity (float): The number of years until the bond matures.
        frequency (int): The number of coupon payments per year, at least 1.

    Returns:
        np.ndarray: The payment times in periods, the last one being years_to_maturity * frequency.
    """
    total_periods = get_number_of_periods(years_to_maturity, frequency)
    accrued_fraction = get_accrued_fraction(years_to_maturity, frequency)

    return np.arange(1, total_periods + 1, dtype=float) - accrued_fraction


def _get_dirty_bond_price(
    par_value: float,
    coupon_rate: float,
    years_to_maturity: float,
    yield_to_maturity: float,
    frequency: int,
    years_to_redemption: float | None = None,
    redemption_price: float | None = None,
) -> float:
    """
    The full (dirty) price: every remaining cash flow discounted at the yield to maturity
    over its fractional number of periods, accrued interest included.

    A redemption before maturity (a call) receives the coupons paid up to and including
    the redemption date, then the redemption price plus the coupon accrued since the last
    coupon date before it, all on the bond's own coupon schedule (which runs back from
    maturity).

    Args:
        par_value (float): The face value of the bond.
        coupon_rate (float): The annual coupon rate (in decimal).
        years_to_maturity (float): The number of years until the bond matures.
        yield_to_maturity (float): The yield to maturity of the bond (in decimal).
        frequency (int): The number of coupon payments per year, at least 1.
        years_to_redemption (float | None): The number of years until the bond is
            redeemed. Defaults to None, at maturity.
        redemption_price (float | None): The amount paid at redemption. Defaults to None,
            the par value.

    Returns:
        float: The dirty price of the bond.
    """
    periods = get_cash_flow_periods(years_to_maturity, frequency)
    coupon_payment = (par_value * coupon_rate) / frequency

    if years_to_redemption is None:
        redemption_period = periods[-1]
        accrued_at_redemption = 0.0
    else:
        # A NumPy float gives inf or NaN, not an error, at a rate without a price.
        redemption_period = np.float64(years_to_redemption * frequency)
        # The coupons paid up to the redemption date, one on that date included (floating point noise aside).  # noqa: E501
        periods = periods[periods <= redemption_period + 1e-9]
        accrued_at_redemption = coupon_payment * get_accrued_fraction(
            years_to_maturity - years_to_redemption, frequency
        )

    discount_factors = (1 + yield_to_maturity / frequency) ** -periods
    redemption = par_value if redemption_price is None else redemption_price

    # The principal (or call price) is repaid at the last payment time, with the last coupon at maturity or on a coupon date.  # noqa: E501
    return float(
        coupon_payment * discount_factors.sum()
        + (redemption + accrued_at_redemption)
        * (1 + yield_to_maturity / frequency) ** -redemption_period
    )


def get_accrued_interest(
    par_value: float, coupon_rate: float, years_to_maturity: float, frequency: int
) -> float:
    """
    The coupon interest accrued since the previous coupon date, which the buyer pays the
    seller on top of the clean price.

    The formula is as follows:

        Accrued Interest = Coupon Rate * Par Value / m * Accrued Fraction

    where m = frequency and the accrued fraction is the elapsed share of the current
    coupon period (see `get_accrued_fraction`), measured in periods of equal length (a
    30/360-style count). It is zero on a coupon date.

    Referenced against:
    - QuantLib, FixedRateBond: https://www.quantlib.org/reference/class_quant_lib_1_1_fixed_rate_bond.html

    Args:
        par_value (float): The face value of the bond.
        coupon_rate (float): The annual coupon rate (in decimal).
        years_to_maturity (float): The number of years until the bond matures.
        frequency (int): The number of coupon payments per year, at least 1.

    Returns:
        float: The accrued interest, in the same currency units as par_value.
    """
    accrued_fraction = get_accrued_fraction(years_to_maturity, frequency)

    return par_value * coupon_rate / frequency * accrued_fraction


# A step can end at a rate without a price, or with an infinite one.
@np.errstate(over="ignore", divide="ignore", invalid="ignore")
def solve_with_secant_method(
    function,
    guess: float,
    tolerance: float,
    max_iterations: int,
    residual_tolerance: float = np.inf,
) -> float:
    """
    Find the rate at which a function is zero with the secant method, starting from the
    guess and, when that does not converge, from 0. A rate found from 0 is only returned when
    it is above -10%.

    Args:
        function (Callable): The function of the rate to find the root of.
        guess (float): The rate to start from.
        tolerance (float): The step size below which the rate is accepted.
        max_iterations (int): The maximum number of steps.
        residual_tolerance (float, optional): The largest absolute value of the function at
            which a rate is a root. The steps can become small far from a root (where the
            function flattens out, e.g. a bond price at high yields), so a rate is only
            returned when the function is also close to zero there. Defaults to infinity,
            which accepts any rate the steps settle on.

    Returns:
        float: The rate, or NaN when it does not converge to a root.
    """
    # The price of a long bond is nearly flat at the guess and steep near a low yield, which
    # throws the steps far off. From 0 they approach such a yield from its steep side.
    for start in (guess, 0.0):
        # The second starting point differs from the first even for a guess of 0.
        previous_rate = start
        rate = start + max(abs(start) * 0.1, 1e-4)

        for _ in range(max_iterations):
            value, previous_value = function(rate), function(previous_rate)

            if value == previous_value:
                # A flat step cannot be extrapolated; the rate is only accepted as the root
                # when the function is already zero there.
                if value == 0:
                    return rate
                break

            next_rate = rate - value * (rate - previous_rate) / (value - previous_value)

            if abs(next_rate - rate) < tolerance:
                is_root = abs(function(next_rate)) <= residual_tolerance
                if is_root and (start == guess or next_rate > LOWEST_REALISTIC_RATE):
                    return next_rate
                break

            previous_rate, rate = rate, next_rate

    return np.nan


def get_bond_price(
    par_value: float,
    coupon_rate: float,
    years_to_maturity: float,
    yield_to_maturity: float,
    frequency: int = 1,
):
    """
    Calculate the price of a bond: what its remaining coupons and principal are worth today,
    the present value of its cash flows at the yield to maturity.

    Every cash flow is discounted at the yield to maturity, which is treated as a
    nominal annual rate compounded `frequency` times per year — i.e. the per-period
    discount rate is `yield_to_maturity / frequency` and each cash flow is discounted
    over its time in periods. This is the standard bond-market convention (semi-annual
    compounding for U.S. Treasuries and corporates, annual for most European government
    bonds) rather than continuous compounding.

    The coupon schedule runs back from maturity, so a maturity that is not a whole number
    of periods (2.5 years of annual coupons) places today inside a coupon period: the
    next coupon is paid after the unexpired fraction of that period and every later cash
    flow a whole period after it. The price returned is the **clean** price, the quoted
    price without the coupon interest accrued since the previous coupon date, which
    matches the market convention. On a
    coupon date the accrued interest is zero and the clean and dirty prices coincide.

    Also known as: present value of a bond, clean price, quoted price.

    The formula is as follows:

    - Dirty Price = sum(i=1..n, (Coupon Rate * Par Value / m) / (1 + y / m)^(t_i)) + Par Value / (1 + y / m)^(t_n)
    - Price = Dirty Price - Coupon Rate * Par Value / m * a

    where m is the `frequency`, y the yield to maturity, n is the number of remaining coupons,
    a is the elapsed fraction of the current coupon period (0 on a coupon date) and
    $$t_i = i - a$$ is the time of the i-th cash flow in periods, so $$t_n = `years_to_maturity` * m$$.

    A yield of zero, a coupon rate of zero (a zero-coupon bond) and a negative yield
    are all handled correctly; only a yield of $$-m$$ (as a decimal) or below is undefined.

    For more information, see:

    - Fabozzi, F.J. (2016). "Bond Markets, Analysis, and Strategies." Pearson, 9th edition.

    Referenced against:
    - QuantLib, BondFunctions.cleanPrice: https://www.quantlib.org/reference/struct_quant_lib_1_1_bond_functions.html

    Args:
        par_value (float): The face value of the bond.
        coupon_rate (float): The annual coupon rate (in decimal).
        years_to_maturity (float): The number of years until the bond matures.
        yield_to_maturity (float): The yield to maturity of the bond (in decimal).
        frequency (int): The number of coupon payments per year. Defaults to 1.

    Returns:
        float: The clean price of the bond.
    """
    if frequency <= 0:
        raise InvalidArgumentError(
            "The frequency must be a positive number of payments per year."
        )

    # The quoted (clean) price excludes the accrued coupon the buyer pays on top, so a 2.5 year bond at its coupon yield prices close to par (99.97) instead of at par plus half a coupon.  # noqa: E501
    return _get_dirty_bond_price(
        par_value, coupon_rate, years_to_maturity, yield_to_maturity, frequency
    ) - get_accrued_interest(par_value, coupon_rate, years_to_maturity, frequency)


def get_current_yield(par_value: float, coupon_rate: float, bond_price: float):
    """
    Calculate the current yield of a bond: the annual coupon income as a share of the price
    paid for the bond.

    Args:
        par_value (float): The face value of the bond.
        coupon_rate (float): The annual coupon rate (in decimal).
        bond_price (float): The current market price of the bond.

    Returns:
        float: The current yield of the bond.
    """
    for name, value in (("par_value", par_value), ("bond_price", bond_price)):
        if np.any(np.asarray(value) <= 0):
            raise InvalidArgumentError(
                f"{name} must be above 0, not {value!r}. A bond with no {name.replace('_', ' ')} "
                "has no current yield."
            )
    current_yield = (coupon_rate * par_value) / bond_price

    return current_yield


def get_effective_yield(coupon_rate: float, frequency: int) -> float:
    """
    Calculate the effective yield of a bond: the annual return on its coupons when each
    coupon is reinvested at the same rate, the coupon rate compounded over the year.

    The effective yield restates a nominal (stated) annual coupon rate on a compounded
    basis, by assuming every coupon received during the year is reinvested at the same
    rate until year-end. Whenever coupons are paid more than once a year the effective
    yield therefore exceeds the nominal coupon rate; when they are paid annually the two
    are identical.

    Note the convention this function deliberately follows: the input is the bond's
    **coupon rate**, not its yield to maturity, so the result is the effective annual
    rate earned on the coupon stream of a bond bought at par. It is not the effective
    annual yield to maturity of a bond trading away from par — for that, pass the yield
    to maturity in place of the coupon rate, since the algebra is the same conversion of
    a nominal annual rate compounded `frequency` times per year into an effective annual
    rate.

    Also known as: effective annual yield, effective annual rate, annual equivalent rate.

    The formula is as follows:

        Effective Yield = (1 + Coupon Rate / m)^m - 1

    where m = frequency.

    For more information, see:

    - Fabozzi, F.J. (2016). "Bond Markets, Analysis, and Strategies." Pearson, 9th edition.

    Args:
        coupon_rate (float): The annual coupon rate (in decimal).
        frequency (int): The number of coupon payments per year, at least 1.

    Returns:
        float: The effective yield of the bond.
    """
    if frequency <= 0:
        raise InvalidArgumentError(
            "The frequency must be a positive number of payments per year."
        )
    if np.any(np.asarray(coupon_rate) <= -frequency):
        # At -100% a coupon period or below the compounding turns a loss of more than the
        # whole coupon into a smaller one (a -300% coupon paid twice a year would read as
        # -75%), which no reinvestment earns.
        raise InvalidArgumentError(
            f"coupon_rate must be above {-frequency} (above -100% a coupon period), "
            f"not {coupon_rate!r}."
        )

    return (1 + (coupon_rate / frequency)) ** frequency - 1


def get_yield_to_maturity(
    par_value: float,
    coupon_rate: float,
    years_to_maturity: float,
    bond_price: float,
    frequency: int,
    guess: float = 0.05,
    tolerance: float = 0.0001,
    max_iterations: int = 100,
):
    """
    Calculate the yield to maturity of a bond using the secant method: the single annual
    return the bond earns when bought at its price and held to maturity, with every coupon
    reinvested at that rate.

    The yield is the nominal annual rate, compounded `frequency` times per year, at which
    `get_bond_price` returns `bond_price`. The price is therefore read as a clean
    (quoted) price, and a maturity between coupon dates discounts each cash flow over its
    fractional number of periods.

    Args:
        par_value (float): The face value of the bond.
        coupon_rate (float): The annual coupon rate (in decimal).
        years_to_maturity (float): The number of years until the bond matures.
        bond_price (float): The current clean (quoted) market price of the bond.
        frequency (int): The number of coupon payments per year, at least 1.
        guess (float): Initial guess for the yield to maturity. Defaults to 0.05.
        tolerance (float): The desired level of accuracy. Defaults to 0.0001.
        max_iterations (int): Maximum number of iterations to perform. Defaults to 100.

    Returns:
        float: The yield to maturity of the bond, or NaN when no yield prices the bond at
        bond_price.
    """

    # The same pricing as get_bond_price, so a price it returns is inverted to the yield it was priced at.  # noqa: E501
    def bond_value(ytm):
        return (
            get_bond_price(par_value, coupon_rate, years_to_maturity, ytm, frequency)
            - bond_price
        )

    # A yield whose price is more than 0.1% of the price away from it is no solution: the
    # steps also become small where the price flattens out at high yields.
    return solve_with_secant_method(
        bond_value,
        guess,
        tolerance,
        max_iterations,
        residual_tolerance=RESIDUAL_PRICE_TOLERANCE * max(abs(bond_price), 1),
    )


def get_yield_to_call(
    par_value: float,
    coupon_rate: float,
    years_to_maturity: float,
    years_to_call: float,
    call_price: float,
    bond_price: float,
    frequency: int,
    guess: float = 0.05,
    tolerance: float = 0.0001,
    max_iterations: int = 100,
) -> float:
    """
    Calculate the yield to call of a callable bond using the secant method: the yield to
    maturity of the bond if the issuer redeems it at the call price on the call date
    (Fabozzi, Bond Markets, Analysis, and Strategies, chapter 3).

    The yield is the nominal annual rate, compounded `frequency` times per year (the
    bond-equivalent yield for semi-annual coupons), at which the coupons up to the call
    date and the call price on that date are worth the price, with the same conventions as
    `get_yield_to_maturity`: the price is the clean (quoted) price, the accrued interest is
    added to it, and every cash flow is discounted over its fractional number of periods.

    The coupon schedule is the bond's own, running back from maturity. A call date on a
    coupon date receives that coupon and the call price, which is what Excel's YIELD
    returns with the call date as maturity and the call price as redemption. A call date
    between coupon dates receives the call price plus the coupon accrued since the
    previous coupon date, as an issuer redeeming between coupon dates pays it.

    Also known as: YTC, yield to first call, yield to par call.

    The formula is as follows, solved for y:

    - Price + C * a = sum(i=1..k, C / (1 + y / m)^(t_i)) + (Call Price + C * a_c) / (1 + y / m)^(t_c)

    where $$C = Coupon Rate * Par Value / m$$ is the coupon per period, m is the `frequency`, a is
    the elapsed fraction of the current coupon period (0 on a coupon date), $$t_i = i - a$$
    is the time of the i-th coupon in periods, k the number of coupons up to and including the
    call date, $$t_c = `years_to_call` * m$$ is the time of the call and $$a_c$$ is the elapsed
    fraction of the coupon period the call date falls in (0 when it is a coupon date).

    For more information, see:

    - Fabozzi, F.J. (2016). "Bond Markets, Analysis, and Strategies." Pearson, 9th edition.

    Referenced against:
    - QuantLib, BondFunctions.yield: https://www.quantlib.org/reference/struct_quant_lib_1_1_bond_functions.html

    Args:
        par_value (float): The face value of the bond.
        coupon_rate (float): The annual coupon rate (in decimal).
        years_to_maturity (float): The number of years until the bond matures.
        years_to_call (float): The number of years until the call date, at most
            years_to_maturity.
        call_price (float): The price the issuer pays on the call date, in the same units as
            par_value (e.g. 102 for a call at 102% of a par value of 100).
        bond_price (float): The current clean (quoted) market price of the bond.
        frequency (int): The number of coupon payments per year, at least 1.
        guess (float): Initial guess for the yield to call. Defaults to 0.05.
        tolerance (float): The desired level of accuracy. Defaults to 0.0001.
        max_iterations (int): Maximum number of iterations to perform. Defaults to 100.

    Returns:
        float: The yield to call of the bond (in decimal), or NaN when no yield prices the
        bond at bond_price.

    Raises:
        ValueError: If the call date is not after today or after the maturity date.

    The bond in the example yields 5.22% to maturity but 5.16% if it is called in five years.

    As an example:

    ```python
    from financetoolkit.fixedincome.bonds import bond_model

    # A 6% bond with 10 years to maturity, callable at 103 in 5 years, priced at 106.
    bond_model.get_yield_to_call(
        par_value=100,
        coupon_rate=0.06,
        years_to_maturity=10,
        years_to_call=5,
        call_price=103,
        bond_price=106,
        frequency=2,
    )
    ```

    Which returns:

    ```
    0.051569435615871954
    ```
    """
    if not 0 < years_to_call <= years_to_maturity:
        raise InvalidArgumentError(
            f"The years to call must be positive and at most the years to maturity "
            f"({years_to_maturity}), got {years_to_call}."
        )

    dirty_price = bond_price + get_accrued_interest(
        par_value, coupon_rate, years_to_maturity, frequency
    )

    def bond_value(ytc):
        return (
            _get_dirty_bond_price(
                par_value,
                coupon_rate,
                years_to_maturity,
                ytc,
                frequency,
                years_to_redemption=years_to_call,
                redemption_price=call_price,
            )
            - dirty_price
        )

    return solve_with_secant_method(
        bond_value,
        guess,
        tolerance,
        max_iterations,
        residual_tolerance=RESIDUAL_PRICE_TOLERANCE * max(abs(bond_price), 1),
    )


def get_yield_to_worst(
    par_value: float,
    coupon_rate: float,
    years_to_maturity: float,
    call_schedule: list[tuple[float, float]] | dict[float, float],
    bond_price: float,
    frequency: int,
    guess: float = 0.05,
    tolerance: float = 0.0001,
    max_iterations: int = 100,
) -> float:
    """
    Calculate the yield to worst of a callable bond: the lowest of its yield to maturity and
    its yield to every call date of the call schedule, the yield an investor receives if the
    issuer redeems the bond at the moment least favourable to the investor (Fabozzi, Bond
    Markets, Analysis, and Strategies, chapter 3).

    It is the yield callable corporate and municipal bonds are commonly quoted at.

    Every yield follows the conventions of `get_yield_to_maturity` and `get_yield_to_call`:
    a clean price, the bond's own coupon schedule and a nominal annual rate compounded
    `frequency` times per year (the bond-equivalent yield for semi-annual coupons). A bond
    priced above its call price is usually worst to a call date, as the premium is lost
    sooner. A bond priced below par usually has a yield to worst equal to its yield to
    maturity, since a call at par or above returns the discount sooner.

    The call schedule holds the fixed-price calls only: a make-whole call redeems at the
    present value of the remaining cash flows at a Treasury yield plus a spread, which is
    usually below the bond's own yield, so the call price is above the bond's value and the
    yield to that call above the yield to maturity: it is not the worst and is left out by
    convention. A bond that is callable at any time from a date on is entered with that
    date and its call price. Call dates that are not after today, or after maturity, are
    skipped, as is a call on the maturity date at or above par: the yield to maturity is then
    the lower one.

    Also known as: YTW, lowest yield.

    The formula is as follows:

    - YTW = min(YTM, YTC_min)

    where YTM is the yield to maturity and $$YTC_min$$ the lowest of the yields $$YTC_1$$ to $$YTC_k$$, with
    $$YTC_j$$ the yield to the j-th call date at its call price, see `get_yield_to_call`.

    For more information, see:

    - Fabozzi, F.J. (2016). "Bond Markets, Analysis, and Strategies." Pearson, 9th edition.

    Args:
        par_value (float): The face value of the bond.
        coupon_rate (float): The annual coupon rate (in decimal).
        years_to_maturity (float): The number of years until the bond matures.
        call_schedule (list[tuple[float, float]] | dict[float, float]): The call dates and
            their call prices, as (years to call, call price) pairs or a dictionary of call
            prices by years to call, e.g. [(5, 103), (7, 101.5), (9, 100)]. The years to a
            call date are the years to maturity less the years from the call date to
            maturity in the bond's day count, so that the call falls on the bond's own
            coupon schedule.
        bond_price (float): The current clean (quoted) market price of the bond.
        frequency (int): The number of coupon payments per year, at least 1.
        guess (float): Initial guess for the yields. Defaults to 0.05.
        tolerance (float): The desired level of accuracy. Defaults to 0.0001.
        max_iterations (int): Maximum number of iterations to perform. Defaults to 100.

    Returns:
        float: The yield to worst of the bond (in decimal), or NaN when one of the yields
        does not price the bond at bond_price.

    In the example the worst is the call in seven years: the yields to the three calls are
    5.157%, 5.149% and 5.158% and the yield to maturity is 5.222%.

    As an example:

    ```python
    from financetoolkit.fixedincome.bonds import bond_model

    # A 6% bond with 10 years to maturity priced at 106, callable at 103 in 5 years,
    # at 101.5 in 7 years and at par in 9 years.
    bond_model.get_yield_to_worst(
        par_value=100,
        coupon_rate=0.06,
        years_to_maturity=10,
        call_schedule=[(5, 103), (7, 101.5), (9, 100)],
        bond_price=106,
        frequency=2,
    )
    ```

    Which returns:

    ```
    0.05148938270856816
    ```
    """
    calls = call_schedule.items() if isinstance(call_schedule, dict) else call_schedule

    yields = [
        get_yield_to_maturity(
            par_value,
            coupon_rate,
            years_to_maturity,
            bond_price,
            frequency,
            guess,
            tolerance,
            max_iterations,
        )
    ]
    for years_to_call, call_price in calls:
        # A call date that has passed can no longer be exercised, and a call on the
        # maturity date at or above par yields no less than the redemption at par.
        if 0 < years_to_call < years_to_maturity or (
            years_to_call == years_to_maturity and call_price < par_value
        ):
            yields.append(
                get_yield_to_call(
                    par_value,
                    coupon_rate,
                    years_to_maturity,
                    years_to_call,
                    call_price,
                    bond_price,
                    frequency,
                    guess,
                    tolerance,
                    max_iterations,
                )
            )

    # NaN propagates: a yield that cannot be solved leaves the worst unknown.
    return float(np.min(yields))


def get_macaulays_duration(
    par_value, coupon_rate, years_to_maturity, yield_to_maturity, frequency
):
    """
    Calculate Macaulay's duration of a bond: the average time, in years, until its cash
    flows are received, each weighted by its share of the bond's present value.

    Macaulay's duration is a measure of the weighted average time until the bond's cash flows are received.
    It takes into account the timing and amount of each cash flow, as well as the yield to maturity.

    Because each cash flow is discounted with the same per-period rate and the same
    (fractional) payment times that `get_bond_price` uses, the weights are the present
    values of the cash flows as a share of the bond's full (dirty) price, and the time
    attached to each weight is expressed in **years** ($$t_i / `frequency`$$), so the result is
    in years regardless of the coupon frequency and never exceeds the maturity.

    Also known as: Macaulay duration, weighted average time to cash flow.

    The formula is as follows:

    - Macaulay Duration = sum(i=1..n, (t_i / m) * PV(CF_i)) / Dirty Price

    where m is the `frequency`, $$t_i$$ is the time of the i-th cash flow in periods (i minus the
    elapsed fraction of the current coupon period, see `get_cash_flow_periods`) and
    $$PV(CF_i)$$ is its present value, discounted at $$(1 + y / m)^(t_i)$$. On a coupon date the
    dirty price equals the price `get_bond_price` returns.

    For more information, see:

    - Macaulay, F.R. (1938). "Some Theoretical Problems Suggested by the Movements of Interest Rates, Bond Yields
    and Stock Prices in the United States Since 1856." National Bureau of Economic Research.

    Referenced against:
    - QuantLib, BondFunctions.duration: https://www.quantlib.org/reference/struct_quant_lib_1_1_bond_functions.html

    Args:
        par_value (float): The face value of the bond.
        coupon_rate (float): The annual coupon rate (in decimal).
        years_to_maturity (float): The number of years until the bond matures.
        yield_to_maturity (float): The yield to maturity of the bond (in decimal).
        frequency (int): The number of coupon payments per year, at least 1.

    Returns:
        float: The Macaulay's duration of the bond.
    """
    periods = get_cash_flow_periods(years_to_maturity, frequency)
    cash_flows = np.full(periods.size, (par_value * coupon_rate) / frequency)
    # The principal is repaid with the last coupon, the same moment the price discounts it to.  # noqa: E501
    cash_flows[-1] += par_value

    present_values = cash_flows * (1 + yield_to_maturity / frequency) ** -periods

    # The weights are shares of the dirty price (the sum of all present values), the price the duration is a sensitivity of.  # noqa: E501
    macaulays_duration = float(
        ((periods / frequency) * present_values).sum() / present_values.sum()
    )

    return macaulays_duration


def get_modified_duration(
    par_value, coupon_rate, years_to_maturity, yield_to_maturity, frequency
):
    """
    Calculate the modified duration of a bond: the percentage change in its price for a
    change of one percentage point in its yield.

    The modified duration of a bond measures the sensitivity of its price to changes in yield to maturity.
    It is a useful metric for assessing the interest rate risk associated with a bond investment.

    It is Macaulay's duration divided by one plus the **per-period** yield, i.e. the yield
    to maturity divided by the coupon frequency. Dividing by ($$1 + y$$) instead of
    ($$1 + y / m$$) is a common error that overstates the sensitivity of a semi-annual bond;
    the per-period division is what makes modified duration equal to the analytical
    -(dP/dy) / P of the pricing formula, with P the full (dirty) price; the accrued
    interest does not depend on the yield, so dP/dy is the same for the clean price.

    Also known as: modified duration, adjusted duration, volatility of a bond.

    The formula is as follows:

        Modified Duration = Macaulay's Duration / ($$1 + y / m$$)

    where m = frequency and y = yield to maturity. It estimates the percentage price
    change for a one unit (100 percentage point) change in yield, so a modified duration
    of 4.18 implies a 4.18% price fall for a 100 basis point rise in yield.

    For more information, see:

    - Hicks, J.R. (1939). "Value and Capital." Oxford University Press.

    Referenced against:
    - QuantLib, BondFunctions.duration: https://www.quantlib.org/reference/struct_quant_lib_1_1_bond_functions.html

    Args:
        par_value (float): The face value of the bond.
        coupon_rate (float): The annual coupon rate (in decimal).
        years_to_maturity (float): The number of years until the bond matures.
        yield_to_maturity (float): The yield to maturity of the bond (in decimal).
        frequency (int): The number of coupon payments per year, at least 1.

    Returns:
        float: The modified duration of the bond.
    """
    macaulays_duration = get_macaulays_duration(
        par_value, coupon_rate, years_to_maturity, yield_to_maturity, frequency
    )

    # Calculate modified duration
    modified_duration = macaulays_duration / (1 + yield_to_maturity / frequency)

    return modified_duration


def get_effective_duration(
    par_value,
    coupon_rate,
    years_to_maturity,
    yield_to_maturity,
    frequency,
    yield_change=0.01,
):
    """
    Calculate the effective duration of a bond: the percentage change in its price for a
    change of one percentage point in its yield, measured by repricing the bond with the
    yield shifted up and down.

    The effective duration of a bond measures the sensitivity of the bond's price to changes in the yield to maturity.
    It provides an estimate of the percentage change in the bond's price for a given change in yield.

    Unlike Macaulay's and modified duration, which are analytical yield-duration statistics derived from a fixed
    schedule of cash flows, effective duration is obtained by actually repricing the bond after shifting its yield to
    maturity up and down by the same amount. The bond is repriced in **both** directions and the two prices are
    differenced symmetrically around the starting price: a one-sided shift would inherit the curvature (convexity) of
    the price-yield relationship and systematically understate the true sensitivity — by roughly 3% for a 5-year bond
    and by more than 10% for a 30-year bond at a 100 basis point shift.

    Also known as: approximate modified duration.

    The formula is as follows:

        Effective Duration = (V- - V+) / (2 * V0 * Δy)

    where V- is the price after the yield is lowered by Δy, V+ is the price after the
    yield is raised by Δy, V0 is the starting price and Δy = `yield_change`. The prices are
    full (dirty) prices, as for modified duration; on a coupon date they equal the price
    `get_bond_price` returns.

    For more information, see:

    - Fabozzi, F.J. (2007). "Fixed Income Analysis." 2nd edition, CFA Institute Investment Series, Wiley.

    Args:
        par_value (float): The face value of the bond.
        coupon_rate (float): The annual coupon rate (in decimal).
        years_to_maturity (float): The number of years until the bond matures.
        yield_to_maturity (float): The initial yield to maturity of the bond (in decimal).
        frequency (int): The number of coupon payments per year, at least 1.
        yield_change (float): The size of the shift applied to the yield, up and down
            (in decimal). Defaults to 0.01 (100 basis points).

    Returns:
        float: The effective duration of the bond.
    """
    # Dirty prices, so that the result is comparable to modified duration between coupon dates.  # noqa: E501
    initial_price = _get_dirty_bond_price(
        par_value, coupon_rate, years_to_maturity, yield_to_maturity, frequency
    )

    # Reprice symmetrically around the starting yield, so that the curvature of the price-yield relationship cancels out instead of biasing the estimate downwards.  # noqa: E501
    price_increased = _get_dirty_bond_price(
        par_value,
        coupon_rate,
        years_to_maturity,
        yield_to_maturity + yield_change,
        frequency,
    )
    price_decreased = _get_dirty_bond_price(
        par_value,
        coupon_rate,
        years_to_maturity,
        yield_to_maturity - yield_change,
        frequency,
    )

    # Calculate effective duration
    effective_duration = (price_decreased - price_increased) / (
        2 * initial_price * yield_change
    )

    return effective_duration


def get_dollar_duration(
    par_value, coupon_rate, years_to_maturity, yield_to_maturity, frequency
):
    """
    Calculate the bond's dollar duration: the change in its price, in currency, for a change
    of one percentage point in its yield.

    The dollar duration is calculated by multiplying the bond's modified duration by the bond's full
    (dirty) price and dividing the result by 100, so that it expresses the price change for a 1
    percentage point change in the yield to maturity. On a coupon date the dirty price equals the
    price `get_bond_price` returns.

    Args:
        par_value (float): The face value of the bond.
        coupon_rate (float): The annual coupon rate (in decimal).
        years_to_maturity (float): The number of years until the bond matures.
        yield_to_maturity (float): The yield to maturity of the bond (in decimal).
        frequency (int): The number of coupon payments per year, at least 1.

    Returns:
        float: The dollar duration of the bond.
    """
    # Calculate modified duration
    modified_duration = get_modified_duration(
        par_value, coupon_rate, years_to_maturity, yield_to_maturity, frequency
    )

    # Modified duration is a share of the dirty price, so the currency change is too.
    bond_price = _get_dirty_bond_price(
        par_value, coupon_rate, years_to_maturity, yield_to_maturity, frequency
    )

    # Calculate dollar duration
    dollar_duration = modified_duration * bond_price / 100

    return dollar_duration


def get_dv01(par_value, coupon_rate, years_to_maturity, yield_to_maturity, frequency):
    """
    Calculate DV01 (Dollar Value of 01) of a bond: the change in its price, in currency, for
    a change of one basis point in its yield.

    DV01 is the change in a bond's price, expressed as a currency amount per `par_value`
    of face, caused by a one basis point (0.01%) change in its yield. Where modified
    duration is a percentage sensitivity, DV01 is an absolute one, which is what makes it
    the natural unit for sizing a hedge: a position is hedged when the DV01 of the hedge
    instrument, multiplied by its notional, offsets the DV01 of the position.

    It is computed by repricing the bond one basis point above and one basis point below
    the current yield and halving the difference, so the estimate is centred on the
    current yield rather than biased by the curvature of the price-yield relationship.

    Also known as: PV01, BPV, price value of a basis point, basis point value.

    The formula is as follows:

        DV01 = (Price(y - 0.0001) - Price(y + 0.0001)) / 2

    Numerically this equals Modified Duration * Dirty Price / 10,000; the accrued
    interest does not move with the yield, so the clean and dirty price changes are equal.

    For more information, see:

    - Fabozzi, F.J. (2007). "Fixed Income Analysis." 2nd edition, CFA Institute Investment Series, Wiley.

    Args:
        par_value (float): The face value of the bond.
        coupon_rate (float): The annual coupon rate (in decimal).
        years_to_maturity (float): The number of years until the bond matures.
        yield_to_maturity (float): The yield to maturity of the bond (in decimal).
        frequency (int): The number of coupon payments per year, at least 1.

    Returns:
        float: The DV01 of the bond, in the same currency units as par_value.
    """
    # Average absolute price change over a symmetric 1bp shift, via get_bond_price.
    yield_decreased = yield_to_maturity - 0.0001  # 1 basis point decrease
    yield_increased = yield_to_maturity + 0.0001  # 1 basis point increase

    price_decreased = get_bond_price(
        par_value, coupon_rate, years_to_maturity, yield_decreased, frequency
    )
    price_increased = get_bond_price(
        par_value, coupon_rate, years_to_maturity, yield_increased, frequency
    )

    # Calculate the change in bond price for a 1 basis point change in yield
    dv01 = (price_decreased - price_increased) / 2

    return dv01


def get_convexity(
    par_value, coupon_rate, years_to_maturity, yield_to_maturity, frequency
):
    """
    Calculate the convexity of a bond: how much its duration changes with the yield, the
    curvature of the price-yield relationship that duration alone leaves out.

    Convexity measures the curvature of the price-yield relationship, i.e. the rate at
    which a bond's duration itself changes as the yield changes. Duration alone treats
    that relationship as a straight line, which understates the price gain from a yield
    fall and overstates the price loss from a yield rise; convexity is the second-order
    term that corrects for this.

    It is computed here as the annualised effective convexity, obtained by repricing the
    bond one basis point above and one basis point below the current yield rather than
    from a closed-form cash flow sum. Being expressed per unit (not per period) of annual
    yield, it plugs directly into the second-order price approximation without any
    frequency rescaling, and it already carries the $$1 / (1 + y / m)^2$$ curvature of the
    discount function rather than requiring it to be applied separately.

    Also known as: effective convexity, second-order price sensitivity.

    The formula is as follows:

        Convexity = (Price(y + Δy) + Price(y - Δy) - 2 * Price(y)) / (Price(y) * Δy^2)

    with Δy = 0.0001 and full (dirty) prices, which matches the convexity of QuantLib's BondFunctions
    between coupon dates. It is consumed as the second term of
    %ΔPrice ≈ -Modified Duration * Δy + 0.5 * Convexity * Δy^2 — see
    `get_taylor_price_change`.

    For more information, see:

    - Redington, F.M. (1952). "Review of the Principles of Life-office Valuations." Journal of the Institute of
    Actuaries, 78(3), 286-340.
    - Fabozzi, F.J. (2007). "Fixed Income Analysis." 2nd edition, CFA Institute Investment Series, Wiley.

    Referenced against:
    - QuantLib, BondFunctions.convexity: https://www.quantlib.org/reference/struct_quant_lib_1_1_bond_functions.html

    Args:
        par_value (float): The face value of the bond.
        coupon_rate (float): The annual coupon rate (in decimal).
        years_to_maturity (float): The number of years until the bond matures.
        yield_to_maturity (float): The yield to maturity of the bond (in decimal).
        frequency (int): The number of coupon payments per year, at least 1.

    Returns:
        float: The convexity of the bond.
    """
    # Calculate bond price at current yield
    bond_price = _get_dirty_bond_price(
        par_value, coupon_rate, years_to_maturity, yield_to_maturity, frequency
    )

    # Calculate bond price when yield decreases by 1 basis point
    yield_decreased = yield_to_maturity - 0.0001  # 1 basis point decrease
    bond_price_down = _get_dirty_bond_price(
        par_value, coupon_rate, years_to_maturity, yield_decreased, frequency
    )

    # Calculate bond price when yield increases by 1 basis point
    yield_increased = yield_to_maturity + 0.0001  # 1 basis point increase
    bond_price_up = _get_dirty_bond_price(
        par_value, coupon_rate, years_to_maturity, yield_increased, frequency
    )

    # Calculate convexity
    convexity = (bond_price_up + bond_price_down - 2 * bond_price) / (
        bond_price * 0.0001**2
    )

    return convexity


def get_bond_price_from_curve(
    par_value: float,
    coupon_rate: float,
    years_to_maturity: float,
    spot_rates: pd.Series,
    frequency: int,
    clean: bool = True,
) -> float:
    """
    Calculate the price of a bond from the yield curve: what its cash flows are worth when
    each is discounted with the zero/spot rate for that specific cash flow's maturity,
    rather than a single flat yield to maturity as `get_bond_price` does.

    The spot rates are read as nominal annual rates compounded `frequency` times per
    year, so a cash flow paid after $$t_i$$ periods ($$t_i / `frequency`$$ years, see
    `get_cash_flow_periods`) is discounted by $$(1 + S(t_i / `frequency`) / `frequency`)^(t_i)$$, with
    $$S(tau)$$ the spot rate at $$tau$$ years.
    The rate applied to a cash flow that falls in between two maturities present in
    `spot_rates` is obtained through linear interpolation, and the principal is
    discounted together with the last coupon at the maturity itself. This is the
    building block used by `get_z_spread` (which shifts the curve uniformly) and
    `get_key_rate_duration` (which bumps a single point on the curve).

    Args:
        par_value (float): The face value of the bond.
        coupon_rate (float): The annual coupon rate (in decimal).
        years_to_maturity (float): The number of years until the bond matures.
        spot_rates (pd.Series): The zero-coupon (spot) yield curve, indexed by
            maturity in years (in decimal).
        frequency (int): The number of coupon payments per year, at least 1.
        clean (bool): Whether to return the clean price, without the accrued interest
            (see `get_accrued_interest`), as `get_bond_price` does. Defaults to True.

    Returns:
        float: The price of the bond as implied by the spot curve.
    """
    spot_rates_sorted = spot_rates.sort_index()
    periods = get_cash_flow_periods(years_to_maturity, frequency)

    cash_flows = np.full(periods.size, (par_value * coupon_rate) / frequency)
    cash_flows[-1] += par_value

    # Each cash flow at its own (fractional) time, so the principal and the last coupon share the maturity's rate and exponent.  # noqa: E501
    period_rates = np.interp(
        periods / frequency,
        spot_rates_sorted.index.to_numpy(dtype=float),
        spot_rates_sorted.to_numpy(dtype=float),
    )
    bond_price = float((cash_flows * (1 + period_rates / frequency) ** -periods).sum())

    if clean:
        bond_price -= get_accrued_interest(
            par_value, coupon_rate, years_to_maturity, frequency
        )

    return bond_price


def get_z_spread(
    par_value: float,
    coupon_rate: float,
    years_to_maturity: float,
    bond_price: float,
    spot_rates: pd.Series,
    frequency: int = 1,
    guess: float = 0.01,
    tolerance: float = 0.0001,
    max_iterations: int = 100,
) -> float:
    """
    Calculate the zero-volatility spread (Z-spread) of a bond using the secant method: the
    constant spread over the zero/spot curve at which the discounted cash flows equal the
    bond's price, the extra yield the bond pays over the curve.

    The Z-spread is the constant spread that, when added uniformly to every point of a
    benchmark zero-coupon (spot) yield curve, makes the present value of the bond's
    discounted cash flows equal to its observed market price. Unlike a simple yield
    spread (the bond's yield to maturity minus a benchmark yield of the same maturity),
    the Z-spread is measured against the entire curve, which makes it a more accurate
    measure of a bond's compensation for credit and liquidity risk because it does not
    assume a flat curve between now and maturity.

    Also known as: zero-volatility spread, static spread.

    The formula to solve for the Z-spread (Z) is as follows:

    - Bond Price = sum(i=1..n, Coupon / m / (1 + (S(t_i / m) + Z) / m)^(t_i)) +
      Par Value / (1 + (S(t_n / m) + Z) / m)^(t_n) - Accrued Interest

    where m is the `frequency`, $$S(tau)$$ the spot rate at $$tau$$ years and $$t_i$$ is the time of the
    i-th cash flow in periods (see `get_cash_flow_periods`), so $$t_n / m = `years_to_maturity`$$. The
    spot rates are read as nominal annual rates compounded m times per year and the bond price as a clean
    (quoted) price; the accrued interest is zero on a coupon date.

    Because this equation cannot be solved for Z in closed form, it is solved
    iteratively using the secant method — the same numerical approach used by
    `get_yield_to_maturity`.

    For more information, see:

    - Fabozzi, F.J. (2016). "Bond Markets, Analysis, and Strategies." Pearson, 9th edition.

    Shares similar logic:
    - QuantLib, BondFunctions.zSpread: https://www.quantlib.org/reference/struct_quant_lib_1_1_bond_functions.html

    Args:
        par_value (float): The face value of the bond.
        coupon_rate (float): The annual coupon rate (in decimal).
        years_to_maturity (float): The number of years until the bond matures.
        bond_price (float): The current clean (quoted) market price of the bond.
        spot_rates (pd.Series): The benchmark zero-coupon (spot) yield curve, indexed
            by maturity in years (in decimal), compounded `frequency` times per year.
        frequency (int): The number of coupon payments per year. Defaults to 1.
        guess (float): Initial guess for the Z-spread. Defaults to 0.01.
        tolerance (float): The desired level of accuracy. Defaults to 0.0001.
        max_iterations (int): Maximum number of iterations to perform. Defaults to 100.

    Returns:
        float: The Z-spread of the bond (in decimal), or numpy.nan if the method fails to converge.

    Raises:
        TypeError: If spot_rates is not a pandas Series.
    """
    if not isinstance(spot_rates, pd.Series):
        raise TypeError(
            f"Expected spot_rates to be a pandas Series, received {type(spot_rates)} instead."
        )

    # Define the function to solve
    def price_difference(spread):
        shifted_curve = spot_rates + spread
        return (
            get_bond_price_from_curve(
                par_value, coupon_rate, years_to_maturity, shifted_curve, frequency
            )
            - bond_price
        )

    return solve_with_secant_method(
        price_difference,
        guess,
        tolerance,
        max_iterations,
        residual_tolerance=RESIDUAL_PRICE_TOLERANCE * max(abs(bond_price), 1),
    )


def get_bond_equivalent_yield(
    discount_yield: float, days_to_maturity: float, days_in_year: int = 365
) -> float:
    """
    Convert a money-market discount yield (e.g. quoted for Treasury bills) into a
    bond-equivalent yield (BEY): the yield of the bill on the same footing as the
    semi-annual yield of a coupon bond.

    Money-market instruments such as Treasury bills are often quoted on a discount-yield
    basis, which understates the actual return an investor earns because it is computed
    on the face value rather than the (lower) purchase price, and uses a 360-day year
    rather than a 365-day year. The bond-equivalent yield restates the discount yield on
    a basis that is comparable to coupon-bearing bonds, making it possible to compare a
    T-bill's return directly against notes and bonds.

    Also known as: BEY, coupon-equivalent yield, investment rate.

    Two formulas apply, because a bill maturing in more than half a year would pay a
    coupon along the way if it were a note, so its equivalent yield has to be compounded
    once. With y the days in the year, for a bill with half a year (y / 2 days) or less
    remaining the simple restatement suffices:

    $$BEY = y * Discount Yield / (360 - Days to Maturity * Discount Yield)$$

    For a longer bill the U.S. Treasury (31 CFR 356, Appendix B) solves the semi-annually
    compounded relationship $$1 / Price = (1 + BEY / 2) * (1 + (t - y / 2) * BEY / y)$$ for BEY,
    which gives:

    $$BEY = (-2 * t / y + 2 * sqrt((t / y)^2 - (2 * t / y - 1) * (1 - 1 / Price))) / (2 * t / y - 1)$$

    where t is the `days_to_maturity` and $$Price = 1 - Discount Yield * t / 360$$ is the purchase
    price per unit of face value. Applying the simple formula beyond half a year ignores
    that intermediate compounding and overstates the yield: the simple formula spreads
    the whole return over the year without letting the first half-year's interest earn
    interest, so it needs a higher rate (4.2265% instead of 4.1829% for a 364-day bill at
    a 4% discount yield).

    The year is the one following the issue date: 365 days, or 366 when the period from the
    issue date to the same date a year later contains a 29 February. A 366-day year raises
    the yield by about 1/365 of itself, more than a basis point for a yield above 3.65%.

    For more information, see:

    - Fabozzi, F.J. (2016). "Bond Markets, Analysis, and Strategies." Pearson, 9th edition.

    Args:
        discount_yield (float): The money-market discount yield of the instrument (in decimal).
        days_to_maturity (float): The number of days until the instrument matures.
        days_in_year (int): The days in the year following the issue date. Options are: 365, 366.
            Defaults to 365.

    Returns:
        float: The bond-equivalent yield (in decimal).

    Raises:
        TypeError: If discount_yield or days_to_maturity are not a float or int.
        ValueError: If days_to_maturity is not positive or days_in_year is not 365 or 366.
    """
    if not isinstance(discount_yield, int | float):
        raise TypeError(
            f"Expected discount_yield to be a float or int, received {type(discount_yield)} instead."
        )
    if not isinstance(days_to_maturity, int | float):
        raise TypeError(
            f"Expected days_to_maturity to be a float or int, received {type(days_to_maturity)} instead."
        )
    if days_to_maturity <= 0:
        raise InvalidArgumentError("days_to_maturity must be greater than 0.")
    if days_in_year not in (365, 366):
        raise InvalidArgumentError(
            f"days_in_year must be 365 or 366, received {days_in_year}."
        )

    # A bill of half a year or less pays nothing before maturity, so the discount yield only has to be restated onto the purchase price and a full year. At exactly half a year the compounded formula below degenerates to this same expression while its denominator goes to zero, so that point is routed here as well.  # noqa: E501
    if days_to_maturity <= days_in_year / 2:
        return (days_in_year * discount_yield) / (
            360 - days_to_maturity * discount_yield
        )

    # Beyond that, an equivalent note would have paid a coupon at the six month point, so the Treasury's semi-annually compounded solution is used instead.  # noqa: E501
    # Use the rationalized quadratic root so there is no catastrophic cancellation as
    # days_to_maturity approaches days_in_year / 2 or as discount_yield approaches 0.
    discount = discount_yield * days_to_maturity
    denom = 360 - discount
    year_fraction = days_to_maturity / days_in_year

    if (
        np.isinf(discount)
        and np.isfinite(discount_yield)
        and np.isfinite(days_to_maturity)
    ):
        # Product overflowed from finite inputs: the exact limit of
        # discount / (360 - discount) is -1.
        one_over_price_minus_one = -1.0
    else:
        one_over_price_minus_one = discount / denom
        if denom == 0 and np.isinf(one_over_price_minus_one):
            # Preserve the infinite limit for NumPy zero-price inputs
            # (Python floats raise ZeroDivisionError on the division above).
            return one_over_price_minus_one

    discriminant = year_fraction**2 + (2 * year_fraction - 1) * one_over_price_minus_one

    bond_equivalent_yield = (2 * one_over_price_minus_one) / (
        year_fraction + np.sqrt(discriminant)
    )

    return bond_equivalent_yield


def get_key_rate_duration(
    par_value: float,
    coupon_rate: float,
    years_to_maturity: float,
    spot_rates: pd.Series,
    key_rate_maturity: float,
    frequency: int = 1,
    yield_change: float = 0.0001,
) -> float:
    """
    Calculate the key rate duration of a bond for a single maturity point on the yield
    curve: the percentage change in its price when only that point of the curve moves, its
    exposure to that part of the curve.

    Whereas `get_effective_duration` assumes the entire yield curve shifts in parallel by
    the same amount, key rate duration measures the bond's price sensitivity to a shock
    at a single tenor of the curve (e.g. only the 5-year point), while every other point
    on the curve is left unchanged. Because the bond's cash flows are discounted using
    linear interpolation between the curve's tenors, a shock at an inner tenor tapers off
    linearly towards the neighboring tenors and has no effect beyond them. The curve is
    held flat beyond its first and last tenors, so a shock at the first tenor moves every
    cash flow paid before it in full (and a shock at the last tenor every cash flow paid
    after it). Summing the key rate durations across every tenor on the curve
    approximately reproduces the bond's effective (parallel-shift) duration, but key
    rate duration additionally reveals which segment of the curve the bond's price is
    most exposed to — information that is essential for constructing curve-neutral hedges or identifying "twist" risk.

    Also known as: partial duration, rate-specific duration.

    The formula is as follows:

    - Key Rate Duration = -(Price(r_k + Delta y) - Price(r_k - Delta y)) / (2 * Price(r) * Delta y)

    where only the rate at the `key_rate_maturity` tenor ($$r_k$$) is bumped up or down by
    $$Delta y = `yield_change`$$, all other tenors of the curve (r) are held fixed, and Price is
    calculated by discounting each cash flow with the (possibly interpolated) curve rate
    for that cash flow's maturity — see `get_bond_price_from_curve`. The prices are full
    (dirty) prices, as for `get_modified_duration`, and the spot rates are read as
    nominal annual rates compounded `frequency` times per year.

    For more information, see:

    - Ho, T.S.Y. (1992). "Key Rate Durations: Measures of Interest Rate Risks." The Journal of Fixed Income, 2(2),
    29-44.

    Args:
        par_value (float): The face value of the bond.
        coupon_rate (float): The annual coupon rate (in decimal).
        years_to_maturity (float): The number of years until the bond matures.
        spot_rates (pd.Series): The zero-coupon (spot) yield curve used to discount the
            bond's cash flows, indexed by maturity in years (in decimal).
        key_rate_maturity (float): The maturity, in years, of the curve point to shock.
            Must be one of the maturities present in the index of `spot_rates`.
        frequency (int): The number of coupon payments per year. Defaults to 1.
        yield_change (float): The size of the shock applied to the key rate, up and down
            (in decimal). Defaults to 0.0001 (1 basis point).

    Returns:
        float: The key rate duration of the bond for the given maturity point.

    Raises:
        TypeError: If spot_rates is not a pandas Series.
        ValueError: If key_rate_maturity is not one of the maturities in spot_rates.
    """
    if not isinstance(spot_rates, pd.Series):
        raise TypeError(
            f"Expected spot_rates to be a pandas Series, received {type(spot_rates)} instead."
        )
    if key_rate_maturity not in spot_rates.index:
        raise InvalidArgumentError(
            f"key_rate_maturity {key_rate_maturity} was not found in the index of "
            "spot_rates. Please provide one of the maturities present in the curve: "
            f"{list(spot_rates.index)}"
        )

    # Dirty prices, so that the key rate durations add up to a duration of the full price between coupon dates too.  # noqa: E501
    base_price = get_bond_price_from_curve(
        par_value, coupon_rate, years_to_maturity, spot_rates, frequency, clean=False
    )

    spot_rates_up = spot_rates.copy()
    spot_rates_up.loc[key_rate_maturity] += yield_change
    price_up = get_bond_price_from_curve(
        par_value, coupon_rate, years_to_maturity, spot_rates_up, frequency, clean=False
    )

    spot_rates_down = spot_rates.copy()
    spot_rates_down.loc[key_rate_maturity] -= yield_change
    price_down = get_bond_price_from_curve(
        par_value,
        coupon_rate,
        years_to_maturity,
        spot_rates_down,
        frequency,
        clean=False,
    )

    key_rate_duration = -(price_up - price_down) / (2 * base_price * yield_change)

    return key_rate_duration


def get_taylor_price_change(
    par_value: float,
    coupon_rate: float,
    years_to_maturity: float,
    yield_to_maturity: float,
    frequency: int,
    yield_change: float,
) -> float:
    """
    Estimate the percentage change in a bond's price for a given change in yield: the price
    change that a second-order Taylor series expansion of modified duration and convexity
    gives.

    Modified duration alone only captures the first-order (linear) relationship between
    a bond's price and its yield, which understates the price increase for a yield
    decrease and overstates the price decrease for a yield increase because the true
    price-yield relationship is curved (convex), not linear. Adding a convexity term
    corrects for this curvature and produces a substantially more accurate estimate,
    especially for larger yield changes.

    Also known as: duration-convexity approximation, second-order price approximation.

    The formula is as follows:

        %ΔPrice ≈ -Modified Duration * Δy + 0.5 * Convexity * Δy^2

    The percentage is a change of the full (dirty) price, on which both duration and
    convexity are measured; on a coupon date it equals the price `get_bond_price`
    returns. This function calls `get_modified_duration` and `get_convexity` directly rather than
    recomputing them.

    For more information, see:

    - Redington, F.M. (1952). "Review of the Principles of Life-office Valuations." Journal of the Institute of
    Actuaries, 78(3), 286-340.
    - Fabozzi, F.J. (2007). "Fixed Income Analysis." 2nd edition, CFA Institute Investment Series, Wiley.

    Args:
        par_value (float): The face value of the bond.
        coupon_rate (float): The annual coupon rate (in decimal).
        years_to_maturity (float): The number of years until the bond matures.
        yield_to_maturity (float): The current yield to maturity of the bond (in decimal).
        frequency (int): The number of coupon payments per year, at least 1.
        yield_change (float): The hypothetical change in yield to maturity (in decimal),
            e.g. 0.01 for a 100 basis point increase or -0.005 for a 50 basis point decrease.

    Returns:
        float: The estimated percentage change in the bond's price (in decimal).
    """
    modified_duration = get_modified_duration(
        par_value, coupon_rate, years_to_maturity, yield_to_maturity, frequency
    )
    convexity = get_convexity(
        par_value, coupon_rate, years_to_maturity, yield_to_maturity, frequency
    )

    price_change_pct = (
        -modified_duration * yield_change + 0.5 * convexity * yield_change**2
    )

    return price_change_pct


def get_bond_cash_flows(
    par_value: float, coupon_rate: float, years_to_maturity: float, frequency: int = 1
) -> pd.Series:
    """
    Calculate the remaining cash flows of a fixed coupon bond by payment time in years: a
    coupon of Coupon Rate * Par Value / m on every coupon date and the par value with the
    last coupon, on the schedule `get_bond_price` discounts (running back from maturity, see
    `get_cash_flow_periods`).

    These are the cash flows the curve risk measures of `curve_risk_model` take; the cash
    flows of a portfolio are the sum of those of its bonds.

    Args:
        par_value (float): The face value of the bond.
        coupon_rate (float): The annual coupon rate (in decimal).
        years_to_maturity (float): The number of years until the bond matures.
        frequency (int): The number of coupon payments per year. Defaults to 1.

    Returns:
        pd.Series: The cash flow amounts by payment time in years.
    """
    periods = get_cash_flow_periods(years_to_maturity, frequency)
    cash_flows = np.full(periods.size, par_value * coupon_rate / frequency)
    cash_flows[-1] += par_value

    return pd.Series(cash_flows, index=periods / frequency, name="Cash Flow")


AMORTIZATIONS = ("bullet", "linear", "annuity")


def get_amortizing_cash_flows(
    par_value: float,
    coupon_rate: float,
    years_to_maturity: float,
    frequency: int = 1,
    amortization: str = "annuity",
    sinking_fund: pd.Series | dict | None = None,
) -> pd.DataFrame:
    """
    Calculate the schedule of an amortizing or sinking fund bond: on every remaining coupon
    date the outstanding principal, the interest on it, the principal repaid and the total
    cash flow.

    Where a bullet bond repays its principal at maturity, an amortizing bond repays it along
    the way (a mortgage-style annuity or equal instalments), and a sinking fund bond retires
    set amounts on set dates with the rest at maturity.

    The formula is as follows:

    - Interest_k = Coupon Rate / m * Outstanding_k
    - Payment = Par Value * r / (1 - (1 + r)^(-n))
    - Principal_k = Payment - Interest_k
    - Principal_k = Par Value / n
    - Outstanding_{k+1} = Outstanding_k - Principal_k

    The Payment and the first $$Principal_k$$ line are the annuity, the second $$Principal_k$$ line the
    linear schedule, and a sinking fund repays $$Principal_k$$ as scheduled with the remainder at
    maturity. Here m = frequency, $$r = Coupon Rate / m$$ and n the number of remaining coupon dates. The
    schedule runs back from maturity as for `get_bond_price`, so between coupon dates the first
    payment carries the interest of the whole current period (part of which is accrued). The
    par value is the principal outstanding today.

    For more information, see Fabozzi (2012), Bond Markets, Analysis, and Strategies, 8th
    edition, chapter 2.

    Args:
        par_value (float): The principal outstanding today.
        coupon_rate (float): The annual coupon rate (in decimal).
        years_to_maturity (float): The number of years until the last payment.
        frequency (int, optional): The number of payments per year. Defaults to 1.
        amortization (str, optional): How the principal is repaid. Options are: "annuity"
            (equal total payments, as a mortgage), "linear" (equal principal payments),
            "bullet" (all at maturity). Defaults to "annuity".
        sinking_fund (pd.Series | dict | None, optional): The principal retired by payment time
            in years, each on the coupon date nearest to it, with what remains repaid at
            maturity; it replaces `amortization`. Defaults to None.

    Returns:
        pd.DataFrame: By payment time in years, the Outstanding (at the start of the period),
        Interest, Principal and Cash Flow.

    Raises:
        ValueError: If the amortization is unknown, or the sinking fund retires more than the
            par value or schedules a payment after maturity.
    """
    periods = get_cash_flow_periods(years_to_maturity, frequency)
    count = periods.size
    rate = coupon_rate / frequency

    if sinking_fund is not None:
        principal = np.zeros(count)
        for years, amount in pd.Series(sinking_fund, dtype=float).items():
            if float(years) > years_to_maturity + 1e-9:
                raise InvalidArgumentError(
                    f"The sinking fund payment at {years} years falls after maturity."
                )
            principal[np.abs(periods / frequency - float(years)).argmin()] += amount
        if principal.sum() > par_value + 1e-9:
            raise InvalidArgumentError(
                "The sinking fund retires more than the par value."
            )
        principal[-1] += par_value - principal.sum()
    elif amortization == "bullet":
        principal = np.zeros(count)
        principal[-1] = par_value
    elif amortization == "linear":
        principal = np.full(count, par_value / count)
    elif amortization == "annuity":
        payment = par_value / float(get_annuity_factor(rate, count))
        # The principal of an annuity grows by (1 + r) every period, the share of the
        # payment the falling interest leaves.
        principal = (payment - par_value * rate) * (1 + rate) ** np.arange(count)
    else:
        raise InvalidArgumentError(
            f"The amortization must be one of {', '.join(AMORTIZATIONS)}, got {amortization}."
        )

    outstanding = par_value - np.concatenate([[0.0], np.cumsum(principal)[:-1]])
    interest = rate * outstanding

    schedule = pd.DataFrame(
        {
            "Outstanding": outstanding,
            "Interest": interest,
            "Principal": principal,
            "Cash Flow": interest + principal,
        },
        index=periods / frequency,
    )
    schedule.index.name = "Years"

    return schedule


def get_amortizing_bond_measures(
    par_value: float,
    coupon_rate: float,
    years_to_maturity: float,
    frequency: int = 1,
    yield_to_maturity: float | None = None,
    bond_price: float | None = None,
    amortization: str = "annuity",
    sinking_fund: pd.Series | dict | None = None,
) -> pd.Series:
    """
    Calculate the price, yield, durations, convexity and weighted average life of an
    amortizing or sinking fund bond: how long the principal is outstanding on average and
    how its price responds to the yield, from the schedule of `get_amortizing_cash_flows`.

    Given the yield it returns the price, given the (clean) price it solves the yield.
    Because principal comes back before maturity, the duration and weighted average life of
    an amortizing bond are well below those of a bullet bond of the same maturity, which is
    why amortizing and sinking fund bonds are compared on their weighted average life rather
    than their maturity.

    The formula is as follows:

    - Dirty Price = sum(CF_k / (1 + y / m)^(t_k))
    - Price = Dirty Price - Interest_1 * a
    - Macaulay Duration = sum(t_k / m * CF_k / (1 + y / m)^(t_k)) / Dirty Price
    - Modified Duration = Macaulay Duration / (1 + y / m)
    - Convexity = sum(t_k * (t_k + 1) * CF_k / (1 + y / m)^(t_k + 2)) / (m^2 * Dirty Price)
    - DV_01 = (Price(y - 0.0001) - Price(y + 0.0001)) / 2
    - Weighted Average Life = sum(t_k / m * Principal_k) / sum(Principal_k)

    where $$DV_01$$ is the DV01, m = frequency, y is the yield to maturity (a nominal annual rate compounded m times a
    year, as for `get_bond_price`), $$t_k$$ the time of the k-th payment in periods, $$CF_k$$ its
    interest plus principal and a the elapsed fraction of the current period (zero on a coupon
    date). The convexity is the analytic second derivative, which `get_convexity` approximates
    with 1 basis point differences. For a bullet bond the measures equal those of
    `get_bond_price`, `get_macaulays_duration`, `get_modified_duration` and `get_dv01`.

    Referenced against:
    - QuantLib, AmortizingFixedRateBond: https://www.quantlib.org/reference/class_quant_lib_1_1_amortizing_fixed_rate_bond.html
    - QuantLib, BondFunctions: https://www.quantlib.org/reference/struct_quant_lib_1_1_bond_functions.html

    Args:
        par_value (float): The principal outstanding today.
        coupon_rate (float): The annual coupon rate (in decimal).
        years_to_maturity (float): The number of years until the last payment.
        frequency (int, optional): The number of payments per year. Defaults to 1.
        yield_to_maturity (float | None, optional): The yield to maturity (in decimal).
            Defaults to None, solved from `bond_price`.
        bond_price (float | None, optional): The clean price, used when no yield is given.
            Defaults to None.
        amortization (str, optional): How the principal is repaid. Options are: "annuity"
            (equal total payments), "linear" (equal principal payments), "bullet" (all at
            maturity). Defaults to "annuity".
        sinking_fund (pd.Series | dict | None, optional): The principal retired by payment time
            in years, see `get_amortizing_cash_flows`. Defaults to None.

    Returns:
        pd.Series: The Price (clean), Accrued Interest, Dirty Price, Yield to Maturity,
        Macaulay's Duration, Modified Duration, Convexity, DV01 and Weighted Average Life (in
        years).

    Raises:
        ValueError: If neither or both of yield_to_maturity and bond_price are given.
    """
    if (yield_to_maturity is None) == (bond_price is None):
        raise InvalidArgumentError(
            "Give either the yield_to_maturity or the bond_price."
        )

    schedule = get_amortizing_cash_flows(
        par_value,
        coupon_rate,
        years_to_maturity,
        frequency,
        amortization,
        sinking_fund,
    )
    periods = schedule.index.to_numpy(dtype=float) * frequency
    cash_flows = schedule["Cash Flow"].to_numpy(dtype=float)
    accrued_interest = float(schedule["Interest"].iloc[0]) * get_accrued_fraction(
        years_to_maturity, frequency
    )

    def dirty_price(rate: float) -> float:
        return float((cash_flows * (1 + rate / frequency) ** -periods).sum())

    if yield_to_maturity is None:
        target = float(bond_price)
        yield_to_maturity = solve_with_secant_method(
            lambda rate: dirty_price(rate) - accrued_interest - target,
            coupon_rate if coupon_rate > 0 else 0.05,
            1e-10,
            100,
            residual_tolerance=RESIDUAL_PRICE_TOLERANCE * max(abs(target), 1),
        )

    discounted = cash_flows * (1 + yield_to_maturity / frequency) ** -periods
    full_price = float(discounted.sum())
    macaulays_duration = float((periods / frequency * discounted).sum() / full_price)
    convexity = float(
        (periods * (periods + 1) * discounted).sum()
        / ((1 + yield_to_maturity / frequency) ** 2 * frequency**2 * full_price)
    )
    principal = schedule["Principal"].to_numpy(dtype=float)

    return pd.Series(
        {
            "Price": full_price - accrued_interest,
            "Accrued Interest": accrued_interest,
            "Dirty Price": full_price,
            "Yield to Maturity": yield_to_maturity,
            "Macaulay's Duration": macaulays_duration,
            "Modified Duration": macaulays_duration
            / (1 + yield_to_maturity / frequency),
            "Convexity": convexity,
            "DV01": (
                dirty_price(yield_to_maturity - 0.0001)
                - dirty_price(yield_to_maturity + 0.0001)
            )
            / 2,
            "Weighted Average Life": float(
                (periods / frequency * principal).sum() / principal.sum()
            ),
        }
    )
