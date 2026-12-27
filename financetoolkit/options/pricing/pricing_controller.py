"""Option Pricing Module"""

__docformat__ = "google"

import functools
import numbers
from typing import Literal

import numpy as np
import pandas as pd

from financetoolkit.options import helpers, options_model
from financetoolkit.options.numerical import finite_difference_model, monte_carlo_model
from financetoolkit.options.pricing import (
    american_model,
    binomial_trees_model,
    black_scholes_model,
    cev_model,
    compound_model,
    exotics_model,
    path_dependent_model,
    structured_model,
)
from financetoolkit.utilities import logger_model
from financetoolkit.utilities.dataframe_model import filter_shown_columns
from financetoolkit.utilities.error_model import (
    InvalidArgumentError,
    check_option,
    handle_errors,
    validate_window,
)
from financetoolkit.utilities.sources_model import track_sources
from financetoolkit.utilities.statistics_model import (
    apply_rounding,
    calculate_standardization,
)

# ruff: noqa: E501

logger = logger_model.get_logger()

# The observation dates of a structured note per year, and the longest maturity it is valued for.
OBSERVATIONS_PER_YEAR = {"monthly": 12, "quarterly": 4, "semi-annual": 2, "annual": 1}
MAX_NOTE_YEARS = 30


@filter_shown_columns
@track_sources
class PricingOptions:
    """
    Option pricing: Black-Scholes (also with cash dividends), binomial trees (Cox-Ross-Rubinstein, Jarrow-Rudd, Tian, Trigeorgis, Leisen-Reimer, exact inversion), Monte Carlo, Garman-Kohlhagen, Black-76 on futures, the CEV model, American approximations (Bjerksund-Stensland, Barone-Adesi-Whaley, Ju-Zhong, QD+) and the QD fixed point, binary, barrier (single, double, partial-time, soft and discretely watched), Asian (geometric and arithmetic), lookback and touch options, chooser, forward-start and cliquet options, autocallable notes and barrier reverse convertibles, put-call parity and strategy payoffs.
    """

    @handle_errors
    def get_black_scholes_model(
        self,
        start_date: str | None = None,
        put_option: bool = False,
        strike_price_range: float = 0.25,
        strike_step_size: float = 5,
        strike_price: float | list[float] | None = None,
        expiration_time_range: int = 30,
        days_to_expiration: int | list[int] | None = None,
        risk_free_rate: float | None = None,
        dividend_yield: float | None = None,
        dividends: Literal["yield", "escrowed", "haug_haug_lewis"] = "yield",
        show_input_info: bool = False,
        rounding: int | None = None,
        standardize: bool = False,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Black Scholes Model: what European calls and puts on each ticker are worth today, for a range
        of strike prices and times to expiration, when the stock follows a lognormal process with a constant
        volatility.

        The Black Scholes Model gives the value of a European option, one that can only be exercised at expiration,
        when the price of the underlying stock follows a lognormal process with a constant volatility. It gives the
        theoretical value of an option and, with that, the potential risks and rewards of a position. A long put
        held to hedge a portfolio, for example, can be valued with it to see what the protection is worth.

        The Black Scholes Model is based on several assumptions, including the following:

        - The option is European and can only be exercised at expiration.
        - The underlying stock follows a lognormal distribution.
        - The risk-free rate and volatility of the underlying stock are known and constant.
        - The returns on the underlying stock are normally distributed.

        The formula for the Black Scholes Model is as follows:

        - d_1 = (ln(S / K) + (r - q + sigma^2 / 2) * t) / (sigma * sqrt(t))
        - d_2 = d_1 - sigma * sqrt(t)
        - Call Option Price = S * exp(-q * t) * N(d_1) - K * exp(-r * t) * N(d_2)
        - Put Option Price = K * exp(-r * t) * N(-d_2) - S * exp(-q * t) * N(-d_1)

        Where S is the stock price, K is the strike price, r is the continuously compounded risk free rate, q is the
        continuous dividend yield, $$sigma$$ is the annualized volatility, t is the time to expiration in years and N is
        the cumulative standard normal distribution.

        The model price is only as good as its volatility input, and here that input is realised (historical)
        volatility, while traded options are priced off implied volatility, which can differ from it and varies by
        strike and expiry. The Black Scholes value is therefore a benchmark to compare with the market prices of the
        option chains, from which the market's volatility can be backed out as the implied volatility. Deep
        out-of-the-money options are most sensitive to that choice, since the model's flat volatility ignores the
        skew.

        Dividends are paid in cash on their ex-dividend dates, which the dividend yield q spreads evenly over the
        year. For short options that difference matters: an option that expires just after an ex-date loses the
        whole dividend, one that expires just before it none of it. The Escrowed Dividend Model and the
        Haug-Haug-Lewis Model therefore replace the dividend yield with the projected cash dividends.

        The Escrowed Dividend Model of Hull (2022, chapter 17) applies the Black-Scholes formula with $$q = 0$$ to the
        stock price net of the present value of the dividends up to expiration.

        The formula for the Escrowed Dividend Model is as follows:

        - S_star = S - sum(i=1..m, D_i * exp(-r * t_i))
        - Escrowed Call = S_star * N(d_1) - K * exp(-r * t) * N(d_2)
        - Escrowed Put = K * exp(-r * t) * N(-d_2) - S_star * N(-d_1)

        Where $$d_1$$ and $$d_2$$ are those of the Black-Scholes formula on $$S_star$$ with $$q = 0$$, $$D_i$$ is the cash
        dividend with ex-date $$t_i$$ years after the pricing date and m is the number of dividends up to expiration.

        The gap between the escrowed and yield values is the timing of the dividends. The yield spreads them evenly over
        the year, while the escrowed model takes each one out of the stock price in full on its ex-date, so the two
        differ most for an expiry shortly after an ex-date, where the escrowed model has removed the whole dividend and
        the yield model only a small share.

        The Haug-Haug-Lewis Model of Haug, Haug and Lewis (2003) lets the stock price drop by $$D_i$$ at $$t_i$$ and
        integrates the option value over the lognormal stock price at each ex-date, from the Black-Scholes value after
        the last dividend backwards.

        The formula for the Haug-Haug-Lewis Model is as follows:

        - V_i(x) = exp(-r * (t_{i+1} - t_i)) * E(V_{i+1}(S(t_{i+1}) - D_{i+1}))

        Where $$D_i$$ is the cash dividend with ex-date $$t_i$$ years after the pricing date, r is the continuously
        compounded risk free rate and E is the expectation over the lognormal stock price $$S(t_{i+1})$$ given
        $$S(t_i) = x$$. It applies the volatility to S, where the Escrowed Dividend Model applies it to $$S_star$$, so
        it gives slightly higher prices when the dividends are large.

        Both the Haug-Haug-Lewis and the escrowed models use the same projected dividends, so a difference between their
        values comes from how the dividend enters each model, not from the stock or its volatility. Values that nearly
        agree say the dividends are too small for the choice to matter.

        For more information, see the following sources:

        - Black, F. and Scholes, M. (1973). "The Pricing of Options and Corporate Liabilities." Journal of Political
          Economy, 81(3), 637-654.
        - Merton, R.C. (1973). "Theory of Rational Option Pricing." The Bell Journal of Economics and Management Science,
          4(1), 141-183.
        - Escrowed Dividend Model: Hull, J.C. (2022). "Options, Futures, and Other Derivatives." Pearson, 11th edition,
          chapter 17.
        - Haug-Haug-Lewis Model: Haug, E.G., Haug, J. and Lewis, A. (2003). "Back to Basics: A New Approach to the
          Discrete Dividend Problem." Wilmott Magazine, September, 37-47.

        Also known as: BSM, Black-Scholes-Merton model.

        Referenced against:
        - QuantLib, AnalyticDividendEuropeanEngine (Escrowed Dividend Model): https://www.quantlib.org/reference/class_quant_lib_1_1_analytic_dividend_european_engine.html
        - QuantLib, CashDividendEuropeanEngine (Haug-Haug-Lewis Model): https://www.quantlib.org/reference/class_quant_lib_1_1_cash_dividend_european_engine.html

        Args:
            start_date (str | None, optional): The date whose price, volatility and rates the values
            start from; a date without prices (a weekend or a holiday) uses the last trading day before it, and a
            ticker without a price on that day is left out with a warning. Defaults to None, which uses the
            last date of the historical data.
            put_option (bool, optional): Whether to calculate the put option price. Defaults to False which means
            it will calculate the call option price.
            strike_price_range (float): The percentage range to use for the strike prices, between 0 and 1. Defaults to 0.25 which equals
            25% and thus results in strike prices from 75 to 125 if the current stock price is 100.
            strike_step_size (float): The step size to use for the strike prices, above 0. Defaults to 5 which means that the
            strike prices will be 75, 80, 85, ..., 120 and 125 if the current stock price is 100.
            strike_price (float | list[float] | None, optional): The strike price or strike prices to value, each above 0,
            such as 250 or [240, 250, 260], instead of the range around the stock price (strike_price_range and
            strike_step_size are then not used). Defaults to None, which uses the range.
            expiration_time_range (int): The number of days to use for the time to expiration: the columns are the
            expirations 1 up to expiration_time_range - 1 days after the start date, so at least 2. Defaults to 30, which gives
            expirations of 1 to 29 days.
            days_to_expiration (int | list[int] | None, optional): The days to expiration to value, each a whole
            number of at least 1, such as 60 or [30, 60, 90], instead of the range of expiration_time_range (which is
            then not used). Defaults to None, which uses the range.
            risk_free_rate (float, optional): The risk free rate to use for the calculation. Defaults to None, which
            uses the Toolkit's risk-free rate on the pricing date: the 10-year Treasury yield unless the Toolkit's
            risk_free_rate parameter selects another rate, converted from its semi-annual bond-equivalent
            quote to continuous compounding. A rate passed here is used as given, as a continuously compounded rate.
            dividend_yield (float, optional): The dividend yield to use for the calculation. Defaults to None, which
            uses the dividend yield on the pricing date (the dividends of the 365 days up to it relative to its close,
            as the continuously compounded ln(1 + q)). A given value is used as a continuous yield. Only used with
            dividends="yield".
            dividends (str, optional): How the dividends enter the price. Options are: "yield" (a continuous
            dividend yield), "escrowed" (Escrowed Dividend Model, the projected cash dividends), "haug_haug_lewis"
            (Haug-Haug-Lewis Model, the projected cash dividends with the stock price dropping on each ex-date).
            Defaults to "yield".
            show_input_info (bool, optional): Whether to show the input information. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            standardize (bool, optional): Whether to standardize (Z-Score) the result across the
                time to expiration columns for each ticker and strike price. Defaults to False.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Black Scholes values containing the tickers and strike prices as the index and the
            time to expiration as the columns.

        Notes:
        - By default the stock price (the traded close), risk free rate, dividend yield and volatility of the most
          recent date are used; changing the start date prices the option as of that date instead. The volatility is
          the annualized standard deviation of the daily returns over the year before that date (252 returns, or 365
          for a ticker that trades every day) and the dividend yield the dividends of the 365 days up to that date
          relative to its close, so an earlier start date only uses what was known on that date.
        - The exception is a date in the first year of the price history: without a full year before it, the
          volatility is taken over the returns there are (from 21 on) and the dividend yield is that of the first
          date that has one or, when no date has a full year before it, that of the latest calendar year in the
          data. A warning then names the inputs used; set the Toolkit's `start_date` a year or more before the
          pricing date to avoid this.
        - With the escrowed or the Haug-Haug-Lewis dividend model the projected cash dividends are the latest
          dividend per share before the pricing date, repeated at the median interval between its last ex-dates (see
          `options_model.get_projected_dividends`), so a past pricing date only uses what was known on that date.
        - Related measures: `get_option_chains`, `get_implied_volatility`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["NVDA"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-01-01",
            end_date="2025-12-31",
        )

        black_scholes = toolkit.options.get_black_scholes_model(
            strike_price_range=0.15, strike_step_size=5, expiration_time_range=91
        )

        black_scholes.loc["NVDA", ["2026-01-30", "2026-03-01", "2026-03-31"]]
        ```

        Which returns:

        |   Strike Price |   2026-01-30 |   2026-03-01 |   2026-03-31 |
        |---------------:|-------------:|-------------:|-------------:|
        |            160 |      28.7163 |      31.7618 |      34.5225 |
        |            165 |      24.6254 |      28.1297 |      31.1413 |
        |            170 |      20.8379 |      24.7547 |      27.9827 |
        |            175 |      17.3918 |      21.6473 |      25.0494 |
        |            180 |      14.313  |      18.8122 |      22.3412 |
        |            185 |      11.6133 |      16.2484 |      19.855  |
        |            190 |       9.29   |      13.9503 |      17.5848 |
        |            195 |       7.3277 |      11.9077 |      15.5227 |
        |            200 |       5.7004 |      10.1071 |      13.6589 |
        |            205 |       4.3748 |       8.5321 |      11.9824 |
        |            210 |       3.3136 |       7.1649 |      10.4811 |
        """
        check_option("dividends", dividends, ("yield", "escrowed", "haug_haug_lewis"))
        if dividends != "yield" and dividend_yield is not None:
            raise InvalidArgumentError(
                'A dividend_yield is only used with dividends="yield"; the other methods use the cash dividends.'
            )

        start_date = self._pricing_date(start_date)
        stock_price = self._prices.loc[start_date]
        volatility = self._volatility.loc[start_date]

        risk_free_rate = (
            risk_free_rate
            if risk_free_rate is not None
            else self._risk_free_rate.loc[start_date]
        )

        time_to_expiration_list = helpers.define_times_to_expiration(
            expiration_time_range, days_to_expiration
        )

        strike_prices_per_ticker = helpers.define_strike_prices(
            tickers=self._tickers,
            stock_price=stock_price,
            strike_step_size=strike_step_size,
            strike_price=strike_price,
            strike_price_range=strike_price_range,
            values_per_strike=len(time_to_expiration_list),
        )

        black_scholes: dict[str, dict[float, dict[float, float]]] = {}
        dividend_yield_value: dict[str, float] = {}

        cash_dividends: dict[str, pd.Series] = {}

        for ticker, strike_prices in strike_prices_per_ticker.items():
            black_scholes[ticker] = {}

            if dividends != "yield":
                cash_dividends[ticker] = self._projected_dividends(
                    ticker, start_date, round(time_to_expiration_list[-1] * 365) + 1
                )
                dividend_yield_value[ticker] = 0.0
                black_scholes[ticker] = helpers.evaluate_on_grid(
                    lambda strike_price, time_to_expiration: black_scholes_model.get_black_scholes_cash_dividends(
                        stock_price=stock_price.loc[ticker],
                        strike_price=strike_price,
                        risk_free_rate=risk_free_rate,
                        volatility=volatility.loc[ticker],
                        time_to_expiration=time_to_expiration,
                        dividend_times=cash_dividends[ticker].index.to_numpy() / 365,
                        dividend_amounts=cash_dividends[ticker].to_numpy(),
                        put_option=put_option,
                        method=dividends,
                    ),
                    strike_prices,
                    time_to_expiration_list,
                )
                continue

            dividend_yield_value[ticker] = (
                dividend_yield
                if dividend_yield is not None
                else self._dividend_yield_on(ticker, start_date)
            )

            # Every strike price and time to expiration in one call on arrays.
            black_scholes[ticker] = helpers.evaluate_on_grid(
                lambda strike_price, time_to_expiration: black_scholes_model.get_black_scholes(
                    stock_price=stock_price.loc[ticker],
                    strike_price=strike_price,
                    risk_free_rate=risk_free_rate,
                    volatility=volatility.loc[ticker],
                    time_to_expiration=time_to_expiration,
                    dividend_yield=dividend_yield_value[ticker],
                    put_option=put_option,
                ),
                strike_prices,
                time_to_expiration_list,
            )

        black_scholes_df = helpers.create_greek_dataframe(
            greek_dictionary=black_scholes,
            start_date=start_date,
        )

        black_scholes_df = black_scholes_df.pipe(
            apply_rounding, rounding if rounding is not None else self._rounding
        )

        if standardize:
            black_scholes_df = calculate_standardization(
                dataset=black_scholes_df,
                rounding=rounding if rounding is not None else self._rounding,
                axis="columns",
            )

        if show_input_info:
            helpers.show_input_info(
                start_date=self._daily_historical.index[0],
                end_date=self._daily_historical.index[-1],
                stock_prices=stock_price,
                volatility=volatility,
                risk_free_rate=risk_free_rate,
                dividend_yield=dividend_yield_value,
            )
            for ticker, projected in cash_dividends.items():
                logger.info(
                    "Cash dividends of %s (days after %s: dividend): %s",
                    ticker,
                    start_date,
                    ", ".join(f"{days}: {amount}" for days, amount in projected.items())
                    or "none",
                )

        return black_scholes_df

    @handle_errors
    def get_binomial_model(
        self,
        start_date: str | None = None,
        put_option: bool = False,
        american_option: bool = False,
        strike_price_range: float = 0.25,
        strike_step_size: float = 5,
        strike_price: float | list[float] | None = None,
        time_to_expiration: float = 1,
        time_steps: int = 10,
        risk_free_rate: float | None = None,
        dividend_yield: float | None = None,
        show_input_info: bool = False,
        rounding: int | None = None,
        standardize: bool = False,
        show_columns: str | list[str] | None = None,
        method: Literal[
            "cox_ross_rubinstein",
            "jarrow_rudd",
            "tian",
            "trigeorgis",
            "leisen_reimer",
            "exact_inversion",
        ] = "cox_ross_rubinstein",
    ):
        """
        Calculate the Binomial Option Pricing Model: what European and American calls and puts on each ticker are
        worth at every node of a binomial tree of stock prices, from the payoffs at expiration back to today.

        A binomial tree divides the time to expiration into n steps of equal length and lets the stock price move up
        by a factor u or down by a factor d in every step, so that after n steps it can end at $$n + 1$$ prices. Under the
        risk-neutral probability p of an up move, the stock earns the risk free rate less its dividend yield on
        average, and an option is valued backwards from its payoffs at expiration: at every node it is worth the
        discounted expected value of the two nodes that follow, and an American option at least what exercising it
        there pays.

        As the number of steps grows, the prices at expiration approach the lognormal distribution of the
        Black-Scholes model and the price of a European option converges to its Black-Scholes price. The tree values
        early exercise, for which an American option has no closed-form price. Trees differ in how they
        choose u, d and p, which sets how fast and how smoothly the price converges as the number of steps grows.

        Every tree prices the option in the same way. After j up moves and $$n - j$$ down moves, the stock price S today
        has become $$S_j$$, where a call with strike price K pays its value above the strike and a put its value below:

        - S_j = S * u^j * d^(n - j)
        - Call Payoff = max(S_j - K, 0)
        - Put Payoff = max(K - S_j, 0)

        Every node before expiration is worth the discounted expected value of the node after an up move, $$V_u$$, and
        after a down move, $$V_d$$, with r the continuously compounded risk free rate, $$Delta t$$ the length of a step
        and $$V_European$$ the value of holding the option; an American option is worth the larger of that value and its
        exercise value at the node, with $$S_i$$ the stock price at the node:

        - V_European = exp(-r * Delta t) * (p * V_u + (1 - p) * V_d)
        - American Call = max(S_i - K, V_European)
        - American Put = max(K - S_i, V_European)

        Without dividends and at a non-negative rate, an American call is never exercised early and is worth as much
        as the European call.

        The Cox-Ross-Rubinstein Tree (Cox, Ross and Rubinstein, 1979) is the original binomial option pricing model.
        Its up and down moves are each other's inverse, so the tree recombines symmetrically around today's price in
        the logarithm, and their size matches the volatility of the stock over a step; the probability then makes the
        expected stock price grow at the risk free rate less the dividend yield.

        The formula for the Cox-Ross-Rubinstein Tree splits the time to expiration T in years into n steps of length
        $$Delta t$$ and sets the up move u and the down move d from the annualized volatility $$sigma$$:

        - Delta t = T / n
        - u = exp(sigma * sqrt(Delta t))
        - d = 1 / u

        The risk-neutral probability p of an up move makes the expected stock price grow at the continuously
        compounded risk free rate r less the continuously compounded dividend yield q:

        - p = (exp((r - q) * Delta t) - d) / (u - d)

        The price converges to the Black-Scholes price at a rate of $$1 / n$$, but not smoothly: it oscillates as the
        strike falls at a different place between two nodes from one number of steps to the next (Leisen and Reimer,
        1996). With few steps and a volatility that is low against $$r - q$$, $$exp((r - q) * Delta t)$$ can exceed u and
        put p above 1, which leaves the tree without a valid probability.

        The Jarrow-Rudd Tree (Jarrow and Rudd, 1983) gives the up and down move equal probabilities of one half and
        centres both moves on the drift of the logarithm of the stock price, so that every step matches the mean and
        the variance of the log price.

        The formula for the Jarrow-Rudd Tree splits the time to expiration T in years into n steps of length Delta t
        and takes the drift $$nu$$ of the log stock price from the continuously compounded risk free rate r, the
        continuously compounded dividend yield q and the annualized volatility $$sigma$$:

        - Delta t = T / n
        - nu = r - q - sigma^2 / 2

        The up move u and the down move d lie one standard deviation of the log price above and below that drift, and
        the probability p of an up move is one half:

        - u = exp(nu * Delta t + sigma * sqrt(Delta t))
        - d = exp(nu * Delta t - sigma * sqrt(Delta t))
        - p = 1 / 2

        Its probability can never leave the range of 0 to 1, but in a single step the expected stock price grows at
        $$r - q$$ only approximately, and exactly in the limit of small steps. It converges at the same rate of $$1 / n$$
        as the Cox-Ross-Rubinstein Tree, with the same oscillations.

        The gap between the Jarrow-Rudd and Cox-Ross-Rubinstein values at the same number of steps is convergence error,
        since the two trees differ only in how the moves and probabilities are set. The gap shrinks as the steps grow.

        The Tian Tree (Tian, 1993) chooses the up move, the down move and the probability so that every step matches
        the first three moments of the lognormal distribution of the stock price, where the Cox-Ross-Rubinstein Tree
        matches two. Matching the third moment brings the distribution of the prices at expiration closer to the
        lognormal one when the tree has few steps.

        The formula for the Tian Tree splits the time to expiration T in years into n steps of length $$Delta t$$ and
        takes the variance factor v of a step from the annualized volatility $$sigma$$:

        - Delta t = T / n
        - v = exp(sigma^2 * Delta t)

        The up move u and the down move d grow with the carry, the continuously compounded risk free rate r less the
        continuously compounded dividend yield q, and the probability p of an up move makes the expected stock price
        grow at that carry:

        - u = exp((r - q) * Delta t) * v / 2 * (v + 1 + sqrt(v^2 + 2 * v - 3))
        - d = exp((r - q) * Delta t) * v / 2 * (v + 1 - sqrt(v^2 + 2 * v - 3))
        - p = (exp((r - q) * Delta t) - d) / (u - d)

        As $$u * d$$ is not 1, the middle of the tree drifts away from today's price. Its price converges at a rate of
        $$1 / n$$ and still oscillates as the number of steps changes.

        The gap between the Tian and Cox-Ross-Rubinstein values at the same step count comes from the moves and
        probabilities of the two trees at that count, not from a different view of the option. Compare several step
        counts before reading the result.

        The Trigeorgis Tree (Trigeorgis, 1991) works in the logarithm of the stock price: it takes equal up and down
        steps in the log price, sized to match the mean and the variance of the log price over a step, and puts the
        drift into the probability rather than into the moves.

        The formula for the Trigeorgis Tree splits the time to expiration T in years into n steps of length Delta t
        and takes the drift $$nu$$ of the log stock price from the continuously compounded risk free rate r, the
        continuously compounded dividend yield q and the annualized volatility $$sigma$$:

        - Delta t = T / n
        - nu = r - q - sigma^2 / 2

        The step $$Delta x$$ in the log price matches the second moment of the change in the log price, the up move u and
        the down move d are its exponential and the inverse of that, and the probability p of an up move sets the
        mean change in the log price to nu * Delta t:

        - Delta x = sqrt(sigma^2 * Delta t + nu^2 * Delta t^2)
        - u = exp(Delta x)
        - d = 1 / u
        - p = 1 / 2 + nu * Delta t / (2 * Delta x)

        As $$Delta x$$ is never smaller than the absolute value of nu * $$Delta t$$, the probability stays between 0 and 1
        for every number of steps, where that of the Cox-Ross-Rubinstein Tree can leave that range with few steps and
        a low volatility. It converges at a rate of $$1 / n$$, with oscillations.

        The Leisen-Reimer Tree (Leisen and Reimer, 1996) centres the tree on the strike: it chooses the probabilities
        so that the chance of ending above the strike in the tree matches the normal probability of the
        Black-Scholes model, using the Peizer-Pratt inversion of the binomial distribution. That removes the
        oscillation of the other trees: the price of a European option converges smoothly at a rate of $$1 / n^2$$
        instead of $$1 / n$$.

        The formula for the Leisen-Reimer Tree starts from the terms $$d_1$$ and $$d_2$$ of the Black-Scholes model, with
        S the stock price, K the strike price, r the continuously compounded risk free rate, q the continuously compounded
        dividend yield, $$sigma$$ the annualized volatility and T the time to expiration in years:

        - d_1 = (ln(S / K) + (r - q + sigma^2 / 2) * T) / (sigma * sqrt(T))
        - d_2 = d_1 - sigma * sqrt(T)

        The Peizer-Pratt inversion h turns a standard normal value z into the probability of an up move for which a
        tree of n steps, n odd, ends above its middle with about the standard normal probability $$N(z)$$, with w an
        intermediate term:

        - w = (z / (n + 1 / 3 + 0.1 / (n + 1)))^2 * (n + 1 / 6)
        - h(z) = 1 / 2 + sign(z) / 2 * sqrt(1 - exp(-w))

        The probability p of an up move applies h to $$d_2$$, and the up move u and the down move d follow from applying
        it to $$d_1$$ as well, with $$Delta t = T / n$$ the length of a step:

        - p = h(d_2)
        - u = exp((r - q) * Delta t) * h(d_1) / h(d_2)
        - d = (exp((r - q) * Delta t) - p * u) / (1 - p)

        The tree is built for one strike, so every strike has its own tree, and it needs an odd number of steps. As
        the price no longer oscillates, a tree of few steps already gives a close European price, and the price of
        one number of steps can be compared with that of the next.

        The Leisen-Reimer value is close to converged at a few steps, and a small change from one odd step count to the
        next is the sign of convergence. Each strike has its own tree, so compare prices for one strike across step
        counts, and read the up and down moves and the probabilities of the tree behind the value.

        The Exact Inversion Tree is the Leisen-Reimer Tree with the Peizer-Pratt inversion replaced by the exact
        inverse of the binomial distribution: the probability for which a tree of n steps ends above its middle with
        exactly the normal probability. Joshi (2010) studied this tree and gave a fourth-order expansion of the
        inverse. It prices a European option at its Black-Scholes value at every odd number of steps.

        The formula for the Exact Inversion Tree starts from the terms $$d_1$$ and $$d_2$$ of the Black-Scholes model,
        with S the stock price, K the strike price, r the continuously compounded risk free rate, q the continuously
        compounded dividend yield, $$sigma$$ the annualized volatility and T the time to expiration in years:

        - d_1 = (ln(S / K) + (r - q + sigma^2 / 2) * T) / (sigma * sqrt(T))
        - d_2 = d_1 - sigma * sqrt(T)

        The exact inversion $$h(z)$$ of a standard normal value z is the probability for which a tree of n steps, n odd,
        has at least $$(n + 1) / 2$$ up moves with the standard normal probability $$N(z)$$, with $$I_x(a, b)$$ the
        regularized incomplete beta function, which gives that chance for a probability x:

        - I_h((n + 1) / 2, (n + 1) / 2) = N(z)

        The probability p of an up move applies h to $$d_2$$, and the up move u and the down move d follow from applying
        it to $$d_1$$ as well, with $$Delta t = T / n$$ the length of a step:

        - p = h(d_2)
        - u = exp((r - q) * Delta t) * h(d_1) / h(d_2)
        - d = (exp((r - q) * Delta t) - p * u) / (1 - p)

        Like the Leisen-Reimer Tree it is built for one strike and needs an odd number of steps.

        Use the Exact Inversion Tree at a few steps when a fast European price is needed, and compare it with Leisen-
        Reimer to see how much the choice of inversion matters.

        For more information, see the following sources:

        - Cox-Ross-Rubinstein Tree: Cox, J.C., Ross, S.A. and Rubinstein, M. (1979). "Option Pricing: A Simplified
        Approach." Journal of Financial Economics, 7(3), 229-263.
        - Jarrow-Rudd Tree: Jarrow, R. and Rudd, A. (1983). "Option Pricing." Irwin.
        - Tian Tree: Tian, Y. (1993). "A Modified Lattice Approach to Option Pricing." Journal of Futures Markets,
        13(5), 563-577.
        - Trigeorgis Tree: Trigeorgis, L. (1991). "A Log-Transformed Binomial Numerical Analysis Method for Valuing
        Complex Multi-Option Investments." Journal of Financial and Quantitative Analysis, 26(3), 309-326.
        - Leisen-Reimer Tree, Exact Inversion Tree: Leisen, D.P.J. and Reimer, M. (1996). "Binomial Models for Option
        Valuation - Examining and Improving Convergence." Applied Mathematical Finance, 3(4), 319-346.
        - Exact Inversion Tree: Joshi, M.S. (2010). "Achieving Higher Order Convergence for the Prices of European
        Options in Binomial Trees." Mathematical Finance, 20(1), 89-103.

        Also known as:
        - Cox-Ross-Rubinstein Tree: CRR, binomial option pricing model
        - Jarrow-Rudd Tree: JR tree, equal probabilities tree
        - Tian Tree: moment matching tree, third moment tree
        - Trigeorgis Tree: log-transformed binomial tree
        - Leisen-Reimer Tree: LR tree, Peizer-Pratt tree
        - Exact Inversion Tree: Joshi tree, J4 tree

        Referenced against:
        - QuantLib, BinomialJRVanillaEngine (Jarrow-Rudd Tree): https://www.quantlib.org/reference/class_quant_lib_1_1_binomial_vanilla_engine.html
        - QuantLib, BinomialTianVanillaEngine (Tian Tree): https://www.quantlib.org/reference/class_quant_lib_1_1_binomial_vanilla_engine.html
        - QuantLib, BinomialTrigeorgisVanillaEngine (Trigeorgis Tree): https://www.quantlib.org/reference/class_quant_lib_1_1_binomial_vanilla_engine.html
        - QuantLib, BinomialLRVanillaEngine (Leisen-Reimer Tree): https://www.quantlib.org/reference/class_quant_lib_1_1_binomial_vanilla_engine.html
        - QuantLib, BinomialJ4VanillaEngine (Exact Inversion Tree): https://www.quantlib.org/reference/class_quant_lib_1_1_binomial_vanilla_engine.html

        Args:
            start_date (str | None, optional): The date whose price, volatility and rates the values
            start from; a date without prices (a weekend or a holiday) uses the last trading day before it, and a
            ticker without a price on that day is left out with a warning. Defaults to None, which uses the
            last date of the historical data.
            put_option (bool, optional): Whether to calculate the put option price. Defaults to False which means
            it will calculate the call option price.
            american_option (bool, optional): Whether to value an American option, which can be exercised at every
                node, instead of a European option. Defaults to False.
            strike_price_range (float): The percentage range to use for the strike prices, between 0 and 1. Defaults to 0.25 which equals
            25% and thus results in strike prices from 75 to 125 if the current stock price is 100.
            strike_step_size (float): The step size to use for the strike prices, above 0. Defaults to 5 which means that the
            strike prices will be 75, 80, 85, ..., 120 and 125 if the current stock price is 100.
            strike_price (float | list[float] | None, optional): The strike price or strike prices to value, each above 0,
            such as 250 or [240, 250, 260], instead of the range around the stock price (strike_price_range and
            strike_step_size are then not used). Defaults to None, which uses the range.
            time_to_expiration (float): The number of years to use for the time to expiration, above 0. Defaults to 1 which equals
            one year.
            time_steps (int): The number of time steps to use for the binomial tree, from 1 to 1,000. Defaults to 10 which equals 10
            time steps. This will be evenly distributed over the time to expiration.
            risk_free_rate (float, optional): The risk free rate to use for the calculation. Defaults to None, which
            uses the Toolkit's risk-free rate on the pricing date: the 10-year Treasury yield unless the Toolkit's
            risk_free_rate parameter selects another rate, converted from its semi-annual bond-equivalent
            quote to continuous compounding. A rate passed here is used as given, as a continuously compounded rate.
            dividend_yield (float, optional): The dividend yield to use for the calculation. Defaults to None, which
            uses the dividend yield on the pricing date (the dividends of the 365 days up to it relative to its close,
            as the continuously compounded ln(1 + q)). A given value is used as a continuous yield.
            show_input_info (bool, optional): Whether to show the input information, with the up and down movement
            and the risk neutral probability per ticker, or per ticker and strike for the Leisen-Reimer and exact
            inversion trees, which are centred on the strike. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            standardize (bool, optional): Whether to standardize (Z-Score) the result across the
                time to expiration columns for each ticker and strike price. Defaults to False.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.
            method (str, optional): The tree. Options are: "cox_ross_rubinstein" (Cox-Ross-Rubinstein Tree),
                "jarrow_rudd" (Jarrow-Rudd Tree), "tian" (Tian Tree), "trigeorgis" (Trigeorgis Tree),
                "leisen_reimer" (Leisen-Reimer Tree), "exact_inversion" (Exact Inversion Tree, the exact inverse
                of the binomial distribution). Defaults to "cox_ross_rubinstein".

        Returns:
            pd.DataFrame: Binomial Trees values containing the tickers, strike prices and movements as the index and the
            time steps as the columns.

        Notes:
        - The index holds the tickers, the strike prices and the movements, the up (U) and down (D) moves that lead to
        a node, and the columns the dates of the time steps, so each strike shows the tree as a table.
        - By default the stock price (the traded close), risk free rate, dividend yield and volatility of the most
        recent date are used; a start date prices the option as of that date instead. The volatility is the
        annualized standard deviation of the daily returns over the year before that date (252 returns, or 365 for a
        ticker that trades every day) and the dividend yield the dividends of the 365 days up to that date relative
        to its close, as $$ln(1 + Dividend Yield)$$, so an earlier start date only uses what was known on that date.
        - For a date in the first year of the price history, without a full year before it, the volatility is taken
        over the returns there are (from 21 on) and the dividend yield is that of the first date that has one or,
        when no date has a full year before it, that of the latest calendar year in the data. A warning then names
        the inputs used; set the Toolkit's `start_date` a year or more before the pricing date to avoid this.
        - The risk free rate is converted from the semi-annual bond-equivalent quote of the Treasury yield to
        continuous compounding.
        - The Leisen-Reimer and Exact Inversion Trees need an odd number of time steps; an even number is raised by
        one (the default of 10 becomes 11). They are centred on the strike, so `show_input_info` gives their up and
        down movements and probability per ticker and strike.
        - The Jarrow-Rudd, Tian, Trigeorgis and Leisen-Reimer Trees agree with QuantLib's within 1e-9, and its J4
        tree, Joshi's fourth-order expansion, lies within 1e-6 of the Exact Inversion Tree at 101 steps.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["KO"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-01-01",
            end_date="2025-12-31",
        )

        binomial_model = toolkit.options.get_binomial_model(
            strike_price_range=0, strike_step_size=1, time_steps=5
        )

        binomial_model.loc["KO"]
        ```

        Which returns:

        |   Strike Price | Movement   |   2025-12-31 |   2026-03-14 |   2026-05-26 |   2026-08-07 |   2026-10-19 |   2026-12-31 |
        |---------------:|:-----------|-------------:|-------------:|-------------:|-------------:|-------------:|-------------:|
        |             70 | UUUUU      |       5.3445 |       8.4014 |      12.7664 |      18.5956 |      25.7101 |      33.495  |
        |             70 | DUUUU      |              |       2.4212 |       4.24   |       7.2343 |      11.8932 |      18.4642 |
        |             70 | DDUUU      |              |              |       0.6695 |       1.3603 |       2.764  |       5.6163 |
        |             70 | DDDUU      |              |              |              |       0      |       0      |       0      |
        |             70 | DDDDU      |              |              |              |              |       0      |       0      |
        |             70 | DDDDD      |              |              |              |              |              |       0      |
        """
        check_option("method", method, binomial_trees_model.BINOMIAL_TREE_METHODS)
        helpers.validate_time_to_expiration(time_to_expiration)
        validate_window("time_steps", time_steps)
        # Checked once for every ticker rather than reported per ticker by the tree.
        if time_steps > binomial_trees_model.MAX_TIMESTEPS:
            raise InvalidArgumentError(
                f"A tree of {time_steps:,} time steps is too large: time_steps must be at most "
                f"{binomial_trees_model.MAX_TIMESTEPS:,}. Please pass fewer time_steps."
            )

        if method in ("leisen_reimer", "exact_inversion") and time_steps % 2 == 0:
            # Both trees put the strike between the two middle nodes at expiration, which needs an odd count.
            logger.info(
                "The %s tree needs an odd number of time steps, so %s steps are used instead of %s.",
                method,
                time_steps + 1,
                time_steps,
            )
            time_steps += 1

        start_date = self._pricing_date(start_date)
        stock_price = self._prices.loc[start_date]
        volatility = self._volatility.loc[start_date]

        risk_free_rate = (
            risk_free_rate
            if risk_free_rate is not None
            else self._risk_free_rate.loc[start_date]
        )

        strike_prices_per_ticker = helpers.define_strike_prices(
            tickers=self._tickers,
            stock_price=stock_price,
            strike_step_size=strike_step_size,
            strike_price=strike_price,
            strike_price_range=strike_price_range,
            values_per_strike=(time_steps + 1) ** 2,
        )

        binomial_trees: dict[str, tuple[list[float], np.ndarray]] = {}
        binomial_trees_statistics: dict[str, dict[float, dict[str, float]]] = {
            "Up Movement": {},
            "Down Movement": {},
            "Risk Neutral Probability": {},
        }

        logger.info("Calculating Binomial Trees")
        dividend_yield_value: dict[str, float] = {}

        for ticker, strike_prices in strike_prices_per_ticker.items():
            dividend_yield_value[ticker] = (
                dividend_yield
                if dividend_yield is not None
                else self._dividend_yield_on(ticker, start_date)
            )

            # The trees of every strike at once, as a strikes × nodes × steps array.
            try:
                trees, up_movements, down_movements, probabilities = (
                    binomial_trees_model.get_option_payoff_trees(
                        stock_price=float(stock_price.loc[ticker]),
                        strike_prices=np.asarray(strike_prices, dtype=float),
                        years=time_to_expiration,
                        time_steps=time_steps,
                        risk_free_rate=float(risk_free_rate),
                        volatility=float(volatility.loc[ticker]),
                        dividend_yield=float(dividend_yield_value[ticker]),
                        put_option=put_option,
                        american_option=american_option,
                        method=method,
                    )
                )
            except InvalidArgumentError:
                raise
            except ValueError as error:
                # One ticker without a usable volatility (such as constant prices) leaves out
                # only that ticker.
                logger.warning("No binomial tree for %s: %s", ticker, error)
                continue
            binomial_trees[ticker] = (strike_prices, trees)

            if show_input_info:
                # The Leisen-Reimer and exact inversion trees are centred on the strike, so their movements
                # and probability differ per strike and are shown for each.
                for position, strike in enumerate(strike_prices):
                    label = (
                        f"{ticker} at a strike of {strike:g}"
                        if method in ("leisen_reimer", "exact_inversion")
                        else ticker
                    )
                    binomial_trees_statistics["Up Movement"][label] = float(
                        up_movements[position]
                    )
                    binomial_trees_statistics["Down Movement"][label] = float(
                        down_movements[position]
                    )
                    binomial_trees_statistics["Risk Neutral Probability"][label] = (
                        float(probabilities[position])
                    )

        binomial_trees_df = helpers.create_binomial_tree_dataframe(
            binomial_tree_dictionary=binomial_trees,
            start_date=start_date,
            time_to_expiration=time_to_expiration,
        )

        binomial_trees_df = binomial_trees_df.pipe(
            apply_rounding, rounding if rounding is not None else self._rounding
        )

        if standardize:
            binomial_trees_df = calculate_standardization(
                dataset=binomial_trees_df,
                rounding=rounding if rounding is not None else self._rounding,
                axis="columns",
            )

        if show_input_info:
            helpers.show_input_info(
                start_date=self._daily_historical.index[0],
                end_date=self._daily_historical.index[-1],
                stock_prices=stock_price,
                volatility=volatility,
                risk_free_rate=risk_free_rate,
                dividend_yield=dividend_yield_value,
                up_movement_dict=binomial_trees_statistics["Up Movement"],
                down_movement_dict=binomial_trees_statistics["Down Movement"],
                risk_neutral_probability_dict=binomial_trees_statistics[
                    "Risk Neutral Probability"
                ],
            )

        return binomial_trees_df

    @handle_errors
    def get_stock_price_simulation(
        self,
        start_date: str | None = None,
        time_to_expiration: float = 1,
        time_steps: int = 10,
        risk_free_rate: float | None = None,
        show_unique_combinations: bool = False,
        show_input_info: bool = False,
        rounding: int | None = None,
        standardize: bool = False,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the binomial stock price tree: the prices each ticker can reach after every combination of up and
        down movements up to expiration.

        A binomial tree describes the prices a stock can reach by the time an option expires. The time to
        expiration is split into steps, and in every step the price moves up by a factor u or down by a factor d,
        sized to the volatility of the stock, so after n steps it can end at $$n + 1$$ prices. The tree is the basis of
        the binomial model, which values European and American style options backwards from the prices at
        expiration.

        The formula for the binomial stock price tree is as follows:

        - u = exp(sigma * sqrt(Delta t))
        - d = 1 / u
        - Stock Price_j = S * u^j * d^(n - j)

        Where S is the stock price, $$sigma$$ is the annualized volatility, $$Delta t$$ is the length of a time step (the
        time to expiration in years divided by the number of time steps), u and d are the up and down movements, j
        is the number of up movements and n is the number of time steps. The risk free rate and the dividend yield
        do not affect the tree.

        Every column of the table is a time step and every row a combination of up and down movements, so the table
        is the binomial tree itself. Plotted per ticker it shows the fan of prices the stock can reach, which widens
        with the volatility and the time to expiration.

        Also known as: binomial tree, binomial lattice, stock price tree.

        For more information, see the following sources:

        - Cox, J.C., Ross, S.A. and Rubinstein, M. (1979). "Option Pricing: A Simplified Approach." Journal of Financial
          Economics, 7(3), 229-263.
        - Hull, J.C. (2022). "Options, Futures, and Other Derivatives." Pearson, 11th edition, chapter 13.

        Args:
            start_date (str | None, optional): The date whose price, volatility and rates the values
            start from; a date without prices (a weekend or a holiday) uses the last trading day before it, and a
            ticker without a price on that day is left out with a warning. Defaults to None, which uses the
            last date of the historical data.
            time_to_expiration (float): The number of years to use for the time to expiration, above 0. Defaults to 1 which equals
            one year.
            time_steps (int): The number of time steps to use for the binomial tree, from 1 to 1,000, and at
            most 16 when listing every path (show_unique_combinations=False). Defaults to 10 which equals 10
            time steps. This will be evenly distributed over the time to expiration.
            risk_free_rate (float, optional): The risk free rate shown with show_input_info; it does not affect the
            simulated prices. Defaults to None, which uses the Toolkit's risk-free rate on the pricing date: the
            10-year Treasury yield unless the Toolkit's risk_free_rate parameter selects another rate,
            converted from its semi-annual bond-equivalent quote to continuous compounding. A rate passed here is used
            as given, as a continuously compounded rate.
            show_unique_combinations (bool, optional): Whether to show the unique combinations of the stock prices.
            Defaults to False.
            show_input_info (bool, optional): Whether to show the input information. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            standardize (bool, optional): Whether to standardize (Z-Score) the result across the
                time to expiration columns for each ticker and strike price. Defaults to False.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Simulated Stock Price values containing the tickers and movements as the index and the
            time steps as the columns.

        Notes:
        - By default the most recent stock price is used; changing the start date uses the price on that date. The
          volatility is the annualized standard deviation of the daily returns over the year before that date (252
          returns, or 365 for a ticker that trades every day), so an earlier start date only uses what was known on
          that date.
        - The movements index contains the number of up movements and the number of down movements. With 10 time
          steps the table of each company holds the stock prices of a binomial tree of 10 steps.
        - Plotting the result per company visualizes the binomial tree, for the example below with
          `stock_price_simulation.loc`['AMD'].T.plot(legend=False).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AMD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-01-01",
            end_date="2025-12-31",
        )

        stock_price_simulation = toolkit.options.get_stock_price_simulation(
            time_steps=5, show_unique_combinations=True
        )

        stock_price_simulation.loc["AMD"]
        ```

        Which returns:

        | Movement   |   2025-12-31 |   2026-03-14 |   2026-05-26 |   2026-08-07 |   2026-10-19 |   2026-12-31 |
        |:-----------|-------------:|-------------:|-------------:|-------------:|-------------:|-------------:|
        | UUUUU      |       214.16 |      280.99  |      368.676 |     483.724  |     634.674  |     832.73   |
        | DUUUU      |       214.16 |      163.225 |      214.16  |     280.99   |     368.676  |     483.724  |
        | DDUUU      |       214.16 |      163.225 |      124.403 |     163.225  |     214.16   |     280.99   |
        | DDDUU      |       214.16 |      163.225 |      124.403 |      94.8154 |     124.403  |     163.225  |
        | DDDDU      |       214.16 |      163.225 |      124.403 |      94.8154 |      72.2646 |      94.8154 |
        | DDDDD      |       214.16 |      163.225 |      124.403 |      94.8154 |      72.2646 |      55.0773 |
        """
        helpers.validate_time_to_expiration(time_to_expiration)
        validate_window("time_steps", time_steps)
        # Checked once for every ticker rather than reported per ticker by the tree.
        if time_steps > binomial_trees_model.MAX_TIMESTEPS:
            raise InvalidArgumentError(
                f"A tree of {time_steps:,} time steps is too large: time_steps must be at most "
                f"{binomial_trees_model.MAX_TIMESTEPS:,}. Please pass fewer time_steps."
            )
        if (
            not show_unique_combinations
            and time_steps > binomial_trees_model.MAX_PATH_TIMESTEPS
        ):
            raise InvalidArgumentError(
                f"Listing every path of {time_steps:,} time steps gives 2^{time_steps} paths: "
                f"time_steps must be at most {binomial_trees_model.MAX_PATH_TIMESTEPS}. Please "
                "pass fewer time_steps, or show_unique_combinations=True for the distinct "
                "prices per step."
            )

        start_date = self._pricing_date(start_date)
        stock_price = self._prices.loc[start_date]
        volatility = self._volatility.loc[start_date]

        risk_free_rate = (
            risk_free_rate
            if risk_free_rate is not None
            else self._risk_free_rate.loc[start_date]
        )

        stock_price_simulation: dict[str, pd.DataFrame] = {}
        stock_price_statistics: dict[str, dict[str, float]] = {
            "Up Movement": {},
            "Down Movement": {},
        }

        logger.info("Simulating Stock Prices")
        for ticker in self._tickers:
            try:
                (
                    up_movement,
                    down_movement,
                ) = binomial_trees_model.calculate_up_and_down_movements(
                    volatility=volatility.loc[ticker],
                    time_delta=time_to_expiration / time_steps,
                )

                stock_price_simulation[ticker] = (
                    binomial_trees_model.calculate_stock_prices(
                        stock_price=stock_price.loc[ticker],
                        up_movement=up_movement,
                        down_movement=down_movement,
                        period_length=time_steps,
                        show_unique_combinations=show_unique_combinations,
                    )
                )
            except InvalidArgumentError:
                raise
            except ValueError as error:
                # One ticker without a usable volatility (such as constant prices) leaves out
                # only that ticker.
                logger.warning("No stock price simulation for %s: %s", ticker, error)
                continue

            stock_price_statistics["Up Movement"][ticker] = up_movement
            stock_price_statistics["Down Movement"][ticker] = down_movement

        stock_price_simulation_df = helpers.create_stock_simulation_dataframe(
            stock_simulation_dictionary=stock_price_simulation,
            start_date=start_date,
            time_to_expiration=time_to_expiration,
        )

        stock_price_simulation_df = stock_price_simulation_df.pipe(
            apply_rounding, rounding if rounding is not None else self._rounding
        )

        if standardize:
            stock_price_simulation_df = calculate_standardization(
                dataset=stock_price_simulation_df,
                rounding=rounding if rounding is not None else self._rounding,
                axis="columns",
            )

        if show_input_info:
            helpers.show_input_info(
                start_date=self._daily_historical.index[0],
                end_date=self._daily_historical.index[-1],
                stock_prices=stock_price,
                volatility=volatility,
                risk_free_rate=risk_free_rate,
                dividend_yield=None,
                up_movement_dict=stock_price_statistics["Up Movement"],
                down_movement_dict=stock_price_statistics["Down Movement"],
                risk_neutral_probability_dict=None,
            )

        return stock_price_simulation_df

    @handle_errors
    def get_put_call_parity(
        self,
        start_date: str | None = None,
        strike_price_range: float = 0.25,
        strike_step_size: float = 5,
        strike_price: float | list[float] | None = None,
        expiration_time_range: int = 30,
        days_to_expiration: int | list[int] | None = None,
        risk_free_rate: float | None = None,
        dividend_yield: float | None = None,
        show_input_info: bool = False,
        rounding: int | None = None,
        standardize: bool = False,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Put-Call Parity gap: a check that the Black-Scholes call and put prices satisfy the
        no-arbitrage relationship between them, zero up to rounding.

        Put-Call Parity is the no-arbitrage relationship between the prices of a European call and a European put
        with the same strike price and time to expiration: $$C - P = S * e^(-q * t) - K * e^(-r * t)$$. Owning the call
        and selling the put pays the same at expiration as owning the stock and borrowing the present value of the
        strike, so both positions must cost the same today; otherwise buying one and selling the other gives a
        riskless profit.

        The formula for the parity gap is as follows:

        - Parity Gap = (C - P) - (S * e^(-q * t) - K * e^(-r * t))

        Where C is the Black-Scholes call option price, P is the Black-Scholes put option price, S is the stock
        price, K is the strike price, r is the continuously compounded risk-free rate, q is the continuous dividend
        yield and t is the time to expiration in years.

        Both prices here come from the Black-Scholes model with the same inputs, which satisfies the parity by
        construction, so the gap is always zero up to rounding: the table is a check that the call and put prices are
        consistent with each other, not a measure of mispricing. Applied to observed market prices of a call and a put,
        the same relationship shows a gap where the quotes allow an arbitrage, before trading costs, or where the
        option is American and can be exercised early.

        Also known as: PCP.

        For more information, see the following sources:

        - Stoll, H.R. (1969). "The Relationship Between Put and Call Option Prices." The Journal of Finance, 24(5),
          801-824.
        - Hull, J.C. (2022). "Options, Futures, and Other Derivatives." Pearson, 11th edition, chapter 11.

        Args:
            start_date (str | None, optional): The date whose price, volatility and rates the values
            start from; a date without prices (a weekend or a holiday) uses the last trading day before it, and a
            ticker without a price on that day is left out with a warning. Defaults to None, which uses the
            last date of the historical data.
            strike_price_range (float): The percentage range to use for the strike prices, between 0 and 1. Defaults to 0.25 which equals
            25% and thus results in strike prices from 75 to 125 if the current stock price is 100.
            strike_step_size (float): The step size to use for the strike prices, above 0. Defaults to 5 which means that the
            strike prices will be 75, 80, 85, ..., 120 and 125 if the current stock price is 100.
            strike_price (float | list[float] | None, optional): The strike price or strike prices to value, each above 0,
            such as 250 or [240, 250, 260], instead of the range around the stock price (strike_price_range and
            strike_step_size are then not used). Defaults to None, which uses the range.
            expiration_time_range (int): The number of days to use for the time to expiration: the columns are the
            expirations 1 up to expiration_time_range - 1 days after the start date, so at least 2. Defaults to 30, which gives
            expirations of 1 to 29 days.
            days_to_expiration (int | list[int] | None, optional): The days to expiration to value, each a whole
            number of at least 1, such as 60 or [30, 60, 90], instead of the range of expiration_time_range (which is
            then not used). Defaults to None, which uses the range.
            risk_free_rate (float, optional): The risk free rate to use for the calculation. Defaults to None, which
            uses the Toolkit's risk-free rate on the pricing date: the 10-year Treasury yield unless the Toolkit's
            risk_free_rate parameter selects another rate, converted from its semi-annual bond-equivalent
            quote to continuous compounding. A rate passed here is used as given, as a continuously compounded rate.
            dividend_yield (float, optional): The dividend yield to use for the calculation. Defaults to None, which
            uses the dividend yield on the pricing date (the dividends of the 365 days up to it relative to its close,
            as the continuously compounded ln(1 + q)). A given value is used as a continuous yield.
            show_input_info (bool, optional): Whether to show the input information. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            standardize (bool, optional): Whether to standardize (Z-Score) the result across the
                time to expiration columns for each ticker and strike price. Defaults to False.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The Put-Call Parity gap containing the tickers and strike prices as the index and the
            time to expiration as the columns. Values should be (approximately) zero.

        Notes:
        - The dividend yield is $$ln(1 + Dividend Yield)$$ and the time to expiration the days divided by 365.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["JNJ"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-01-01",
            end_date="2025-12-31",
        )

        parity_gap = toolkit.options.get_put_call_parity(
            strike_price_range=0.1, strike_step_size=5
        )

        parity_gap.loc["JNJ", ["2026-01-07", "2026-01-14", "2026-01-28"]]
        ```

        Which returns:

        |   Strike Price |   2026-01-07 |   2026-01-14 |   2026-01-28 |
        |---------------:|-------------:|-------------:|-------------:|
        |            185 |            0 |            0 |            0 |
        |            190 |            0 |            0 |            0 |
        |            195 |            0 |            0 |            0 |
        |            200 |            0 |            0 |            0 |
        |            205 |            0 |            0 |            0 |
        |            210 |            0 |            0 |            0 |
        |            215 |            0 |            0 |            0 |
        |            220 |            0 |            0 |            0 |
        """
        start_date = self._pricing_date(start_date)
        stock_price = self._prices.loc[start_date]
        volatility = self._volatility.loc[start_date]

        risk_free_rate = (
            risk_free_rate
            if risk_free_rate is not None
            else self._risk_free_rate.loc[start_date]
        )

        time_to_expiration_list = helpers.define_times_to_expiration(
            expiration_time_range, days_to_expiration
        )

        strike_prices_per_ticker = helpers.define_strike_prices(
            tickers=self._tickers,
            stock_price=stock_price,
            strike_step_size=strike_step_size,
            strike_price=strike_price,
            strike_price_range=strike_price_range,
            values_per_strike=len(time_to_expiration_list),
        )

        parity_gap: dict[str, dict[float, dict[float, float]]] = {}
        dividend_yield_value: dict[str, float] = {}

        for ticker, strike_prices in strike_prices_per_ticker.items():
            parity_gap[ticker] = {}
            dividend_yield_value[ticker] = (
                dividend_yield
                if dividend_yield is not None
                else self._dividend_yield_on(ticker, start_date)
            )

            parity_gap[ticker] = helpers.evaluate_on_grid(
                functools.partial(
                    black_scholes_model.get_put_call_parity_gap,
                    stock_price=float(stock_price.loc[ticker]),
                    risk_free_rate=risk_free_rate,
                    volatility=volatility.loc[ticker],
                    dividend_yield=dividend_yield_value[ticker],
                ),
                strike_prices,
                time_to_expiration_list,
            )

        parity_gap_df = helpers.create_greek_dataframe(
            greek_dictionary=parity_gap,
            start_date=start_date,
        )

        parity_gap_df = parity_gap_df.pipe(
            apply_rounding, rounding if rounding is not None else self._rounding
        )

        if standardize:
            parity_gap_df = calculate_standardization(
                dataset=parity_gap_df,
                rounding=rounding if rounding is not None else self._rounding,
                axis="columns",
            )
            if not parity_gap_df.empty and parity_gap_df.isna().all().all():
                logger.warning(
                    "The put-call parity gaps do not vary within any ticker and strike price (Black-Scholes "
                    "prices meet parity exactly, so every gap rounds to 0), which leaves no Z-score to "
                    "calculate. Use standardize=False to see the gaps."
                )

        if show_input_info:
            helpers.show_input_info(
                start_date=self._daily_historical.index[0],
                end_date=self._daily_historical.index[-1],
                stock_prices=stock_price,
                volatility=volatility,
                risk_free_rate=risk_free_rate,
                dividend_yield=dividend_yield_value,
            )

        return parity_gap_df

    @handle_errors
    def get_garman_kohlhagen(
        self,
        start_date: str | None = None,
        put_option: bool = False,
        strike_price_range: float = 0.25,
        strike_step_size: float = 5,
        strike_price: float | list[float] | None = None,
        expiration_time_range: int = 30,
        days_to_expiration: int | list[int] | None = None,
        risk_free_rate: float | None = None,
        foreign_risk_free_rate: float = 0.0,
        show_input_info: bool = False,
        rounding: int | None = None,
        standardize: bool = False,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Garman-Kohlhagen Model: what European calls and puts on each currency pair are worth, the
        Black-Scholes model with the foreign interest rate in the role of a dividend yield.

        The Garman-Kohlhagen Model prices European options on currencies. Holding foreign currency earns the
        foreign risk-free rate, much as holding a stock earns a continuous dividend yield, so the model is the
        Black-Scholes model with the foreign risk-free rate in place of the dividend yield.

        The formula for the Garman-Kohlhagen Model is as follows:

        - d_1 = (ln(S / K) + (r - r_f + sigma^2 / 2) * t) / (sigma * sqrt(t))
        - d_2 = d_1 - sigma * sqrt(t)
        - Call Option Price = S * exp(-r_f * t) * N(d_1) - K * exp(-r * t) * N(d_2)
        - Put Option Price = K * exp(-r * t) * N(-d_2) - S * exp(-r_f * t) * N(-d_1)

        Where S is the spot exchange rate, K is the strike price, r is the continuously compounded domestic
        risk-free rate, $$r_f$$ is the continuously compounded foreign risk-free rate, $$sigma$$ is the annualized
        volatility of the exchange rate, t is the time to expiration in years and N is the cumulative standard
        normal distribution.

        The higher the foreign rate is against the domestic one, the lower the forward exchange rate and so the
        lower the value of a call on the foreign currency and the higher that of a put.

        Also known as: GK model, FX Black-Scholes model.

        For more information, see the following sources:

        - Garman, M.B. and Kohlhagen, S.W. (1983). "Foreign Currency Option Values." Journal of International Money and
          Finance, 2(3), 231-237.
        - Hull, J.C. (2022). "Options, Futures, and Other Derivatives." Pearson, 11th edition, chapter 17.

        Referenced against:
        - QuantLib, GarmanKohlagenProcess: https://www.quantlib.org/reference/class_quant_lib_1_1_garman_kohlagen_process.html
        - QuantLib, AnalyticEuropeanEngine: https://www.quantlib.org/reference/class_quant_lib_1_1_analytic_european_engine.html

        Args:
            start_date (str | None, optional): The date whose price, volatility and rates the values
            start from; a date without prices (a weekend or a holiday) uses the last trading day before it, and a
            ticker without a price on that day is left out with a warning. Defaults to None, which uses the
            last date of the historical data.
            put_option (bool, optional): Whether to calculate the put option price. Defaults to False which means
            it will calculate the call option price.
            strike_price_range (float): The percentage range to use for the strike prices, between 0 and 1. Defaults to 0.25 which equals
            25% and thus results in strike prices from 75 to 125 if the current stock price is 100.
            strike_step_size (float): The step size to use for the strike prices, above 0. Defaults to 5 which means that the
            strike prices will be 75, 80, 85, ..., 120 and 125 if the current stock price is 100.
            strike_price (float | list[float] | None, optional): The strike price or strike prices to value, each above 0,
            such as 250 or [240, 250, 260], instead of the range around the stock price (strike_price_range and
            strike_step_size are then not used). Defaults to None, which uses the range.
            expiration_time_range (int): The number of days to use for the time to expiration: the columns are the
            expirations 1 up to expiration_time_range - 1 days after the start date, so at least 2. Defaults to 30, which gives
            expirations of 1 to 29 days.
            days_to_expiration (int | list[int] | None, optional): The days to expiration to value, each a whole
            number of at least 1, such as 60 or [30, 60, 90], instead of the range of expiration_time_range (which is
            then not used). Defaults to None, which uses the range.
            risk_free_rate (float, optional): The domestic risk free rate to use for the calculation. Defaults to
            None, which uses the Toolkit's risk-free rate on the pricing date: the 10-year Treasury yield unless the
            Toolkit's risk_free_rate parameter selects another rate, converted from its semi-annual
            bond-equivalent quote to continuous compounding. A rate passed here is used as given, as a continuously
            compounded rate.
            foreign_risk_free_rate (float, optional): The foreign risk free rate to use for the calculation, which
            plays the role of the dividend yield in the standard Black-Scholes model. Defaults to 0.0.
            show_input_info (bool, optional): Whether to show the input information. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            standardize (bool, optional): Whether to standardize (Z-Score) the result across the
                time to expiration columns for each ticker and strike price. Defaults to False.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Garman-Kohlhagen values containing the tickers and strike prices as the index and the
            time to expiration as the columns.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["USDJPY"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-01-01",
            end_date="2025-12-31",
        )

        garman_kohlhagen = toolkit.options.get_garman_kohlhagen(
            strike_price_range=0.05,
            strike_step_size=2,
            expiration_time_range=91,
            risk_free_rate=0.0075,
            foreign_risk_free_rate=0.0375,
        )

        garman_kohlhagen.loc["USDJPY", ["2026-01-30", "2026-03-01", "2026-03-31"]]
        ```

        Which returns:

        |   Strike Price |   2026-01-30 |   2026-03-01 |   2026-03-31 |
        |---------------:|-------------:|-------------:|-------------:|
        |            148 |       8.4856 |       8.2657 |       8.1457 |
        |            150 |       6.555  |       6.4899 |       6.4972 |
        |            152 |       4.7419 |       4.8787 |       5.018  |
        |            154 |       3.15   |       3.4876 |       3.7399 |
        |            156 |       1.8838 |       2.3562 |       2.6819 |
        |            158 |       0.9965 |       1.4964 |       1.8457 |
        |            160 |       0.4596 |       0.8896 |       1.2167 |
        |            162 |       0.183  |       0.4935 |       0.767  |
        """
        start_date = self._pricing_date(start_date)
        stock_price = self._prices.loc[start_date]
        volatility = self._volatility.loc[start_date]

        risk_free_rate = (
            risk_free_rate
            if risk_free_rate is not None
            else self._risk_free_rate.loc[start_date]
        )

        time_to_expiration_list = helpers.define_times_to_expiration(
            expiration_time_range, days_to_expiration
        )

        strike_prices_per_ticker = helpers.define_strike_prices(
            tickers=self._tickers,
            stock_price=stock_price,
            strike_step_size=strike_step_size,
            strike_price=strike_price,
            strike_price_range=strike_price_range,
            values_per_strike=len(time_to_expiration_list),
        )

        garman_kohlhagen: dict[str, dict[float, dict[float, float]]] = {}

        for ticker, strike_prices in strike_prices_per_ticker.items():
            # Every strike price and time to expiration in one call on arrays.
            garman_kohlhagen[ticker] = helpers.evaluate_on_grid(
                lambda strike_price, time_to_expiration: black_scholes_model.get_garman_kohlhagen(
                    stock_price=stock_price.loc[ticker],
                    strike_price=strike_price,
                    risk_free_rate=risk_free_rate,
                    foreign_risk_free_rate=foreign_risk_free_rate,
                    volatility=volatility.loc[ticker],
                    time_to_expiration=time_to_expiration,
                    put_option=put_option,
                ),
                strike_prices,
                time_to_expiration_list,
            )

        garman_kohlhagen_df = helpers.create_greek_dataframe(
            greek_dictionary=garman_kohlhagen,
            start_date=start_date,
        )

        garman_kohlhagen_df = garman_kohlhagen_df.pipe(
            apply_rounding, rounding if rounding is not None else self._rounding
        )

        if standardize:
            garman_kohlhagen_df = calculate_standardization(
                dataset=garman_kohlhagen_df,
                rounding=rounding if rounding is not None else self._rounding,
                axis="columns",
            )

        if show_input_info:
            helpers.show_input_info(
                start_date=self._daily_historical.index[0],
                end_date=self._daily_historical.index[-1],
                stock_prices=stock_price,
                volatility=volatility,
                risk_free_rate=risk_free_rate,
            )

        return garman_kohlhagen_df

    @handle_errors
    def get_binary_option(
        self,
        start_date: str | None = None,
        put_option: bool = False,
        option_type: str = "cash-or-nothing",
        cash_payout: float = 1.0,
        strike_price_range: float = 0.25,
        strike_step_size: float = 5,
        strike_price: float | list[float] | None = None,
        expiration_time_range: int = 30,
        days_to_expiration: int | list[int] | None = None,
        risk_free_rate: float | None = None,
        dividend_yield: float | None = None,
        show_input_info: bool = False,
        rounding: int | None = None,
        standardize: bool = False,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the price of a Binary (Digital) Option: what a payoff of all or nothing at expiration is worth, a
        fixed cash amount or the stock itself when the option ends in the money, using the Black-Scholes framework.

        A binary, or digital, option has an all-or-nothing payoff: it pays out when it expires in the money and
        nothing otherwise. The cash-or-nothing option pays a fixed cash amount and the asset-or-nothing option pays
        the value of the underlying asset. In the Black-Scholes framework the cash-or-nothing option is worth the
        discounted risk-neutral probability of finishing in the money times the cash amount.

        The formula for the binary option is as follows:

        - d_1 = (ln(S / K) + (r - q + sigma^2 / 2) * t) / (sigma * sqrt(t))
        - d_2 = d_1 - sigma * sqrt(t)
        - Cash Call = `cash_payout` * exp(-r * t) * N(d_2)
        - Cash Put = `cash_payout` * exp(-r * t) * N(-d_2)
        - Asset Call = S * exp(-q * t) * N(d_1)
        - Asset Put = S * exp(-q * t) * N(-d_1)

        Where Cash Call and Cash Put are the cash-or-nothing options, which pay the cash payout, Asset Call and Asset
        Put the asset-or-nothing options, S is the stock price, K is the strike price, r is the continuously
        compounded risk-free rate, q is the continuously compounded dividend yield, $$sigma$$ is the annualized
        volatility, t is the time to expiration in years and N is the cumulative standard normal distribution.

        The cash call and cash put add up to the discounted payout, so a rise in the stock price moves value from the
        put to the call. The change in value around the strike shows how much the payoff depends on which side of it the
        stock finishes.

        Also known as: digital option, all-or-nothing option, cash-or-nothing option,
        asset-or-nothing option.

        For more information, see the following sources:

        - Haug, E.G. (2007). "The Complete Guide to Option Pricing Formulas." McGraw-Hill, 2nd edition.
        - Hull, J.C. (2022). "Options, Futures, and Other Derivatives." Pearson, 11th edition, chapter 26.

        Referenced against:
        - QuantLib, CashOrNothingPayoff (cash-or-nothing): https://www.quantlib.org/reference/class_quant_lib_1_1_cash_or_nothing_payoff.html
        - QuantLib, AssetOrNothingPayoff (asset-or-nothing): https://www.quantlib.org/reference/class_quant_lib_1_1_asset_or_nothing_payoff.html
        - QuantLib, AnalyticEuropeanEngine: https://www.quantlib.org/reference/class_quant_lib_1_1_analytic_european_engine.html

        Args:
            start_date (str | None, optional): The date whose price, volatility and rates the values
            start from; a date without prices (a weekend or a holiday) uses the last trading day before it, and a
            ticker without a price on that day is left out with a warning. Defaults to None, which uses the
            last date of the historical data.
            put_option (bool, optional): Whether to calculate the put option price. Defaults to False which means
            it will calculate the call option price.
            option_type (str, optional): The payoff. Options are: "cash-or-nothing" (a fixed cash amount),
            "asset-or-nothing" (the value of the stock). Defaults to "cash-or-nothing".
            cash_payout (float, optional): The fixed cash amount paid out by a cash-or-nothing option when it
            expires in-the-money. Ignored for asset-or-nothing options. Defaults to 1.0.
            strike_price_range (float): The percentage range to use for the strike prices, between 0 and 1. Defaults to 0.25 which equals
            25% and thus results in strike prices from 75 to 125 if the current stock price is 100.
            strike_step_size (float): The step size to use for the strike prices, above 0. Defaults to 5 which means that the
            strike prices will be 75, 80, 85, ..., 120 and 125 if the current stock price is 100.
            strike_price (float | list[float] | None, optional): The strike price or strike prices to value, each above 0,
            such as 250 or [240, 250, 260], instead of the range around the stock price (strike_price_range and
            strike_step_size are then not used). Defaults to None, which uses the range.
            expiration_time_range (int): The number of days to use for the time to expiration: the columns are the
            expirations 1 up to expiration_time_range - 1 days after the start date, so at least 2. Defaults to 30, which gives
            expirations of 1 to 29 days.
            days_to_expiration (int | list[int] | None, optional): The days to expiration to value, each a whole
            number of at least 1, such as 60 or [30, 60, 90], instead of the range of expiration_time_range (which is
            then not used). Defaults to None, which uses the range.
            risk_free_rate (float, optional): The risk free rate to use for the calculation. Defaults to None, which
            uses the Toolkit's risk-free rate on the pricing date: the 10-year Treasury yield unless the Toolkit's
            risk_free_rate parameter selects another rate, converted from its semi-annual bond-equivalent
            quote to continuous compounding. A rate passed here is used as given, as a continuously compounded rate.
            dividend_yield (float, optional): The dividend yield to use for the calculation. Defaults to None, which
            uses the dividend yield on the pricing date (the dividends of the 365 days up to it relative to its close,
            as the continuously compounded ln(1 + q)). A given value is used as a continuous yield.
            show_input_info (bool, optional): Whether to show the input information. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            standardize (bool, optional): Whether to standardize (Z-Score) the result across the
                time to expiration columns for each ticker and strike price. Defaults to False.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Binary Option values containing the tickers and strike prices as the index and the
            time to expiration as the columns.

        Notes:
        - S is the traded close on the pricing date, q the dividend yield as $$ln(1 + Dividend Yield)$$, $$sigma$$ the
          standard deviation of the daily returns over the trailing 252 trading days times $$sqrt(252)$$ and T the days
          to expiration divided by 365.
        - The cash payout defaults to 1.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["GOOGL"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-01-01",
            end_date="2025-12-31",
        )

        binary_option = toolkit.options.get_binary_option(
            strike_price_range=0.1, strike_step_size=5, expiration_time_range=91
        )

        binary_option.loc["GOOGL", ["2026-01-30", "2026-03-01", "2026-03-31"]]
        ```

        Which returns:

        |   Strike Price |   2026-01-30 |   2026-03-01 |   2026-03-31 |
        |---------------:|-------------:|-------------:|-------------:|
        |            280 |       0.8793 |       0.7914 |       0.7413 |
        |            285 |       0.8376 |       0.7516 |       0.7053 |
        |            290 |       0.7881 |       0.7086 |       0.6678 |
        |            295 |       0.7315 |       0.6631 |       0.6291 |
        |            300 |       0.6693 |       0.6157 |       0.5896 |
        |            305 |       0.6029 |       0.5674 |       0.5498 |
        |            310 |       0.5345 |       0.5187 |       0.5101 |
        |            315 |       0.4662 |       0.4705 |       0.4709 |
        |            320 |       0.3998 |       0.4234 |       0.4325 |
        |            325 |       0.3371 |       0.3781 |       0.3952 |
        |            330 |       0.2795 |       0.335  |       0.3595 |
        |            335 |       0.2278 |       0.2945 |       0.3254 |
        |            340 |       0.1827 |       0.257  |       0.2931 |
        """
        start_date = self._pricing_date(start_date)
        stock_price = self._prices.loc[start_date]
        volatility = self._volatility.loc[start_date]

        risk_free_rate = (
            risk_free_rate
            if risk_free_rate is not None
            else self._risk_free_rate.loc[start_date]
        )

        time_to_expiration_list = helpers.define_times_to_expiration(
            expiration_time_range, days_to_expiration
        )

        strike_prices_per_ticker = helpers.define_strike_prices(
            tickers=self._tickers,
            stock_price=stock_price,
            strike_step_size=strike_step_size,
            strike_price=strike_price,
            strike_price_range=strike_price_range,
            values_per_strike=len(time_to_expiration_list),
        )

        binary_option: dict[str, dict[float, dict[float, float]]] = {}
        dividend_yield_value: dict[str, float] = {}

        for ticker, strike_prices in strike_prices_per_ticker.items():
            binary_option[ticker] = {}
            dividend_yield_value[ticker] = (
                dividend_yield
                if dividend_yield is not None
                else self._dividend_yield_on(ticker, start_date)
            )

            # Every strike price and time to expiration in one call on arrays.
            binary_option[ticker] = helpers.evaluate_on_grid(
                lambda strike_price, time_to_expiration: black_scholes_model.get_binary_option(
                    stock_price=stock_price.loc[ticker],
                    strike_price=strike_price,
                    risk_free_rate=risk_free_rate,
                    volatility=volatility.loc[ticker],
                    time_to_expiration=time_to_expiration,
                    dividend_yield=dividend_yield_value[ticker],
                    put_option=put_option,
                    option_type=option_type,
                    cash_payout=cash_payout,
                ),
                strike_prices,
                time_to_expiration_list,
            )

        binary_option_df = helpers.create_greek_dataframe(
            greek_dictionary=binary_option,
            start_date=start_date,
        )

        binary_option_df = binary_option_df.pipe(
            apply_rounding, rounding if rounding is not None else self._rounding
        )

        if standardize:
            binary_option_df = calculate_standardization(
                dataset=binary_option_df,
                rounding=rounding if rounding is not None else self._rounding,
                axis="columns",
            )

        if show_input_info:
            helpers.show_input_info(
                start_date=self._daily_historical.index[0],
                end_date=self._daily_historical.index[-1],
                stock_prices=stock_price,
                volatility=volatility,
                risk_free_rate=risk_free_rate,
                dividend_yield=dividend_yield_value,
            )

        return binary_option_df

    @handle_errors
    def get_american_option(
        self,
        start_date: str | None = None,
        put_option: bool = False,
        method: Literal[
            "qd_plus",
            "barone_adesi_whaley",
            "ju_zhong",
            "qd_fixed_point",
            "finite_difference",
            "bjerksund_stensland",
            "bjerksund_stensland_1993",
        ] = "qd_plus",
        strike_price_range: float = 0.25,
        strike_step_size: float = 5,
        strike_price: float | list[float] | None = None,
        expiration_time_range: int = 30,
        days_to_expiration: int | list[int] | None = None,
        risk_free_rate: float | None = None,
        dividend_yield: float | None = None,
        show_input_info: bool = False,
        rounding: int | None = None,
        standardize: bool = False,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate American option prices: what calls and puts on each ticker that may be exercised at any time up to
        expiration are worth, with the method of choice.

        Listed options on single stocks are American: they can be exercised at any time up to expiration. Exercising
        early gives up the option's remaining time value but captures the interest on the strike of a put, or the
        dividends a call holder would miss, which makes an in-the-money put, or a call on a stock with a high dividend
        yield, worth more than the European option the Black-Scholes model prices. A call on a stock without dividends
        is never exercised early, and is worth the European price.

        Early exercise pays once the stock price crosses the early exercise boundary, a critical stock price that
        changes with the time to expiration, and as that boundary has no closed form, neither has the American option.
        Its price is the European price plus an early exercise premium, which is either approximated in closed form,
        found from the boundary solved numerically, or found by solving the Black-Scholes equation on a grid.

        The QD+ Approximation (Li, 2010) values the American put as its European value plus the early exercise premium,
        which Kim (1990) wrote as an integral over the early exercise boundary, and approximates that boundary at every
        time to expiration with the smooth-pasting condition of the Ju-Zhong form of the premium. Andersen, Lake and
        Offengenden (2016) combined Kim's integral with Li's approximation of the boundary into a fast pricing method: the
        boundary is solved at the points of the integral, so it is never interpolated.

        The formula for the QD+ Approximation starts from the exponent $$lambda$$ of the quadratic approximation at a time
        to expiration $$tau$$, with r the continuously compounded risk free rate, q the continuously compounded dividend
        yield and $$sigma$$ the annualized volatility:

        - alpha = 2 * r / sigma^2
        - beta = 2 * (r - q) / sigma^2
        - h = 1 - exp(-r * tau)
        - lambda = (-(beta - 1) - sqrt((beta - 1)^2 + 4 * alpha / h)) / 2
        - lambda_h = alpha / (h^2 * sqrt((beta - 1)^2 + 4 * alpha / h))

        The exercise boundary $$B(tau)$$ of a put with strike price K solves the QD+ equation, with $$p(tau, B)$$ the
        European Black-Scholes put at a stock price of B, $$p_tau$$ and $$p_h$$ its derivatives to $$tau$$ and h, N the
        standard normal cumulative distribution function and $$d_1$$ and $$d_2$$ those of the Black-Scholes model at a
        time t and a ratio x of the stock price to the boundary or the strike:

        - d_1(t, x) = (ln(x) + (r - q + sigma^2 / 2) * t) / (sigma * sqrt(t))
        - d_2(t, x) = d_1(t, x) - sigma * sqrt(t)
        - p_h = p_tau / (r * exp(-r * tau))
        - c_0 = -(1 - h) * alpha / (2 * lambda + beta - 1) *
          (p_h(B) / (K - B - p(B)) + 1 / h + lambda_h / (2 * lambda + beta - 1))
        - (1 - exp(-q * tau) * N(-d_1(tau, B / K))) * B + (lambda + c_0) * (K - B - p(tau, B)) = 0

        The put at the stock price S is its European value $$p(S)$$ plus the early exercise premium, the interest on the
        strike less the dividends given up while the stock lies below the boundary, integrated over the time t up to
        the time to expiration T in years with Integral(0, T, f) the integral of f over t from 0 to T. Below the
        boundary the put is worth its exercise value, and the call C follows from the put P by the put-call symmetry
        of McDonald and Schroder (1998):

        - P = p(S) + Integral(0, T, r * K * exp(-r * t) * N(-d_2(t, S / B(T - t))) -
          q * S * exp(-q * t) * N(-d_1(t, S / B(T - t)))) if S > B(T)
        - P = K - S if S <= B(T)
        - C(S, K, r, q) = P(K, S, q, r)

        Li (2010) found it more accurate than the earlier approximations he compared. It is slower than the closed
        forms as it solves the boundary at every point of the integral.

        Read a QD+ value against the European Black-Scholes value of the same option, as the difference is the early
        exercise premium it finds. Compare it with the QD Fixed Point value where precision matters: a gap between
        the two is the error of approximating the exercise boundary instead of solving it.

        The Barone-Adesi-Whaley Approximation (Barone-Adesi and Whaley, 1987) writes the early exercise premium as a
        power of the stock price, which solves the Black-Scholes equation once a term of the equation is left out.
        The premium is scaled so that the option value meets the exercise value at the critical stock price $$S_star$$,
        beyond which exercising is optimal.

        The formula for the Barone-Adesi-Whaley Approximation starts from the exponent $$lambda$$ of the premium, with r
        the continuously compounded risk free rate, q the continuously compounded dividend yield, $$sigma$$ the
        annualized volatility, T the time to expiration in years and $$phi$$ equal to 1 for a call and -1 for a put:

        - alpha = 2 * r / sigma^2
        - beta = 2 * (r - q) / sigma^2
        - h = 1 - exp(-r * T)
        - lambda = (-(beta - 1) + phi * sqrt((beta - 1)^2 + 4 * alpha / h)) / 2

        The critical stock price $$S_star$$, found numerically, is where the European Black-Scholes value $$V_E$$ plus the
        premium equals the exercise value for the strike price K, with N the standard normal cumulative distribution
        function and $$d_1$$ that of the Black-Scholes model at a stock price S:

        - d_1(S) = (ln(S / K) + (r - q + sigma^2 / 2) * T) / (sigma * sqrt(T))
        - phi * (S_star - K) = V_E(S_star) + phi * (1 - exp(-q * T) * N(phi * d_1(S_star))) * S_star / lambda

        The option at the stock price S is its European value plus the premium A, which decays as a power of
        $$S / S_star$$, and its exercise value beyond $$S_star$$:

        - A = phi * (1 - exp(-q * T) * N(phi * d_1(S_star))) * S_star / lambda
        - V = V_E(S) + A * (S / S_star)^lambda if phi * (S_star - S) > 0
        - V = phi * (S - K) if phi * (S_star - S) <= 0

        It is fast and accurate for short maturities, but less so for long ones (Ju and Zhong, 1999).

        Beyond the critical stock price the option is worth its exercise value, so the critical price marks where
        exercising starts to pay. Below it, the value is the European value plus the early exercise premium that the
        approximation adds.

        The Ju-Zhong Approximation (Ju and Zhong, 1999) corrects the Barone-Adesi-Whaley Approximation for the term
        it leaves out, the derivative of the early exercise premium to $$h = 1 - exp(-r * T)$$, which it keeps to first
        order. That divides the premium by $$1 - chi(S)$$, a quadratic in the log distance of the stock price from the
        critical stock price.

        The formula for the Ju-Zhong Approximation starts from the exponent $$lambda$$ of the premium and its derivative
        $$lambda_h$$ to h, with r the continuously compounded risk free rate, q the continuously compounded dividend
        yield, $$sigma$$ the annualized volatility, T the time to expiration in years and $$phi$$ equal to 1 for a call
        and -1 for a put:

        - alpha = 2 * r / sigma^2
        - beta = 2 * (r - q) / sigma^2
        - h = 1 - exp(-r * T)
        - lambda = (-(beta - 1) + phi * sqrt((beta - 1)^2 + 4 * alpha / h)) / 2
        - lambda_h = -phi * alpha / (h^2 * sqrt((beta - 1)^2 + 4 * alpha / h))

        The critical stock price $$S_star$$, found numerically, is that of the Barone-Adesi-Whaley Approximation, with
        $$V_E$$ the European Black-Scholes value, K the strike price, N the standard normal cumulative distribution
        function and $$d_1$$ that of the Black-Scholes model at a stock price S:

        - d_1(S) = (ln(S / K) + (r - q + sigma^2 / 2) * T) / (sigma * sqrt(T))
        - phi * (S_star - K) = V_E(S_star) + phi * (1 - exp(-q * T) * N(phi * d_1(S_star))) * S_star / lambda

        The premium $$A_h$$ at $$S_star$$ and the coefficients b and c of the correction follow, with $$V_{E,T}$$ the
        derivative of the European value to T and $$V_{E,h}$$ its derivative to h at $$S_star$$:

        - A_h = phi * (S_star - K) - V_E(S_star)
        - V_{E,h} = V_{E,T} / (r * exp(-r * T))
        - b = (1 - h) * alpha * lambda_h / (2 * (2 * lambda + beta - 1))
        - c = -(1 - h) * alpha / (2 * lambda + beta - 1) *
          (V_{E,h}(S_star) / A_h + 1 / h + lambda_h / (2 * lambda + beta - 1))

        The option at the stock price S is its European value plus the corrected premium, and its exercise value
        beyond $$S_star$$:

        - chi(S) = b * ln(S / S_star)^2 + c * ln(S / S_star)
        - V = V_E(S) + A_h * (S / S_star)^lambda / (1 - chi(S)) if phi * (S_star - S) > 0
        - V = phi * (S - K) if phi * (S_star - S) <= 0

        It is as fast as the Barone-Adesi-Whaley Approximation and more accurate, most of all for the longer
        maturities (Ju and Zhong, 1999).

        The gap between the Ju-Zhong and Barone-Adesi-Whaley values is the size of that correction, not a separate
        estimate of the American value.

        The QD Fixed Point Method (Andersen, Lake and Offengenden, 2016) solves the early exercise boundary rather
        than approximating it. At the boundary the put is worth its exercise value, which gives an integral equation
        in the boundary (Kim, 1990) that Andersen, Lake and Offengenden rewrite as a fixed point and iterate from the
        QD+ boundary until it no longer changes. It converges to the exact American value.

        The formula for the QD Fixed Point Method solves the boundary $$B(tau)$$ of a put with strike price K at every
        time to expiration $$tau$$ as the fixed point of their FP-A equation, with r the continuously compounded risk free
        rate, q the continuously compounded dividend yield, $$sigma$$ the annualized volatility, n and N the standard
        normal density and cumulative distribution function, $$d_Plus$$ and $$d_Minus$$ the terms of the Black-Scholes
        model at a time t and a ratio x of two prices, and Integral(0, $$tau$$, f) the integral of f over u from 0 to
        $$tau$$:

        - d_Plus(t, x) = (ln(x) + (r - q + sigma^2 / 2) * t) / (sigma * sqrt(t))
        - d_Minus(t, x) = (ln(x) + (r - q - sigma^2 / 2) * t) / (sigma * sqrt(t))
        - N_FP(tau, B) = n(d_Minus(tau, B(tau) / K)) / (sigma * sqrt(tau)) +
          r * Integral(0, tau, exp(r * u) * n(d_Minus(tau - u, B(tau) / B(u))) / (sigma * sqrt(tau - u)))
        - D_FP(tau, B) = n(d_Plus(tau, B(tau) / K)) / (sigma * sqrt(tau)) + N(d_Plus(tau, B(tau) / K)) +
          q * Integral(0, tau, exp(q * u) * (n(d_Plus(tau - u, B(tau) / B(u))) / (sigma * sqrt(tau - u)) +
          N(d_Plus(tau - u, B(tau) / B(u)))))
        - B(tau) = K * exp(-(r - q) * tau) * N_FP(tau, B) / D_FP(tau, B)

        With that boundary, the put at the stock price S is its European value $$p(S)$$ plus the early exercise premium,
        integrated over the time t up to the time to expiration T in years. Below the boundary the put is worth its
        exercise value, and the call C follows from the put P by the put-call symmetry of McDonald and Schroder
        (1998):

        - P = p(S) + Integral(0, T, r * K * exp(-r * t) * N(-d_Minus(t, S / B(T - t))) -
          q * S * exp(-q * t) * N(-d_Plus(t, S / B(T - t)))) if S > B(T)
        - P = K - S if S <= B(T)
        - C(S, K, r, q) = P(K, S, q, r)

        It lies within about 1e-6 of the exact American value, and within 1e-8 for most options, at the cost of
        about 30 to 150 milliseconds per price, which makes it the slowest method and the reference for the others.

        The early exercise premium is the value above the European Black-Scholes price, and each approximation tries to
        recover it, so a gap between two methods is a gap in how well each recovers that premium.

        The Finite Difference Method solves the Black-Scholes partial differential equation of the option value
        backwards from the payoff at expiration on a grid of stock prices and times, and holds the value at or above
        the exercise value at every time step, which is how early exercise enters (Brennan and Schwartz, 1977).

        The formula for the Finite Difference Method writes the Black-Scholes equation for the option value V in the
        log ratio x of the stock price S to the strike price K and the time to expiration $$tau$$, with r the
        continuously compounded risk free rate, q the continuously compounded dividend yield and $$sigma$$ the annualized
        volatility, and $$V_tau$$, $$V_x$$ and $$V_xx$$ the derivatives of V:

        - x = ln(S / K)
        - V_tau = sigma^2 / 2 * V_xx + (r - q - sigma^2 / 2) * V_x - r * V

        The Crank-Nicolson scheme (Crank and Nicolson, 1947) steps it from $$tau$$ to $$tau + Delta tau$$ by averaging the
        discretized operator L of the right-hand side over the two times, with I the identity:

        - (I - Delta tau / 2 * L) * V(tau + Delta tau) = (I + Delta tau / 2 * L) * V(tau)

        After every step the value is held at or above the exercise value, with $$phi$$ equal to 1 for a call and -1 for
        a put:

        - V >= phi * (S - K)

        It is a general method rather than a formula for this one option, and its precision depends on the grid:
        within about 1e-3 of the exact value for a stock price of 100, with an error that scales with the price.

        The Bjerksund-Stensland 2002 Approximation (Bjerksund and Stensland, 2002) values the American call as the
        strategy that exercises once the stock price reaches a flat trigger price. It splits the option's life into
        two periods, each with its own flat trigger price, which brings the price closer to the exact American value
        than the single trigger price of their 1993 version. As the strategy is a feasible one, the price is a lower
        bound of the exact value.

        The formula for the Bjerksund-Stensland 2002 Approximation starts from the trigger prices, with K the strike
        price, r the continuously compounded risk free rate, $$b = r - q$$ the cost of carry with q the continuously
        compounded dividend yield, $$sigma$$ the annualized volatility and T the time to expiration in years. The trigger
        price $$I(t)$$ of a period of length t lies between $$B_0$$, the trigger price just before expiration, and
        $$B_Infinity$$, that of a perpetual option, and the life is split at $$t_1$$:

        - beta = (0.5 - b / sigma^2) + sqrt((b / sigma^2 - 0.5)^2 + 2 * r / sigma^2)
        - B_Infinity = beta / (beta - 1) * K
        - B_0 = max(K, r / (r - b) * K)
        - h(t) = -(b * t + 2 * sigma * sqrt(t)) * K^2 / ((B_Infinity - B_0) * B_0)
        - I(t) = B_0 + (B_Infinity - B_0) * (1 - exp(h(t)))
        - t_1 = (sqrt(5) - 1) / 2 * T
        - I_1 = I(t_1)
        - I_2 = I(T)

        The call at the stock price S is worth $$S - K$$ at or above $$I_2$$, and below it a combination of knock-out
        claims: $$Phi(S, t, gamma, H, I)$$, the value of a claim paying $$S^gamma$$ at t that only pays below H and is
        knocked out at the trigger price I, with N the standard normal cumulative distribution function, and $$Psi$$ its
        counterpart over both periods, which uses the bivariate normal distribution:

        - lambda = (-r + gamma * b + 0.5 * gamma * (gamma - 1) * sigma^2) * t
        - kappa = 2 * b / sigma^2 + (2 * gamma - 1)
        - d = -(ln(S / H) + (b + (gamma - 0.5) * sigma^2) * t) / (sigma * sqrt(t))
        - Phi(S, t, gamma, H, I) = exp(lambda) * S^gamma *
          (N(d) - (I / S)^kappa * N(d - 2 * ln(I / S) / (sigma * sqrt(t))))
        - alpha_1 = (I_1 - K) * I_1^(-beta)
        - alpha_2 = (I_2 - K) * I_2^(-beta)
        - Call = alpha_2 * S^beta - alpha_2 * Phi(S, t_1, beta, I_2, I_2) + Phi(S, t_1, 1, I_2, I_2) -
          Phi(S, t_1, 1, I_1, I_2) - K * Phi(S, t_1, 0, I_2, I_2) + K * Phi(S, t_1, 0, I_1, I_2) +
          alpha_1 * Phi(S, t_1, beta, I_1, I_2) - alpha_1 * Psi(S, T, beta, I_1, I_2, I_1, t_1) +
          Psi(S, T, 1, I_1, I_2, I_1, t_1) - Psi(S, T, 1, K, I_2, I_1, t_1) -
          K * Psi(S, T, 0, I_1, I_2, I_1, t_1) + K * Psi(S, T, 0, K, I_2, I_1, t_1)

        The put follows from the call by the put-call transformation of Bjerksund and Stensland, which swaps the
        stock price and the strike price and turns the rate into $$r - b$$ and the cost of carry into -b:

        - Put(S, K, T, r, b, sigma) = Call(K, S, T, r - b, -b, sigma)

        A call whose cost of carry b is at least r is never exercised early and is worth the Black-Scholes price,
        except a call with $$q <= 0$$ and $$r < q$$ (and a put with $$r <= 0$$ and $$q < r$$), which is exercised between two boundaries that
        no flat trigger price describes and is priced on a binomial tree averaged over 1,000 and 1,001 steps. The flat
        trigger prices can undervalue the option when the risk free rate or the cost of carry is negative.

        Set the 2002 value against the QD Fixed Point value: the shortfall is the approximation error of the flat
        trigger prices, the part of the early exercise premium that this method misses.

        The Bjerksund-Stensland 1993 Approximation (Bjerksund and Stensland, 1993) is the original version: it values
        the American call as the strategy that exercises once the stock price reaches one flat trigger price over the
        option's whole life. It is faster than the 2002 version and lies slightly further below the exact American
        value.

        The formula for the Bjerksund-Stensland 1993 Approximation starts from the trigger price I, with K the strike
        price, r the continuously compounded risk free rate, $$b = r - q$$ the cost of carry with q the continuously
        compounded dividend yield, $$sigma$$ the annualized volatility and T the time to expiration in years. The trigger
        price lies between $$B_0$$, the trigger price just before expiration, and $$B_Infinity$$, that of a perpetual
        option:

        - beta = (0.5 - b / sigma^2) + sqrt((b / sigma^2 - 0.5)^2 + 2 * r / sigma^2)
        - B_Infinity = beta / (beta - 1) * K
        - B_0 = max(K, r / (r - b) * K)
        - h(T) = -(b * T + 2 * sigma * sqrt(T)) * B_0 / (B_Infinity - B_0)
        - I = B_0 + (B_Infinity - B_0) * (1 - exp(h(T)))

        The call at the stock price S is worth $$S - K$$ at or above I, and below it a combination of knock-out claims
        $$Phi(S, T, gamma, H, I)$$, the value of a claim paying $$S^gamma$$ at T that only pays below H and is knocked out
        at the trigger price I, with N the standard normal cumulative distribution function:

        - lambda = (-r + gamma * b + 0.5 * gamma * (gamma - 1) * sigma^2) * T
        - kappa = 2 * b / sigma^2 + (2 * gamma - 1)
        - d = -(ln(S / H) + (b + (gamma - 0.5) * sigma^2) * T) / (sigma * sqrt(T))
        - Phi(S, T, gamma, H, I) = exp(lambda) * S^gamma *
          (N(d) - (I / S)^kappa * N(d - 2 * ln(I / S) / (sigma * sqrt(T))))
        - alpha = (I - K) * I^(-beta)
        - Call = alpha * S^beta - alpha * Phi(S, T, beta, I, I) + Phi(S, T, 1, I, I) - Phi(S, T, 1, K, I) -
          K * Phi(S, T, 0, I, I) + K * Phi(S, T, 0, K, I)

        The put follows from the call by the put-call transformation of Bjerksund and Stensland, which swaps the
        stock price and the strike price and turns the rate into $$r - b$$ and the cost of carry into -b:

        - Put(S, K, T, r, b, sigma) = Call(K, S, T, r - b, -b, sigma)

        A call whose cost of carry b is at least r is never exercised early and is worth the Black-Scholes price,
        except where the option has two exercise boundaries, priced on the binomial tree as in the 2002 version. Like
        the 2002 version, the flat trigger price can undervalue the option when the risk free rate or the cost of
        carry is negative.

        The difference between the American and the European Black-Scholes values is the early exercise premium. The
        premium is largest for a put deep in the money, and for a call it appears only where dividends make early
        exercise worthwhile. The methods differ only in how they find that premium, so the spread between them is the
        approximation error.

        Where the 1993 and 2002 values agree closely, one trigger price describes this option well, and where they
        differ the 2002 value is the more accurate of the two.

        For more information, see the following sources:

        - QD+ Approximation: Li, M. (2010). "Analytical Approximations for the Critical Stock Prices of American
        Options: A Performance Comparison." Review of Derivatives Research, 13(1), 75-99.
        - QD+ Approximation, QD Fixed Point Method: Andersen, L., Lake, M. and Offengenden, D. (2016).
        "High-Performance American Option Pricing." Journal of Computational Finance, 20(1), 39-87.
        - QD+ Approximation, QD Fixed Point Method: Kim, I.J. (1990). "The Analytic Valuation of American Options."
        Review of Financial Studies, 3(4), 547-572.
        - Barone-Adesi-Whaley Approximation: Barone-Adesi, G. and Whaley, R.E. (1987). "Efficient Analytic
        Approximation of American Option Values." Journal of Finance, 42(2), 301-320.
        - Ju-Zhong Approximation: Ju, N. and Zhong, R. (1999). "An Approximate Formula for Pricing American Options."
        Journal of Derivatives, 7(2), 31-40.
        - Finite Difference Method: Brennan, M.J. and Schwartz, E.S. (1977). "The Valuation of American Put Options."
        Journal of Finance, 32(2), 449-462.
        - Finite Difference Method: Crank, J. and Nicolson, P. (1947). "A Practical Method for Numerical Evaluation
        of Solutions of Partial Differential Equations of the Heat-Conduction Type." Mathematical Proceedings of the
        Cambridge Philosophical Society, 43(1), 50-67.
        - Bjerksund-Stensland 2002 Approximation: Bjerksund, P. and Stensland, G. (2002). "Closed Form Valuation of
        American Options." Working paper, Norwegian School of Economics (NHH).
        - Bjerksund-Stensland 1993 Approximation: Bjerksund, P. and Stensland, G. (1993). "Closed-Form Approximation
        of American Options." Scandinavian Journal of Management, 9, S87-S99.
        - Bjerksund-Stensland 2002 Approximation, Bjerksund-Stensland 1993 Approximation: Haug, E.G. (2007). "The
        Complete Guide to Option Pricing Formulas." 2nd edition, McGraw-Hill, sections 3.1.4 and 3.1.3.
        - QD+ Approximation, QD Fixed Point Method: McDonald, R.L. and Schroder, M.D. (1998). "A Parity Result for
        American Options." Journal of Computational Finance, 1(3), 5-13.
        - QD+ Approximation, Barone-Adesi-Whaley Approximation, Ju-Zhong Approximation, QD Fixed Point Method:
        Battauz, A., De Donno, M. and Sbuelz, A. (2015). "Real Options and American Derivatives: The Double
        Continuation Region." Management Science, 61(5), 1094-1107.

        Also known as:
        - QD+ Approximation: QD+, QdPlus, Li's approximation
        - Barone-Adesi-Whaley Approximation: BAW, quadratic approximation
        - Ju-Zhong Approximation: Ju-Zhong quadratic approximation, corrected quadratic approximation
        - QD Fixed Point Method: QdFp, Andersen-Lake-Offengenden
        - Finite Difference Method: Crank-Nicolson, finite differences, PDE method
        - Bjerksund-Stensland 2002 Approximation: BS2002, Bjerksund-Stensland approximation
        - Bjerksund-Stensland 1993 Approximation: BS1993, flat boundary approximation

        Referenced against:
        - QuantLib, QdPlusAmericanEngine (QD+ Approximation): https://www.quantlib.org/reference/class_quant_lib_1_1_qd_plus_american_engine.html
        - QuantLib, BaroneAdesiWhaleyApproximationEngine (Barone-Adesi-Whaley Approximation): https://www.quantlib.org/reference/class_quant_lib_1_1_barone_adesi_whaley_approximation_engine.html
        - QuantLib, JuQuadraticApproximationEngine (Ju-Zhong Approximation): https://www.quantlib.org/reference/class_quant_lib_1_1_ju_quadratic_approximation_engine.html
        - QuantLib, QdFpAmericanEngine (QD Fixed Point Method): https://www.quantlib.org/reference/class_quant_lib_1_1_qd_fp_american_engine.html
        - QuantLib, FdBlackScholesVanillaEngine (QD Fixed Point Method): https://www.quantlib.org/reference/class_quant_lib_1_1_fd_black_scholes_vanilla_engine.html
        - QuantLib, FdBlackScholesVanillaEngine (Bjerksund-Stensland 2002 Approximation): https://www.quantlib.org/reference/class_quant_lib_1_1_fd_black_scholes_vanilla_engine.html
        - QuantLib, BjerksundStenslandApproximationEngine (Bjerksund-Stensland 1993 Approximation): https://www.quantlib.org/reference/class_quant_lib_1_1_bjerksund_stensland_approximation_engine.html

        Shares similar logic:
        - QuantLib, FdBlackScholesVanillaEngine (Finite Difference Method): https://www.quantlib.org/reference/class_quant_lib_1_1_fd_black_scholes_vanilla_engine.html
        - FinancePy, black_scholes_fd (Finite Difference Method): https://github.com/domokane/FinancePy/blob/V1.1.2/financepy/models/finite_difference.py#L318
        - FinancePy, baw_value (Barone-Adesi-Whaley Approximation): https://github.com/domokane/FinancePy/blob/V1.1.2/financepy/models/black_scholes_analytic.py#L682

        Args:
            start_date (str | None, optional): The date whose price, volatility and rates the values
            start from; a date without prices (a weekend or a holiday) uses the last trading day before it, and a
            ticker without a price on that day is left out with a warning. Defaults to None, which uses the
            last date of the historical data.
            put_option (bool, optional): Whether to calculate the put option price. Defaults to False which means
            it will calculate the call option price.
            method (str, optional): The pricing method. Options are: "qd_plus" (QD+ Approximation),
            "barone_adesi_whaley" (Barone-Adesi-Whaley Approximation), "ju_zhong" (Ju-Zhong Approximation),
            "qd_fixed_point" (QD Fixed Point Method), "finite_difference" (Finite Difference Method, Crank-Nicolson),
            "bjerksund_stensland" (Bjerksund-Stensland 2002 Approximation, two flat trigger prices) and
            "bjerksund_stensland_1993" (Bjerksund-Stensland 1993 Approximation, one flat trigger price). Defaults to
            "qd_plus".
            strike_price_range (float): The percentage range to use for the strike prices, between 0 and 1. Defaults to 0.25 which equals
            25% and thus results in strike prices from 75 to 125 if the current stock price is 100.
            strike_step_size (float): The step size to use for the strike prices, above 0. Defaults to 5 which means that the
            strike prices will be 75, 80, 85, ..., 120 and 125 if the current stock price is 100.
            strike_price (float | list[float] | None, optional): The strike price or strike prices to value, each above 0,
            such as 250 or [240, 250, 260], instead of the range around the stock price (strike_price_range and
            strike_step_size are then not used). Defaults to None, which uses the range.
            expiration_time_range (int): The number of days to use for the time to expiration: the columns are the
            expirations 1 up to expiration_time_range - 1 days after the start date, so at least 2. Defaults to 30, which gives
            expirations of 1 to 29 days.
            days_to_expiration (int | list[int] | None, optional): The days to expiration to value, each a whole
            number of at least 1, such as 60 or [30, 60, 90], instead of the range of expiration_time_range (which is
            then not used). Defaults to None, which uses the range.
            risk_free_rate (float, optional): The risk free rate to use for the calculation. Defaults to None, which
            uses the Toolkit's risk-free rate on the pricing date: the 10-year Treasury yield unless the Toolkit's
            risk_free_rate parameter selects another rate, converted from its semi-annual bond-equivalent
            quote to continuous compounding. A rate passed here is used as given, as a continuously compounded rate.
            dividend_yield (float, optional): The dividend yield to use for the calculation. Defaults to None, which
            uses the dividend yield on the pricing date (the dividends of the 365 days up to it relative to its close,
            as the continuously compounded ln(1 + q)). A given value is used as a continuous yield.
            show_input_info (bool, optional): Whether to show the input information. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            standardize (bool, optional): Whether to standardize (Z-Score) the result across the
                time to expiration columns for each ticker and strike price. Defaults to False.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: American option values containing the tickers and strike prices as the index and the time
            to expiration as the columns.

        Notes:
        - S is the stock price (the traded close on the pricing date), r the Toolkit's risk free rate converted to
        continuous compounding, q the dividend yield as $$ln(1 + Dividend Yield)$$, $$sigma$$ the standard deviation of
        the daily returns over the trailing 252 trading days times $$sqrt(252)$$ and T the days to expiration divided by
        365. At zero days to expiration the value is the exercise value.
        - A call on a stock without dividends and a put at a non-positive rate with $$q >= r$$ are never exercised early;
        these are worth the Black-Scholes price, floored at the exercise value. A put at a non-positive rate with
        $$q < r$$ (and a call with $$q <= 0$$ and $$r < q$$) is exercised between two boundaries (Battauz, De Donno and
        Sbuelz, 2015), which the single boundary of the QD+ Approximation, the Barone-Adesi-Whaley Approximation, the
        Ju-Zhong Approximation and the QD Fixed Point Method does not describe; these price it on a binomial tree instead,
        averaged over 1,000 and 1,001 steps.
        - The QD+ Approximation solves the boundary at each of the 64 Gauss-Legendre points of the integral, taken
        over $$sqrt(t)$$, see `american_model.get_qd_plus`.
        - The QD Fixed Point Method holds the boundary at 25 Chebyshev nodes in $$sqrt(tau)$$, starts from the QD+
        boundary and iterates until it changes less than 1e-12, see `american_model.get_qd_fixed_point`.
        - The Finite Difference Method uses a grid of 1,000 steps in $$ln(S / K)$$ and at least 400 time steps (4 per
        expiration day beyond 100 days), with a Rannacher start-up of the Crank-Nicolson scheme and the exercise
        constraint solved at every step by the algorithm of Brennan and Schwartz (1977). As
        $$V(S, K, tau) = K * v(S / K, tau)$$, one solve gives every strike, and the expirations are solved in groups whose
        longest is at most four times their shortest, each on a grid sized for it, so that an expiration a day away is as
        precise as one months away (7.3e-4 at most from a day to a quarter at volatilities up to 100%), see
        `finite_difference_model.get_finite_difference_option_values`.
        - With the Bjerksund-Stensland Approximations, a call whose cost of carry b is at least r is worth the
        Black-Scholes price, and where the trigger price $$I_2$$ (or I) falls to or below the strike, a 1,000-step
        binomial tree prices the option instead. The result is floored at the European price and the exercise value.
        - With the Bjerksund-Stensland Approximations, a call with $$q <= 0$$ and $$r < q$$ and a put with $$r <= 0$$ and $$q < r$$ are exercised
        between two boundaries and priced on a binomial tree averaged over 1,000 and 1,001 steps. Elsewhere they can
        undervalue an option when the risk free rate or the cost of carry is negative (with $$r = -3$$%, $$q = 3$$%,
        $$sigma = 10$$% and $$T = 1$$, an at-the-money call of 2.2419 against 2.2622 for the QD Fixed Point method). A
        warning names the tickers this applies to; the QD+ Approximation prices them accurately.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["VZ"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-01-01",
            end_date="2025-12-31",
        )

        american_put = toolkit.options.get_american_option(
            put_option=True, strike_price_range=0.15, strike_step_size=1, expiration_time_range=91
        )

        american_put.loc["VZ", ["2026-01-30", "2026-03-01", "2026-03-31"]]
        ```

        Which returns:

        |   Strike Price |   2026-01-30 |   2026-03-01 |   2026-03-31 |
        |---------------:|-------------:|-------------:|-------------:|
        |             34 |       0.001  |       0.0226 |       0.0764 |
        |             35 |       0.005  |       0.0551 |       0.1464 |
        |             36 |       0.0193 |       0.1202 |       0.2605 |
        |             37 |       0.0606 |       0.2369 |       0.4335 |
        |             38 |       0.1584 |       0.4268 |       0.6798 |
        |             39 |       0.3523 |       0.71   |       1.0107 |
        |             40 |       0.6807 |       1.1012 |       1.4332 |
        |             41 |       1.1664 |       1.6063 |       1.9493 |
        |             42 |       1.8081 |       2.2221 |       2.5554 |
        |             43 |       2.5816 |       2.9372 |       3.2441 |
        |             44 |       3.4518 |       3.735  |       4.0046 |
        |             45 |       4.3838 |       4.5974 |       4.8251 |
        |             46 |       5.3505 |       5.507  |       5.6935 |
        |             47 |       6.3345 |       6.449  |       6.5986 |
        """
        check_option(
            "method",
            method,
            (
                "qd_plus",
                "barone_adesi_whaley",
                "ju_zhong",
                "qd_fixed_point",
                "finite_difference",
                "bjerksund_stensland",
                "bjerksund_stensland_1993",
            ),
        )

        start_date = self._pricing_date(start_date)
        stock_price = self._prices.loc[start_date]
        volatility = self._volatility.loc[start_date]

        risk_free_rate = (
            risk_free_rate
            if risk_free_rate is not None
            else self._risk_free_rate.loc[start_date]
        )

        time_to_expiration_list = helpers.define_times_to_expiration(
            expiration_time_range, days_to_expiration
        )

        strike_prices_per_ticker = helpers.define_strike_prices(
            tickers=self._tickers,
            stock_price=stock_price,
            strike_step_size=strike_step_size,
            strike_price=strike_price,
            strike_price_range=strike_price_range,
            values_per_strike=len(time_to_expiration_list),
        )

        american_option: dict[str, dict[float, dict[float, float]]] = {}
        dividend_yield_value: dict[str, float] = {}

        for ticker, strike_prices in strike_prices_per_ticker.items():
            try:
                dividend_yield_value[ticker] = (
                    dividend_yield
                    if dividend_yield is not None
                    else self._dividend_yield_on(ticker, start_date)
                )

                if method == "finite_difference":
                    # One solve per group of expirations gives every strike (the value is
                    # homogeneous in the stock and strike price), with four time steps per
                    # expiration day.
                    values = (
                        finite_difference_model.get_finite_difference_option_values(
                            stock_price=float(stock_price.loc[ticker]),
                            strike_prices=np.asarray(strike_prices, dtype=float),
                            times_to_expiration=np.asarray(time_to_expiration_list),
                            risk_free_rate=float(risk_free_rate),
                            volatility=float(volatility.loc[ticker]),
                            dividend_yield=float(dividend_yield_value[ticker]),
                            put_option=put_option,
                            american_option=True,
                            time_steps=max(
                                400, 4 * (round(time_to_expiration_list[-1] * 365) + 1)
                            ),
                        )
                    )
                    american_option[ticker] = {
                        strike_price: dict(
                            zip(time_to_expiration_list, map(float, row), strict=True)
                        )
                        for strike_price, row in zip(strike_prices, values, strict=True)
                    }
                    continue

                if method == "qd_plus":
                    # Every strike price and expiration at once: the boundary of each expiration
                    # is solved once, for all expirations together, and scaled to every strike.
                    american_option[ticker] = helpers.evaluate_on_grid(
                        lambda strike_price, time_to_expiration: american_model.get_qd_plus(
                            stock_price=float(stock_price.loc[ticker]),
                            strike_price=strike_price,
                            risk_free_rate=float(risk_free_rate),
                            volatility=float(volatility.loc[ticker]),
                            time_to_expiration=time_to_expiration,
                            dividend_yield=float(dividend_yield_value[ticker]),
                            put_option=put_option,
                        ),
                        strike_prices,
                        time_to_expiration_list,
                    )
                    continue

                if method in ("bjerksund_stensland", "bjerksund_stensland_1993"):
                    # The closed forms evaluate every strike price and expiration on arrays.
                    american_option[ticker] = helpers.evaluate_on_grid(
                        lambda strike_price, time_to_expiration, ticker=ticker: (
                            black_scholes_model.get_bjerksund_stensland(
                                stock_price=float(stock_price.loc[ticker]),
                                strike_price=strike_price,
                                risk_free_rate=float(risk_free_rate),
                                volatility=float(volatility.loc[ticker]),
                                time_to_expiration=time_to_expiration,
                                dividend_yield=float(dividend_yield_value[ticker]),
                                put_option=put_option,
                                method=(
                                    "1993"
                                    if method == "bjerksund_stensland_1993"
                                    else "2002"
                                ),
                            )
                        ),
                        strike_prices,
                        time_to_expiration_list,
                    )
                    continue

                # The quadratic approximations solve their critical price once per expiration and
                # evaluate every strike at once; the QD fixed point is priced per option.
                american_option[ticker] = helpers.evaluate_on_grid(
                    lambda strike_price, time_to_expiration, ticker=ticker: (
                        american_model.get_american_option(
                            stock_price=float(stock_price.loc[ticker]),
                            strike_price=strike_price,
                            risk_free_rate=float(risk_free_rate),
                            volatility=float(volatility.loc[ticker]),
                            time_to_expiration=time_to_expiration,
                            dividend_yield=float(dividend_yield_value[ticker]),
                            put_option=put_option,
                            method=method,
                        )
                    ),
                    strike_prices,
                    time_to_expiration_list,
                )
            except InvalidArgumentError:
                raise
            except ValueError as error:
                # One ticker the formula cannot value (such as a volatility of zero from constant
                # prices) is left out rather than emptying the result of every ticker.
                logger.warning("No American option value for %s: %s", ticker, error)

        if method in ("bjerksund_stensland", "bjerksund_stensland_1993"):
            # The flat exercise boundaries are derived for a positive rate and cost of carry; below zero the
            # approximation can fall to the European value while early exercise is worth more.
            negative_carry = [
                ticker
                for ticker, ticker_dividend_yield in dividend_yield_value.items()
                if risk_free_rate < 0 or risk_free_rate - ticker_dividend_yield < 0
            ]
            if negative_carry:
                logger.warning(
                    "The Bjerksund-Stensland approximation can undervalue American options when the risk-free rate "
                    "or the cost of carry (the risk-free rate minus the dividend yield) is negative, as for %s. "
                    'Use method="qd_plus" for these.',
                    ", ".join(negative_carry),
                )

        american_option_df = helpers.create_greek_dataframe(
            greek_dictionary=american_option,
            start_date=start_date,
        )

        american_option_df = american_option_df.pipe(
            apply_rounding, rounding if rounding is not None else self._rounding
        )

        if standardize:
            american_option_df = calculate_standardization(
                dataset=american_option_df,
                rounding=rounding if rounding is not None else self._rounding,
                axis="columns",
            )

        if show_input_info:
            helpers.show_input_info(
                start_date=self._daily_historical.index[0],
                end_date=self._daily_historical.index[-1],
                stock_prices=stock_price,
                volatility=volatility,
                risk_free_rate=risk_free_rate,
                dividend_yield=dividend_yield_value,
            )

        return american_option_df

    @handle_errors
    def get_cev_model(
        self,
        start_date: str | None = None,
        put_option: bool = False,
        beta: float = 0.5,
        strike_price_range: float = 0.25,
        strike_step_size: float = 5,
        strike_price: float | list[float] | None = None,
        expiration_time_range: int = 30,
        days_to_expiration: int | list[int] | None = None,
        risk_free_rate: float | None = None,
        dividend_yield: float | None = None,
        show_input_info: bool = False,
        rounding: int | None = None,
        standardize: bool = False,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate European option prices in the constant elasticity of variance (CEV) model of Cox (1975): what
        calls and puts on each ticker are worth when the volatility rises as the stock price falls, with the
        non-central chi-squared formula of Schroder (1989).

        The constant elasticity of variance (CEV) model lets the volatility of a stock depend on its price, σ(S) = δ *
        S^(β - 1). With an elasticity β below 1 the volatility rises as the price falls (the leverage effect), so
        out-of-the-money puts are worth more and out-of-the-money calls less than in the Black-Scholes model (β = 1):
        a downward sloping skew. β = 0.5 is the square-root process and β = 0 an absolute (normal)
        volatility. The stock is absorbed at zero.

        The historical volatility is taken as the local volatility at today's price, δ = σ * S^(1 - β), so the
        at-the-money options are priced close to Black-Scholes and β only adds the skew. β is a model choice rather
        than data.

        The formula for the CEV model is as follows:

        - v = delta^2 * (exp(2 * (r - q) * (1 - beta) * T) - 1) / (2 * (r - q) * (1 - beta)) if r != q
        - v = delta^2 * T if r = q
        - x = F^(2 * (1 - beta)) / ((1 - beta)^2 * v)
        - y = K^(2 * (1 - beta)) / ((1 - beta)^2 * v)
        - Call = exp(-r * T) * (F * (1 - Chi Sq(y, nu + 2, x)) - K * Chi Sq(x, nu, y))
        - Put = exp(-r * T) * (K * (1 - Chi Sq(x, nu, y)) - F * Chi Sq(y, nu + 2, x))

        Where S is the stock price, K is the strike price, r is the continuously compounded risk-free rate, q is the
        continuously compounded dividend yield, $$sigma$$ is the annualized volatility, $$beta$$ is the elasticity, T is
        the time to expiration in years, $$delta = sigma * S^(1 - beta)$$ the local volatility scale,
        $$F = S * exp((r - q) * T)$$ the futures price of the expiration, nu = 1 / (1 - beta) and Chi Sq(z, k, λ) is the
        distribution function of the non-central chi-squared distribution with k degrees of freedom and non-centrality λ.
        With β = 1 the values are those of the Black-Scholes model. At zero days to expiration the value is the exercise
        value.

        The CEV values match Black-Scholes at an elasticity of 1, and as the elasticity falls the out-of-the-money puts
        rise and the calls fall, so the gap by strike is the skew that the elasticity adds. The volatility is the local
        volatility at today's price, so the at-the-money level stays close to Black-Scholes and the change across
        strikes comes from the elasticity. A result that moves a lot with the elasticity is a model choice rather than a
        finding from the data.

        For more information, see the following sources:

        - Cox, J. C. (1975). "Notes on Option Pricing I: Constant Elasticity of Variance Diffusions." Working paper,
          Stanford University (reprinted in The Journal of Portfolio Management, 23(2), 1996).
        - Schroder, M. (1989). "Computing the Constant Elasticity of Variance Option Pricing Formula." The Journal of
          Finance, 44(1), 211-219.

        Also known as: CEV model, constant elasticity of variance model.

        Referenced against:
        - QuantLib, AnalyticCEVEngine: https://github.com/lballabio/QuantLib/blob/v1.44/ql/pricingengines/vanilla/analyticcevengine.hpp#L62

        Args:
            start_date (str | None, optional): The date whose price, volatility and rates the values
            start from; a date without prices (a weekend or a holiday) uses the last trading day before it, and a
            ticker without a price on that day is left out with a warning. Defaults to None, which uses the
            last date of the historical data.
            put_option (bool, optional): Whether to calculate the put option price. Defaults to False which means
            it will calculate the call option price.
            beta (float, optional): The elasticity β, between 0 and 1, where 1 is the Black-Scholes model. Defaults to
            0.5, the square-root process.
            strike_price_range (float): The percentage range to use for the strike prices, between 0 and 1. Defaults to 0.25 which equals
            25% and thus results in strike prices from 75 to 125 if the current stock price is 100.
            strike_step_size (float): The step size to use for the strike prices, above 0. Defaults to 5 which means that the
            strike prices will be 75, 80, 85, ..., 120 and 125 if the current stock price is 100.
            strike_price (float | list[float] | None, optional): The strike price or strike prices to value, each above 0,
            such as 250 or [240, 250, 260], instead of the range around the stock price (strike_price_range and
            strike_step_size are then not used). Defaults to None, which uses the range.
            expiration_time_range (int): The number of days to use for the time to expiration: the columns are the
            expirations 1 up to expiration_time_range - 1 days after the start date, so at least 2. Defaults to 30, which gives
            expirations of 1 to 29 days.
            days_to_expiration (int | list[int] | None, optional): The days to expiration to value, each a whole
            number of at least 1, such as 60 or [30, 60, 90], instead of the range of expiration_time_range (which is
            then not used). Defaults to None, which uses the range.
            risk_free_rate (float, optional): The risk free rate to use for the calculation. Defaults to None, which
            uses the Toolkit's risk-free rate on the pricing date: the 10-year Treasury yield unless the Toolkit's
            risk_free_rate parameter selects another rate, converted from its semi-annual bond-equivalent
            quote to continuous compounding. A rate passed here is used as given, as a continuously compounded rate.
            dividend_yield (float, optional): The dividend yield to use for the calculation. Defaults to None, which
            uses the dividend yield on the pricing date (the dividends of the 365 days up to it relative to its close,
            as the continuously compounded ln(1 + q)). A given value is used as a continuous yield.
            show_input_info (bool, optional): Whether to show the input information. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            standardize (bool, optional): Whether to standardize (Z-Score) the result across the
                time to expiration columns for each ticker and strike price. Defaults to False.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: CEV option values containing the tickers and strike prices as the index and the time to
            expiration as the columns.

        Notes:
        - S is the traded close on the pricing date, q the dividend yield as $$ln(1 + Dividend Yield)$$, $$sigma$$ the
          standard deviation of the daily returns over the trailing 252 trading days times $$sqrt(252)$$ and T the days
          to expiration divided by 365.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-01-01",
            end_date="2025-12-31",
        )

        cev_put = toolkit.options.get_cev_model(
            put_option=True, beta=0.5, strike_price_range=0.15, strike_step_size=10, expiration_time_range=91
        )

        cev_put.loc["AAPL", ["2026-01-30", "2026-03-01", "2026-03-31"]]
        ```

        Which returns:

        |   Strike Price |   2026-01-30 |   2026-03-01 |   2026-03-31 |
        |---------------:|-------------:|-------------:|-------------:|
        |            230 |       0.3865 |       1.6792 |       3.1579 |
        |            240 |       1.0437 |       3.082  |       5.0247 |
        |            250 |       2.4176 |       5.2461 |       7.6031 |
        |            260 |       4.8871 |       8.3465 |      10.9942 |
        |            270 |       8.7686 |      12.5031 |      15.2615 |
        |            280 |      14.1992 |      17.7584 |      20.424  |
        |            290 |      21.0882 |      24.072  |      26.4555 |
        |            300 |      29.1649 |      31.3332 |      33.2904 |
        |            310 |      38.084  |      39.386  |      40.8347 |
        |            320 |      47.5269 |      48.0578 |      48.9786 |
        """
        if not 0 <= beta <= 1:
            raise InvalidArgumentError(
                f"beta must be between 0 and 1, received {beta!r}."
            )

        start_date = self._pricing_date(start_date)
        stock_price = self._prices.loc[start_date]
        volatility = self._volatility.loc[start_date]

        risk_free_rate = (
            risk_free_rate
            if risk_free_rate is not None
            else self._risk_free_rate.loc[start_date]
        )

        time_to_expiration_list = helpers.define_times_to_expiration(
            expiration_time_range, days_to_expiration
        )

        strike_prices_per_ticker = helpers.define_strike_prices(
            tickers=self._tickers,
            stock_price=stock_price,
            strike_step_size=strike_step_size,
            strike_price=strike_price,
            strike_price_range=strike_price_range,
            values_per_strike=len(time_to_expiration_list),
        )

        cev_option: dict[str, dict[float, dict[float, float]]] = {}
        dividend_yield_value: dict[str, float] = {}

        for ticker, strike_prices in strike_prices_per_ticker.items():
            try:
                dividend_yield_value[ticker] = (
                    dividend_yield
                    if dividend_yield is not None
                    else self._dividend_yield_on(ticker, start_date)
                )

                # Every strike price and time to expiration in one call on arrays.
                cev_option[ticker] = helpers.evaluate_on_grid(
                    lambda strike_price, time_to_expiration: cev_model.get_cev(
                        stock_price=float(stock_price.loc[ticker]),
                        strike_price=strike_price,
                        risk_free_rate=float(risk_free_rate),
                        volatility=float(volatility.loc[ticker]),
                        time_to_expiration=time_to_expiration,
                        beta=float(beta),
                        dividend_yield=float(dividend_yield_value[ticker]),
                        put_option=put_option,
                    ),
                    strike_prices,
                    time_to_expiration_list,
                )
            except InvalidArgumentError:
                raise
            except ValueError as error:
                # One ticker the formula cannot value (such as a volatility of zero from constant
                # prices) is left out rather than emptying the result of every ticker.
                logger.warning("No CEV option value for %s: %s", ticker, error)

        cev_option_df = helpers.create_greek_dataframe(
            greek_dictionary=cev_option,
            start_date=start_date,
        )

        cev_option_df = cev_option_df.pipe(
            apply_rounding, rounding if rounding is not None else self._rounding
        )

        if standardize:
            cev_option_df = calculate_standardization(
                dataset=cev_option_df,
                rounding=rounding if rounding is not None else self._rounding,
                axis="columns",
            )

        if show_input_info:
            helpers.show_input_info(
                start_date=self._daily_historical.index[0],
                end_date=self._daily_historical.index[-1],
                stock_prices=stock_price,
                volatility=volatility,
                risk_free_rate=risk_free_rate,
                dividend_yield=dividend_yield_value,
            )

        return cev_option_df

    @handle_errors
    def get_black_76_model(
        self,
        start_date: str | None = None,
        put_option: bool = False,
        strike_price_range: float = 0.25,
        strike_step_size: float = 5,
        strike_price: float | list[float] | None = None,
        expiration_time_range: int = 30,
        days_to_expiration: int | list[int] | None = None,
        risk_free_rate: float | None = None,
        show_input_info: bool = False,
        rounding: int | None = None,
        standardize: bool = False,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Black (1976) model: what European calls and puts on futures and forwards are worth, the
        Black-Scholes model with each ticker's price taken as the futures price.

        The Black (1976) model prices European options on futures and forwards. A futures price already contains the
        cost of carry of the underlying (interest, storage, dividends or the convenience yield of a commodity), so it
        grows at no rate under the risk-neutral measure and the option only discounts its payoff. It suits tickers
        that quote futures prices, such as commodities (GCUSD for gold, CLUSD for crude oil) and index futures. It
        assumes the option expires with the futures contract, so the futures price of each expiration is the one
        quoted today; for an option that expires before its futures contract the price is the same with the time to
        the option's expiration.

        The formula for the Black (1976) model is as follows:

        - d_1 = (ln(F / K) + (sigma^2 / 2) * t) / (sigma * sqrt(t))
        - d_2 = d_1 - sigma * sqrt(t)
        - Call Option Price = exp(-r * t) * (F * N(d_1) - K * N(d_2))
        - Put Option Price = exp(-r * t) * (K * N(-d_2) - F * N(-d_1))

        Where F is the futures price, K is the strike price, r is the continuously compounded risk-free rate, $$sigma$$ is
        the annualized volatility of the futures price, t is the time to expiration in years and N is the standard
        normal distribution. At zero days to expiration the value is the exercise value.

        The Black-76 value is the value of a call or put on the futures price itself, so a futures price above the
        strike raises a call and lowers a put. The carry is already in the futures price, so the option discounts its
        payoff at the risk-free rate alone. The volatility is that of the futures price, not of the spot price, so a
        spot-based volatility sets the option wrongly for a contract that quotes futures.

        For more information, see the following sources:

        - Black, F. (1976). "The Pricing of Commodity Contracts." Journal of Financial Economics, 3(1-2), 167-179.

        Also known as: Black-76, Black's model, Black futures option model.

        Referenced against:
        - QuantLib, blackFormula: https://www.quantlib.org/reference/namespace_quant_lib.html#adfe71f9b0b157cae6e4bd53faaa676af

        Shares similar logic:
        - FinancePy, Black: https://github.com/domokane/FinancePy/blob/V1.1.2/financepy/models/black.py#L18

        Args:
            start_date (str | None, optional): The date whose price, volatility and rates the values
            start from; a date without prices (a weekend or a holiday) uses the last trading day before it, and a
            ticker without a price on that day is left out with a warning. Defaults to None, which uses the
            last date of the historical data.
            put_option (bool, optional): Whether to calculate the put option price. Defaults to False which means
            it will calculate the call option price.
            strike_price_range (float): The percentage range to use for the strike prices, between 0 and 1. Defaults to 0.25 which equals
            25% and thus results in strike prices from 75 to 125 if the current futures price is 100.
            strike_step_size (float): The step size to use for the strike prices, above 0. Defaults to 5 which means that the
            strike prices will be 75, 80, 85, ..., 120 and 125 if the current futures price is 100.
            strike_price (float | list[float] | None, optional): The strike price or strike prices to value, each above 0,
            such as 250 or [240, 250, 260], instead of the range around the stock price (strike_price_range and
            strike_step_size are then not used). Defaults to None, which uses the range.
            expiration_time_range (int): The number of days to use for the time to expiration: the columns are the
            expirations 1 up to expiration_time_range - 1 days after the start date, so at least 2. Defaults to 30, which gives
            expirations of 1 to 29 days.
            days_to_expiration (int | list[int] | None, optional): The days to expiration to value, each a whole
            number of at least 1, such as 60 or [30, 60, 90], instead of the range of expiration_time_range (which is
            then not used). Defaults to None, which uses the range.
            risk_free_rate (float, optional): The risk free rate to use for the calculation. Defaults to None, which
            uses the Toolkit's risk-free rate on the pricing date: the 10-year Treasury yield unless the Toolkit's
            risk_free_rate parameter selects another rate, converted from its semi-annual bond-equivalent
            quote to continuous compounding. A rate passed here is used as given, as a continuously compounded rate.
            show_input_info (bool, optional): Whether to show the input information. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            standardize (bool, optional): Whether to standardize (Z-Score) the result across the
                time to expiration columns for each ticker and strike price. Defaults to False.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Black-76 values containing the tickers and strike prices as the index and the time to
            expiration as the columns.

        Notes:
        - F is the traded close on the pricing date, $$sigma$$ the standard deviation of the daily returns over the
          trailing 252 trading days times $$sqrt(252)$$ and t the days to expiration divided by 365.
        - The implied volatility of a quoted option on a futures contract is
          `black_scholes_model.get_black_76_implied_volatility`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["GCUSD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-01-01",
            end_date="2025-12-31",
        )

        black_76 = toolkit.options.get_black_76_model(
            strike_price_range=0.1, strike_step_size=100, expiration_time_range=91
        )

        black_76.loc["GCUSD", ["2026-01-30", "2026-03-01", "2026-03-31"]]
        ```

        Which returns:

        |   Strike Price |   2026-01-30 |   2026-03-01 |   2026-03-31 |
        |---------------:|-------------:|-------------:|-------------:|
        |           3900 |     442.905  |     454.105  |     468.105  |
        |           4000 |     349.15   |     368.535  |     388.087  |
        |           4100 |     262.153  |     290.585  |     315.343  |
        |           4200 |     185.691  |     222.011  |     250.855  |
        |           4300 |     123.028  |     163.997  |     195.201  |
        |           4400 |      75.7173 |     116.939  |     148.498  |
        |           4500 |      43.0764 |      80.4062 |     110.409  |
        |           4600 |      22.5863 |      53.2835 |      80.2235 |
        |           4700 |      10.9008 |      34.0278 |      56.973  |
        |           4800 |       4.843  |      20.9478 |      39.5581 |
        """
        start_date = self._pricing_date(start_date)
        futures_price = self._prices.loc[start_date]
        volatility = self._volatility.loc[start_date]

        risk_free_rate = (
            risk_free_rate
            if risk_free_rate is not None
            else self._risk_free_rate.loc[start_date]
        )

        time_to_expiration_list = helpers.define_times_to_expiration(
            expiration_time_range, days_to_expiration
        )

        strike_prices_per_ticker = helpers.define_strike_prices(
            tickers=self._tickers,
            stock_price=futures_price,
            strike_step_size=strike_step_size,
            strike_price=strike_price,
            strike_price_range=strike_price_range,
            values_per_strike=len(time_to_expiration_list),
        )

        # Every strike price and time to expiration in one call on arrays.
        black_76: dict[str, dict[float, dict[float, float]]] = {
            ticker: helpers.evaluate_on_grid(
                lambda strike_price, time_to_expiration, ticker=ticker: black_scholes_model.get_black_76(
                    forward_price=float(futures_price.loc[ticker]),
                    strike_price=strike_price,
                    risk_free_rate=float(risk_free_rate),
                    volatility=float(volatility.loc[ticker]),
                    time_to_expiration=time_to_expiration,
                    put_option=put_option,
                ),
                strike_prices,
                time_to_expiration_list,
            )
            for ticker, strike_prices in strike_prices_per_ticker.items()
        }

        black_76_df = helpers.create_greek_dataframe(
            greek_dictionary=black_76,
            start_date=start_date,
        )

        black_76_df = black_76_df.pipe(
            apply_rounding, rounding if rounding is not None else self._rounding
        )

        if standardize:
            black_76_df = calculate_standardization(
                dataset=black_76_df,
                rounding=rounding if rounding is not None else self._rounding,
                axis="columns",
            )

        if show_input_info:
            helpers.show_input_info(
                start_date=self._daily_historical.index[0],
                end_date=self._daily_historical.index[-1],
                stock_prices=futures_price,
                volatility=volatility,
                risk_free_rate=risk_free_rate,
            )

        return black_76_df

    @handle_errors
    def get_monte_carlo_option_price(
        self,
        start_date: str | None = None,
        put_option: bool = False,
        strike_price_range: float = 0.25,
        strike_step_size: float = 5,
        strike_price: float | list[float] | None = None,
        expiration_time_range: int = 30,
        days_to_expiration: int | list[int] | None = None,
        risk_free_rate: float | None = None,
        dividend_yield: float | None = None,
        simulations: int = 10_000,
        time_steps: int = 100,
        seed: int | None = 0,
        show_standard_error: bool = False,
        show_input_info: bool = False,
        rounding: int | None = None,
        standardize: bool = False,
        show_columns: str | list[str] | None = None,
        american_option: bool = False,
        variance_reduction: Literal["antithetic", "control_variate"] | None = None,
        sequence: Literal["pseudo_random", "sobol"] = "pseudo_random",
    ):
        """
        Calculate option prices through Monte Carlo simulation: what European calls and puts on each ticker are
        worth on simulated Geometric Brownian Motion (GBM) stock price paths, or American ones by least-squares
        Monte Carlo (Longstaff and Schwartz, 2001).

        Monte Carlo simulation prices an option by simulating a large number of possible future paths for the
        underlying stock price under the risk-neutral measure, computing the option's payoff at expiration for each
        simulated path, and then discounting the average payoff back to the present. It needs no closed form, so it
        also prices payoffs that have none, at the cost of a sampling error.

        The formula for the Monte Carlo price is as follows:

        - Delta t = T / `time_steps`
        - S(t+Delta t) = S(t) * exp((r - q - sigma^2 / 2) * Delta t + sigma * sqrt(Delta t) * Z)
        - Call Price = exp(-r * T) * mean(max(S(T) - K, 0))
        - Put Price = exp(-r * T) * mean(max(K - S(T), 0))
        - Standard Error = std(Discounted Payoff) / sqrt(`simulations`)

        Where $$S(t)$$ is the stock price at time t, K is the strike price, r is the continuously compounded risk-free
        rate, q is the continuously compounded dividend yield, $$sigma$$ is the annualized volatility, T is the time to
        expiration in years, Z is a standard normal random variable, std is the sample standard deviation over the
        paths, and the time steps and simulations are the numbers of steps and paths.

        An American option can be exercised at each of the time steps: stepping back from expiration, the discounted cash
        flows of the paths in the money are regressed on a constant and the weighted Laguerre polynomials
        $$e^(-x/2) * L_n(x)$$, $$n = 0$$, 1, 2, of $$x = S(t) / K$$, and a path is exercised where its exercise value
        beats the fitted continuation value (Longstaff and Schwartz, 2001).

        The formula for the American option is as follows:

        - C(t) = beta_0 + sum(n=1..2, beta_n * exp(-x / 2) * L_n(x))
        - Cash Flow(t) = phi * (S(t) - K) if phi * (S(t) - K) > C(t)
        - Cash Flow(t) = exp(-r * Delta t) * Cash Flow(t+Delta t) if phi * (S(t) - K) <= C(t)
        - American Price = max(phi * (S - K), mean(exp(-r * Delta t) * Cash Flow(Delta t)))

        Where $$C(t)$$ is the continuation value, fitted on the in-the-money paths at t, $$beta_n$$ are the regression
        coefficients, $$L_n$$ the Laguerre polynomials and $$phi$$ is 1 for a call and -1 for a put.

        Two variance reductions and quasi-random numbers narrow the standard error at the same
        number of paths (Glasserman, 2003, chapters 4 and 5):

        - Antithetic variates: every path Z is paired with -Z (simulations must be
          even) and the standard error comes from the averages of the pairs.
        - Control variate: X is the discounted stock price at expiration (E[X] = S * e^(-q * T)) for a
          European option and the discounted European payoff (E[X] its Black-Scholes price) for
          an American option, with the formula below.
        - Sobol sequence: scrambled Sobol points with a Brownian bridge in 16 independently
          scrambled replications, whose spread gives the standard error; the error shrinks
          close to 1 / simulations rather than 1 / √simulations.

        The formula for the control variate is as follows:

        - Price = mean(Y - beta * (X - E(X)))
        - beta = cov(Y, X) / var(X)

        Where Y is the discounted payoff of a path.

        As it is a simulation, the result comes with sampling error. The standard error measures it: as a rule of
        thumb, the true price lies within plus or minus 2 times the standard error roughly 95% of the time.

        For more information, see the following sources:

        - Boyle, P. P. (1977). "Options: A Monte Carlo Approach." Journal of Financial Economics, 4(3), 323-338.
        - Longstaff, F. A. and Schwartz, E. S. (2001). "Valuing American Options by Simulation: A Simple Least-Squares
          Approach." The Review of Financial Studies, 14(1), 113-147.
        - Glasserman, P. (2003). "Monte Carlo Methods in Financial Engineering." Springer.

        Also known as: Monte Carlo option pricing, simulation-based option pricing.

        Shares similar logic:
        - QuantLib, MCEuropeanEngine (European): https://www.quantlib.org/reference/class_quant_lib_1_1_m_c_european_engine.html
        - QuantLib, MCAmericanEngine (American): https://www.quantlib.org/reference/class_quant_lib_1_1_m_c_american_engine.html
        - FinancePy, equity_lsmc (American): https://github.com/domokane/FinancePy/blob/V1.1.2/financepy/models/equity_lsmc.py#L39

        Args:
            start_date (str | None, optional): The date whose price, volatility and rates the values
            start from; a date without prices (a weekend or a holiday) uses the last trading day before it, and a
            ticker without a price on that day is left out with a warning. Defaults to None, which uses the
            last date of the historical data.
            put_option (bool, optional): Whether to calculate the put option price. Defaults to False which means
            it will calculate the call option price.
            strike_price_range (float): The percentage range to use for the strike prices, between 0 and 1. Defaults to 0.25 which equals
            25% and thus results in strike prices from 75 to 125 if the current stock price is 100.
            strike_step_size (float): The step size to use for the strike prices, above 0. Defaults to 5 which means that the
            strike prices will be 75, 80, 85, ..., 120 and 125 if the current stock price is 100.
            strike_price (float | list[float] | None, optional): The strike price or strike prices to value, each above 0,
            such as 250 or [240, 250, 260], instead of the range around the stock price (strike_price_range and
            strike_step_size are then not used). Defaults to None, which uses the range.
            expiration_time_range (int): The number of days to use for the time to expiration: the columns are the
            expirations 1 up to expiration_time_range - 1 days after the start date, so at least 2. Defaults to 30, which gives
            expirations of 1 to 29 days.
            days_to_expiration (int | list[int] | None, optional): The days to expiration to value, each a whole
            number of at least 1, such as 60 or [30, 60, 90], instead of the range of expiration_time_range (which is
            then not used). Defaults to None, which uses the range.
            risk_free_rate (float, optional): The risk free rate to use for the calculation. Defaults to None, which
            uses the Toolkit's risk-free rate on the pricing date: the 10-year Treasury yield unless the Toolkit's
            risk_free_rate parameter selects another rate, converted from its semi-annual bond-equivalent
            quote to continuous compounding. A rate passed here is used as given, as a continuously compounded rate.
            dividend_yield (float, optional): The dividend yield to use for the calculation. Defaults to None, which
            uses the dividend yield on the pricing date (the dividends of the 365 days up to it relative to its close,
            as the continuously compounded ln(1 + q)). A given value is used as a continuous yield.
            simulations (int, optional): The number of simulated stock price paths, at least 1. Defaults to 10,000.
            time_steps (int, optional): The number of time steps used to build each simulated path, at least 1.
            Defaults to 100.
            seed (int | None, optional): The seed used to initialize the random number generator, ensuring
            reproducible results; None draws new paths on every call. Defaults to 0.
            show_standard_error (bool, optional): Whether to also return the standard error of each Monte Carlo
            estimate as a second DataFrame. Defaults to False.
            show_input_info (bool, optional): Whether to show the input information. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            standardize (bool, optional): Whether to standardize (Z-Score) the result across the
                time to expiration columns for each ticker and strike price. Defaults to False.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.
            american_option (bool, optional): Whether to price American options by least-squares Monte
            Carlo, exercisable at each time step. Defaults to False.
            variance_reduction (str | None, optional): The variance reduction. Options are: None (none),
            "antithetic" (antithetic variates), "control_variate" (control variate). Defaults to None.
            sequence (str, optional): The random numbers. Options are: "pseudo_random" (pseudo-random numbers),
            "sobol" (scrambled Sobol points, at least 32 simulations). Defaults to "pseudo_random".

        Returns:
            pd.DataFrame: Monte Carlo option values containing the tickers and strike prices as the index and the
            time to expiration as the columns. If show_standard_error is True, a tuple of (prices, standard_errors)
            is returned instead.

        Notes:
        - S is the traded close on the pricing date, q the dividend yield as $$ln(1 + Dividend Yield)$$, $$sigma$$ the
          standard deviation of the daily returns over the trailing 252 trading days times $$sqrt(252)$$ and T the days
          to expiration divided by 365.
        - The paths are simulated over the time steps (100 by default) and the payoffs averaged over the simulated
          paths (10,000 by default).
        - The American option is priced by `monte_carlo_model.get_longstaff_schwartz_option`.
        - All strike prices of an expiry are priced on the same simulated paths (common random numbers), which keeps
          the prices consistent across strikes and means the paths are simulated once per expiry rather than once
          per strike. The European expiries share one set of standardised shocks, each scaled to its own time to
          expiration, which with a seed gives the prices of simulating every expiry with that seed.
        - The seed makes the results reproducible; without one (None) every call draws new paths. The libraries
          below draw their own random numbers, which give other paths.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["COST"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-01-01",
            end_date="2025-12-31",
        )

        monte_carlo = toolkit.options.get_monte_carlo_option_price(
            strike_price_range=0.1, strike_step_size=10, expiration_time_range=31, seed=42
        )

        monte_carlo.loc["COST", ["2026-01-07", "2026-01-14", "2026-01-30"]]
        ```

        Which returns:

        |   Strike Price |   2026-01-07 |   2026-01-14 |   2026-01-30 |
        |---------------:|-------------:|-------------:|-------------:|
        |            770 |      92.8712 |      93.4178 |      95.1631 |
        |            780 |      82.8804 |      83.4928 |      85.5947 |
        |            790 |      72.8944 |      73.6473 |      76.2372 |
        |            800 |      62.9375 |      63.9363 |      67.1776 |
        |            810 |      53.0607 |      54.4486 |      58.49   |
        |            820 |      43.3666 |      45.3481 |      50.2664 |
        |            830 |      34.0541 |      36.7981 |      42.5944 |
        |            840 |      25.4471 |      28.9931 |      35.5504 |
        |            850 |      17.8995 |      22.0913 |      29.1762 |
        |            860 |      11.7123 |      16.2119 |      23.5432 |
        |            870 |       7.0923 |      11.4611 |      18.6827 |
        |            880 |       3.9767 |       7.8036 |      14.5838 |
        |            890 |       2.0394 |       5.1199 |      11.2047 |
        |            900 |       0.961  |       3.213  |       8.4756 |
        |            910 |       0.4225 |       1.9345 |       6.2838 |
        |            920 |       0.1698 |       1.1303 |       4.5777 |
        |            930 |       0.0582 |       0.6374 |       3.2774 |
        |            940 |       0.018  |       0.3432 |       2.3097 |
        |            950 |       0.0049 |       0.1773 |       1.6158 |
        """
        validate_window("simulations", simulations)
        validate_window("time_steps", time_steps)

        start_date = self._pricing_date(start_date)
        stock_price = self._prices.loc[start_date]
        volatility = self._volatility.loc[start_date]

        risk_free_rate = (
            risk_free_rate
            if risk_free_rate is not None
            else self._risk_free_rate.loc[start_date]
        )

        time_to_expiration_list = helpers.define_times_to_expiration(
            expiration_time_range, days_to_expiration
        )

        strike_prices_per_ticker = helpers.define_strike_prices(
            tickers=self._tickers,
            stock_price=stock_price,
            strike_step_size=strike_step_size,
            strike_price=strike_price,
            strike_price_range=strike_price_range,
            # A value from paths of the variance reductions or Sobol points evaluates every
            # path per strike: about 0.4 milliseconds a value at 10,000 paths, so it counts as
            # a value per 1,000 paths. The plain estimate sorts the paths once per expiration.
            values_per_strike=len(time_to_expiration_list)
            * (
                1
                if variance_reduction is None and sequence == "pseudo_random"
                else -(-simulations // 1_000)
            ),
        )

        monte_carlo_price: dict[str, dict[float, dict[float, float]]] = {}
        monte_carlo_error: dict[str, dict[float, dict[float, float]]] = {}
        dividend_yield_value: dict[str, float] = {}

        logger.info("Running Monte Carlo Simulations")
        for ticker, strike_prices in strike_prices_per_ticker.items():
            monte_carlo_price[ticker] = {}
            monte_carlo_error[ticker] = {}
            dividend_yield_value[ticker] = (
                dividend_yield
                if dividend_yield is not None
                else self._dividend_yield_on(ticker, start_date)
            )

            for strike in strike_prices:
                monte_carlo_price[ticker][strike] = {}
                monte_carlo_error[ticker][strike] = {}

            inputs = {
                "stock_price": float(stock_price.loc[ticker]),
                "strike_prices": np.asarray(strike_prices, dtype=float),
                "risk_free_rate": float(risk_free_rate),
                "volatility": float(volatility.loc[ticker]),
                "dividend_yield": float(dividend_yield_value[ticker]),
                "put_option": put_option,
                "simulations": simulations,
                "time_steps": time_steps,
                "seed": seed,
                "variance_reduction": variance_reduction,
                "sequence": sequence,
            }

            if not american_option:
                # Every strike and expiry is priced on one set of simulated paths, scaled to
                # each expiry, which with a seed gives the same prices as simulating per
                # strike and expiry.
                prices, standard_errors = options_model.get_monte_carlo_option_prices(
                    **inputs, time_to_expiration=np.asarray(time_to_expiration_list)
                )
                monte_carlo_price[ticker] = {
                    strike_price: dict(
                        zip(time_to_expiration_list, map(float, row), strict=True)
                    )
                    for strike_price, row in zip(strike_prices, prices, strict=True)
                }
                monte_carlo_error[ticker] = {
                    strike_price: dict(
                        zip(time_to_expiration_list, map(float, row), strict=True)
                    )
                    for strike_price, row in zip(
                        strike_prices, standard_errors, strict=True
                    )
                }
                continue

            # Every strike is priced on the same simulated paths of an expiry, which with
            # a seed gives the same prices as simulating per strike, once per expiry.
            for time_to_expiration in time_to_expiration_list:
                prices, standard_errors = (
                    monte_carlo_model.get_longstaff_schwartz_option_prices(
                        **inputs, time_to_expiration=time_to_expiration
                    )
                )
                for strike, price, standard_error in zip(
                    strike_prices, prices, standard_errors, strict=True
                ):
                    monte_carlo_price[ticker][strike][time_to_expiration] = float(price)
                    monte_carlo_error[ticker][strike][time_to_expiration] = float(
                        standard_error
                    )

        monte_carlo_price_df = helpers.create_greek_dataframe(
            greek_dictionary=monte_carlo_price,
            start_date=start_date,
        )
        monte_carlo_price_df = monte_carlo_price_df.pipe(
            apply_rounding, rounding if rounding is not None else self._rounding
        )

        if standardize:
            monte_carlo_price_df = calculate_standardization(
                dataset=monte_carlo_price_df,
                rounding=rounding if rounding is not None else self._rounding,
                axis="columns",
            )

        if show_input_info:
            helpers.show_input_info(
                start_date=self._daily_historical.index[0],
                end_date=self._daily_historical.index[-1],
                stock_prices=stock_price,
                volatility=volatility,
                risk_free_rate=risk_free_rate,
                dividend_yield=dividend_yield_value,
            )

        if show_standard_error:
            monte_carlo_error_df = helpers.create_greek_dataframe(
                greek_dictionary=monte_carlo_error,
                start_date=start_date,
            )
            monte_carlo_error_df = monte_carlo_error_df.pipe(
                apply_rounding, rounding if rounding is not None else self._rounding
            )

            return monte_carlo_price_df, monte_carlo_error_df

        return monte_carlo_price_df

    @handle_errors
    def get_barrier_option(
        self,
        start_date: str | None = None,
        put_option: bool = False,
        barrier_percentage: float = 0.9,
        barrier_direction: str = "down",
        knock_type: str = "out",
        rebate: float = 0.0,
        upper_barrier_percentage: float = 1.1,
        barrier_window: str = "full",
        window_share: float = 0.5,
        soft_barrier_percentage: float | None = None,
        monitoring: str = "continuous",
        strike_price_range: float = 0.25,
        strike_step_size: float = 5,
        strike_price: float | list[float] | None = None,
        expiration_time_range: int = 30,
        days_to_expiration: int | list[int] | None = None,
        risk_free_rate: float | None = None,
        dividend_yield: float | None = None,
        show_input_info: bool = False,
        rounding: int | None = None,
        standardize: bool = False,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the closed-form price of a barrier option: what a European option on each ticker is worth that
        knocks in or out when the stock price touches a barrier, single (up or down) with the Reiner & Rubinstein
        (1991) formulas, double, partial-time, soft or discretely watched.

        A barrier option is a path-dependent option whose payoff (and existence)
        depends on whether the underlying stock price touches a pre-specified barrier
        level at any point before expiration:

        - Knock-out: the option becomes worthless if the barrier is touched.
        - Knock-in: the option only comes into existence if the barrier is touched.
        - Down barrier: the barrier is below the current stock price.
        - Up barrier: the barrier is above the current stock price.

        Besides the single barrier watched continuously over the whole life, the barrier can be:

        - Double: a lower barrier and an upper barrier, each a percentage of the stock price;
          the knock-out pays only when the stock price stays between the two, priced with the
          series of Ikeda and Kunitomo (1992) for flat barriers.
        - Partial-time: watched only during the first (a start window) or the last (an end
          window) share of the life (Heynen & Kat, 1994). With an end window the option is also
          knocked out (or in) when the stock price is beyond the barrier at the start of the
          window.
        - Soft: a band between the barrier and a second, soft barrier through which the option
          knocks out gradually (Hart & Ross, 1994): a soft down-and-out pays the vanilla payoff
          times $$(min S - L) / (U - L)$$, the share of the band the lowest price did not reach,
          which is the average of the hard barrier prices over the band.
        - Discretely watched (daily, weekly or monthly): checked only at each close, which
          is priced by moving the barriers away from the stock price by e^(0.5826 * σ * √Δt), with Δt = 1/252,
          1/52 or 1/12 (Broadie, Glasserman & Kou, 1997). A daily barrier is crossed noticeably less often than
          a continuous one, so it is worth setting for a knock-out with a barrier close to the stock price.

        The formula for a single barrier (Reiner and Rubinstein, 1991, in the notation of Haug, 2007) is as follows:

        - mu = (b - sigma^2 / 2) / sigma^2
        - lambda = sqrt(mu^2 + 2 * r / sigma^2)
        - x_1 = ln(S / K) / (sigma * sqrt(T)) + (1 + mu) * sigma * sqrt(T)
        - z = ln(H / S) / (sigma * sqrt(T)) + lambda * sigma * sqrt(T)
        - A = phi * S * exp((b - r) * T) * N(phi * x_1) - phi * K * exp(-r * T) * N(phi * x_1 - phi * sigma * sqrt(T))
        - C = phi * S * exp((b - r) * T) * (H / S)^(2 * (mu + 1)) * N(eta * y_1) -
          phi * K * exp(-r * T) * (H / S)^(2 * mu) * N(eta * y_1 - eta * sigma * sqrt(T))
        - E = `rebate` * exp(-r * T) * (N(eta * x_2 - eta * sigma * sqrt(T)) - (H / S)^(2 * mu) *
          N(eta * y_2 - eta * sigma * sqrt(T)))
        - F = `rebate` * ((H / S)^(mu + lambda) * N(eta * z) + (H / S)^(mu - lambda) *
          N(eta * z - 2 * eta * lambda * sigma * sqrt(T)))

        Where H is the barrier, $$b = r - q$$ the cost of carry, $$phi$$ is 1 for a call and -1 for a put, $$eta$$ is 1
        for a down barrier and -1 for an up barrier and the rebate is paid in the scenario where the option does not
        exist. $$x_2$$, $$y_1$$ and $$y_2$$ are $$x_1$$ with $$ln(S / H)$$, $$ln(H^2 / (S * K))$$ and $$ln(H / S)$$ in
        place of $$ln(S / K)$$, B is A with $$x_2$$ in place of $$x_1$$ and D is C with $$y_2$$ in place of $$y_1$$.

        Each price adds up these terms, the first sum when $$K > H$$ and the second when $$K <= H$$: the Down and Out Call
        is $$A - C + F$$ or $$B - D + F$$, the Down and In Call $$C + E$$ or $$A - B + D + E$$, the Up and Out Call F or
        $$A - B + C - D + F$$, the Up and In Call $$A + E$$ or $$B - C + D + E$$, the Down and Out Put
        $$A - B + C - D + F$$ or F, the Down and In Put $$B - C + D + E$$ or $$A + E$$, the Up and Out Put $$B - D + F$$
        or $$A - C + F$$ and the Up and In Put $$A - B + D + E$$ or $$C + E$$.

        The formula for the double knock-out, with a lower barrier L and an upper barrier U, is as follows:

        - Double Knock Out Call = S * exp((b - r) * T) * sum(n=-Infinity..Infinity, (U^n / L^n)^mu_D *
          (N(d_{1,n}) - N(d_{2,n})) - (L^(n + 1) / (U^n * S))^mu_D * (N(d_{3,n}) - N(d_{4,n}))) -
          K * exp(-r * T) * sum(n=-Infinity..Infinity, (U^n / L^n)^(mu_D - 2) * (N(d_{1,n} - sigma * sqrt(T)) -
          N(d_{2,n} - sigma * sqrt(T))) - (L^(n + 1) / (U^n * S))^(mu_D - 2) * (N(d_{3,n} - sigma * sqrt(T)) -
          N(d_{4,n} - sigma * sqrt(T))))
        - d_{1,n} = (ln(S * U^(2 * n) / (K_L * L^(2 * n))) + (b + sigma^2 / 2) * T) / (sigma * sqrt(T))
        - d_{3,n} = (ln(L^(2 * n + 2) / (K_L * S * U^(2 * n))) + (b + sigma^2 / 2) * T) / (sigma * sqrt(T))
        - mu_D = 2 * b / sigma^2 + 1

        Where $$K_L = max(K, L)$$ is the lowest price at which the call pays, and $$d_{2,n}$$ and $$d_{4,n}$$ are
        $$d_{1,n}$$ and $$d_{3,n}$$ with U in place of $$K_L$$. The put is priced the same way over the prices between L
        and $$min(K, U)$$.

        The formula for the partial-time knock-out with a start window is as follows:

        - Start Window Knock Out = exp(-r * t_1) * (E(BS(S(t_1)) * I_S) - (H / S)^(2 * mu) * E(BS(S(t_1) * (H / S)^2) *
          I_R))

        Where $$t_1$$ is the end of the start window, a share of T, BS the Black-Scholes price over $$T - t_1$$,
        $$I_S = 1$$ when $$eta * S(t_1) > eta * H$$ and 0 otherwise and $$I_R = 1$$ when
        $$eta * S(t_1) * (H / S)^2 > eta * H$$ and 0 otherwise.

        The formula for the partial-time knock-out with an end window is as follows:

        - End Window Knock Out = exp(-r * t_1) * E(KO(S(t_1)) * I_S)

        Where $$t_1$$ is the start of the end window, the share of T before it, and KO the single barrier knock-out price
        above over $$T - t_1$$. Both expectations are closed form with the bivariate normal distribution.

        The formula for the soft knock-out, with the soft barrier band from L to U, is as follows:

        - Soft Knock Out = 1 / (U - L) * Integral(L, U, Knock Out(H))

        Where L and U are the barrier and the soft barrier and $$Integral(L, U, f)$$ is the integral of f over H from L to
        U.

        A discretely watched barrier moves away from the stock price. The formula for discrete monitoring is as
        follows:

        - H_Discrete = H * exp(0.5826 * sigma * sqrt(Delta t)) if H > S
        - H_Discrete = H * exp(-0.5826 * sigma * sqrt(Delta t)) if H < S

        The formula for every knock-in of the double, partial-time and soft barriers is as follows:

        - Knock In = Black Scholes Price - Knock Out

        Where $$Delta t$$ is 1/252, 1/52 or 1/12 for daily, weekly or monthly monitoring, S is the stock price, K is the
        strike price, H is the barrier, r is the continuously compounded risk-free rate, q is the continuously
        compounded dividend yield, $$sigma$$ is the annualized volatility, T is the time to expiration in years and N is
        the cumulative standard normal distribution.

        A useful identity is in-out parity: without a rebate, a knock-in option plus its
        corresponding knock-out option (same direction and barrier) equals the price of
        the equivalent vanilla Black-Scholes option, since the underlying either does or
        does not touch the barrier. With a rebate, both legs pay it in the scenario where
        they do not exist, so the sum exceeds the vanilla price by the value of those
        rebates.

        For more information, see the following sources:

        - Reiner, E. and Rubinstein, M. (1991). "Breaking Down the Barriers." Risk, 4(8), 28-35.
        - Ikeda, M. and Kunitomo, N. (1992). "Pricing Options with Curved Boundaries." Mathematical Finance, 2(4),
          275-298.
        - Heynen, R. C. and Kat, H. M. (1994). "Partial Barrier Options." The Journal of Financial Engineering,
          3(3/4), 253-274.
        - Hart, I. and Ross, M. (1994). "Striking Continuity." Risk, 7(6), 51-56.
        - Broadie, M., Glasserman, P. and Kou, S. (1997). "A Continuity Correction for Discrete Barrier Options."
          Mathematical Finance, 7(4), 325-349.
        - Haug, E. G. (2007). "The Complete Guide to Option Pricing Formulas." 2nd edition, McGraw-Hill, section 4.17.

        Also known as: knock-in option, knock-out option, down-and-out, down-and-in,
        up-and-out, up-and-in option, double barrier option, partial barrier option, window barrier option,
        soft barrier option, discrete barrier option.

        Referenced against:
        - QuantLib, AnalyticDoubleBarrierEngine (double): https://www.quantlib.org/reference/class_quant_lib_1_1_analytic_double_barrier_engine.html
        - QuantLib, AnalyticPartialTimeBarrierOptionEngine (partial-time): https://www.quantlib.org/reference/class_quant_lib_1_1_analytic_partial_time_barrier_option_engine.html
        - QuantLib, AnalyticSoftBarrierEngine (soft; the down-and-out call and the up-and-in put): https://www.quantlib.org/reference/class_quant_lib_1_1_analytic_soft_barrier_engine.html

        Shares similar logic:
        - QuantLib, AnalyticBarrierEngine (single): https://www.quantlib.org/reference/class_quant_lib_1_1_analytic_barrier_engine.html
        - FinancePy, EquityBarrierOption (discretely watched): https://github.com/domokane/FinancePy/blob/V1.1.2/financepy/products/equity/equity_barrier_option.py#L28

        Args:
            start_date (str | None, optional): The date whose price, volatility and rates the values
            start from; a date without prices (a weekend or a holiday) uses the last trading day before it, and a
            ticker without a price on that day is left out with a warning. Defaults to None, which uses the
            last date of the historical data.
            put_option (bool, optional): Whether to calculate the put option price. Defaults to False which means
            it will calculate the call option price.
            barrier_percentage (float, optional): The barrier level as a percentage of the current stock price,
            above 0. Defaults to 0.9 which equals 90% of the current stock price. A down barrier needs a value below 1
            and an up barrier a value above 1; otherwise the barrier is already breached.
            barrier_direction (str, optional): The side of the barrier. Options are: "down" (below the stock
            price), "up" (above the stock price), "double" (barrier_percentage is then the lower and
            upper_barrier_percentage the upper barrier). Defaults to "down".
            knock_type (str, optional): The knock. Options are: "in" (knock-in), "out" (knock-out). Defaults to
            "out".
            rebate (float, optional): The fixed cash amount paid out if the option knocks out (or fails to knock
            in), for a single barrier watched over the whole life only. Defaults to 0.0.
            upper_barrier_percentage (float, optional): The upper barrier of a double barrier option as a
            percentage of the current stock price. Defaults to 1.1, 110% of the current stock price.
            barrier_window (str, optional): When the barrier is watched. Options are: "full" (the whole life),
            "start" (the first window_share of the life), "end" (the last window_share of the life). Defaults to
            "full".
            window_share (float, optional): The share of the life a "start" or "end" window covers, above 0 and at
            most 1. Defaults to 0.5.
            soft_barrier_percentage (float | None, optional): The other edge of a soft barrier band (the first is
            barrier_percentage), on the same side of the stock price. Defaults to None, a hard barrier.
            monitoring (str, optional): How often the barrier is checked. Options are: "continuous"
            (continuously), "daily" (252 times a year), "weekly" (52 times a year), "monthly" (12 times a year).
            Defaults to "continuous".
            strike_price_range (float): The percentage range to use for the strike prices, between 0 and 1. Defaults to 0.25 which equals
            25% and thus results in strike prices from 75 to 125 if the current stock price is 100.
            strike_step_size (float): The step size to use for the strike prices, above 0. Defaults to 5 which means that the
            strike prices will be 75, 80, 85, ..., 120 and 125 if the current stock price is 100.
            strike_price (float | list[float] | None, optional): The strike price or strike prices to value, each above 0,
            such as 250 or [240, 250, 260], instead of the range around the stock price (strike_price_range and
            strike_step_size are then not used). Defaults to None, which uses the range.
            expiration_time_range (int): The number of days to use for the time to expiration: the columns are the
            expirations 1 up to expiration_time_range - 1 days after the start date, so at least 2. Defaults to 30, which gives
            expirations of 1 to 29 days.
            days_to_expiration (int | list[int] | None, optional): The days to expiration to value, each a whole
            number of at least 1, such as 60 or [30, 60, 90], instead of the range of expiration_time_range (which is
            then not used). Defaults to None, which uses the range.
            risk_free_rate (float, optional): The risk free rate to use for the calculation. Defaults to None, which
            uses the Toolkit's risk-free rate on the pricing date: the 10-year Treasury yield unless the Toolkit's
            risk_free_rate parameter selects another rate, converted from its semi-annual bond-equivalent
            quote to continuous compounding. A rate passed here is used as given, as a continuously compounded rate.
            dividend_yield (float, optional): The dividend yield to use for the calculation. Defaults to None, which
            uses the dividend yield on the pricing date (the dividends of the 365 days up to it relative to its close,
            as the continuously compounded ln(1 + q)). A given value is used as a continuous yield.
            show_input_info (bool, optional): Whether to show the input information. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            standardize (bool, optional): Whether to standardize (Z-Score) the result across the
                time to expiration columns for each ticker and strike price. Defaults to False.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Barrier option values containing the tickers and strike prices as the index and the
            time to expiration as the columns.

        Raises:
            InvalidArgumentError: If barrier_percentage is not above 0 or puts the barrier at or beyond the current stock price for the
                given barrier_direction (at or below 1 for "up", at or above 1 for "down", or outside the lower and
                upper barrier for "double"), since such a barrier is breached at the start and every price would
                be the rebate (knock-out) or the vanilla price (knock-in); or when a rebate is combined with a
                double, partial-time or soft barrier, or two of those are combined, or monitoring is not one of its values.

        Notes:
        - S is the traded close on the pricing date, q the dividend yield as $$ln(1 + Dividend Yield)$$, $$sigma$$ the
          standard deviation of the daily returns over the trailing 252 trading days times $$sqrt(252)$$ and T the days
          to expiration divided by 365.
        - The barrier level is defined relative to the current stock price as a percentage, e.g. a value of 0.9
          sets the barrier at 90% of the current stock price (a sensible default for a down barrier). The lower
          barrier of a double barrier is `barrier_percentage` times S and the upper one `upper_barrier_percentage`
          times S; a start window ends at `window_share` times T and an end window starts at (1 - `window_share`)
          times T.
        - The down-and-out call is the default and the rebate defaults to 0.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["META"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-01-01",
            end_date="2025-12-31",
        )

        barrier_option = toolkit.options.get_barrier_option(
            strike_price_range=0.1, strike_step_size=10, expiration_time_range=91
        )

        barrier_option.loc["META", ["2026-01-30", "2026-03-01", "2026-03-31"]]
        ```

        Which returns:

        |   Strike Price |   2026-01-30 |   2026-03-01 |   2026-03-31 |
        |---------------:|-------------:|-------------:|-------------:|
        |            590 |      70.2113 |      70.5597 |      71.0164 |
        |            600 |      63.6597 |      65.6622 |      66.9713 |
        |            610 |      57.1768 |      60.7954 |      62.9442 |
        |            620 |      50.8683 |      56.0068 |      58.9631 |
        |            630 |      44.827  |      51.3397 |      55.0541 |
        |            640 |      39.1295 |      46.8319 |      51.2401 |
        |            650 |      33.8345 |      42.5151 |      47.5413 |
        |            660 |      28.9823 |      38.4145 |      43.9749 |
        |            670 |      24.5957 |      34.5495 |      40.5549 |
        |            680 |      20.6814 |      30.9334 |      37.2922 |
        |            690 |      17.2323 |      27.5738 |      34.1949 |
        |            700 |      14.23   |      24.4735 |      31.2686 |
        |            710 |      11.6473 |      21.6308 |      28.5162 |
        |            720 |       9.4508 |      19.0403 |      25.9385 |
        """
        check_option("barrier_direction", barrier_direction, ("down", "up", "double"))
        check_option("barrier_window", barrier_window, ("full", "start", "end"))
        check_option(
            "monitoring",
            monitoring,
            ("continuous", *path_dependent_model.MONITORING_INTERVALS),
        )
        if not barrier_percentage > 0:
            raise InvalidArgumentError(
                "barrier_percentage is the barrier as a fraction of the stock price, above 0 (0.9 for a barrier "
                f"10% below it), not {barrier_percentage!r}. Please pass a positive barrier_percentage."
            )
        variants = [
            name
            for name, chosen in (
                ("a double barrier", barrier_direction == "double"),
                ("a partial-time barrier", barrier_window != "full"),
                ("a soft barrier", soft_barrier_percentage is not None),
            )
            if chosen
        ]
        if len(variants) > 1:
            raise InvalidArgumentError(
                f"Choose one of {' and '.join(variants)}; they cannot be combined."
            )
        if variants and rebate:
            raise InvalidArgumentError(
                f"A rebate is only available for a single hard barrier, not for {variants[0]}."
            )
        if (
            barrier_direction == "double"
            and not barrier_percentage < 1 < upper_barrier_percentage
        ):
            raise InvalidArgumentError(
                f"A double barrier needs barrier_percentage below 1 and upper_barrier_percentage above 1 "
                f"(received {barrier_percentage} and {upper_barrier_percentage})."
            )
        if (
            soft_barrier_percentage is not None
            and (soft_barrier_percentage - 1) * (barrier_percentage - 1) <= 0
        ):
            raise InvalidArgumentError(
                f"Both edges of a soft barrier must lie on the same side of the current stock price "
                f"(received {barrier_percentage} and {soft_barrier_percentage})."
            )

        # The barrier is set relative to the spot, so a barrier on the wrong side of it is breached
        # before the option starts. The prices would then be a flat rebate or the vanilla price,
        # which hides a mistaken barrier_percentage or barrier_direction instead of reporting it.
        if barrier_direction == "up" and barrier_percentage <= 1:
            raise InvalidArgumentError(
                f"An up barrier must lie above the current stock price, so barrier_percentage must be above 1 "
                f"(received {barrier_percentage}). Use barrier_direction='down' for a barrier below the stock price."
            )
        if barrier_direction == "down" and barrier_percentage >= 1:
            raise InvalidArgumentError(
                f"A down barrier must lie below the current stock price, so barrier_percentage must be below 1 "
                f"(received {barrier_percentage}). Use barrier_direction='up' for a barrier above the stock price."
            )

        start_date = self._pricing_date(start_date)
        stock_price = self._prices.loc[start_date]
        volatility = self._volatility.loc[start_date]

        risk_free_rate = (
            risk_free_rate
            if risk_free_rate is not None
            else self._risk_free_rate.loc[start_date]
        )

        time_to_expiration_list = helpers.define_times_to_expiration(
            expiration_time_range, days_to_expiration
        )

        strike_prices_per_ticker = helpers.define_strike_prices(
            tickers=self._tickers,
            stock_price=stock_price,
            strike_step_size=strike_step_size,
            strike_price=strike_price,
            strike_price_range=strike_price_range,
            values_per_strike=len(time_to_expiration_list),
        )

        barrier_option: dict[str, dict[float, dict[float, float]]] = {}
        dividend_yield_value: dict[str, float] = {}

        for ticker, strike_prices in strike_prices_per_ticker.items():
            try:
                barrier_option[ticker] = {}
                dividend_yield_value[ticker] = (
                    dividend_yield
                    if dividend_yield is not None
                    else self._dividend_yield_on(ticker, start_date)
                )
                ticker_price = float(stock_price.loc[ticker])
                ticker_volatility = float(volatility.loc[ticker])
                interval = path_dependent_model.MONITORING_INTERVALS.get(
                    monitoring, 0.0
                )
                # A discretely watched barrier prices as a continuous one moved away from the stock price.
                barriers = [
                    path_dependent_model.get_discrete_monitoring_barrier(
                        ticker_price * percentage,
                        ticker_price,
                        ticker_volatility,
                        interval,
                    )
                    for percentage in (
                        barrier_percentage,
                        upper_barrier_percentage,
                        (
                            soft_barrier_percentage
                            if soft_barrier_percentage is not None
                            else barrier_percentage
                        ),
                    )
                ]
                barrier_option[ticker] = helpers.evaluate_on_grid(
                    functools.partial(
                        path_dependent_model.get_barrier_option_value,
                        stock_price=ticker_price,
                        risk_free_rate=float(risk_free_rate),
                        volatility=ticker_volatility,
                        dividend_yield=float(dividend_yield_value[ticker]),
                        put_option=put_option,
                        knock_type=knock_type,
                        barrier_direction=barrier_direction,
                        barrier=barriers[0],
                        upper_barrier=barriers[1],
                        second_barrier=(
                            barriers[2] if soft_barrier_percentage is not None else None
                        ),
                        barrier_window=barrier_window,
                        window_share=window_share,
                        rebate=rebate,
                    ),
                    strike_prices,
                    time_to_expiration_list,
                )
            except InvalidArgumentError:
                raise
            except ValueError as error:
                # One ticker the formula cannot value (such as a volatility of zero from constant
                # prices) is left out rather than emptying the result of every ticker.
                logger.warning("No barrier option value for %s: %s", ticker, error)

        barrier_option_df = helpers.create_greek_dataframe(
            greek_dictionary=barrier_option,
            start_date=start_date,
        )

        barrier_option_df = barrier_option_df.pipe(
            apply_rounding, rounding if rounding is not None else self._rounding
        )

        if standardize:
            barrier_option_df = calculate_standardization(
                dataset=barrier_option_df,
                rounding=rounding if rounding is not None else self._rounding,
                axis="columns",
            )

        if show_input_info:
            helpers.show_input_info(
                start_date=self._daily_historical.index[0],
                end_date=self._daily_historical.index[-1],
                stock_prices=stock_price,
                volatility=volatility,
                risk_free_rate=risk_free_rate,
                dividend_yield=dividend_yield_value,
            )

        return barrier_option_df

    @handle_errors
    def get_asian_option(
        self,
        start_date: str | None = None,
        put_option: bool = False,
        method: Literal[
            "geometric", "turnbull_wakeman", "curran", "monte_carlo"
        ] = "geometric",
        fixings: int | None = None,
        strike_price_range: float = 0.25,
        strike_step_size: float = 5,
        strike_price: float | list[float] | None = None,
        expiration_time_range: int = 30,
        days_to_expiration: int | list[int] | None = None,
        risk_free_rate: float | None = None,
        dividend_yield: float | None = None,
        simulations: int = 10_000,
        time_steps: int = 100,
        seed: int | None = 0,
        show_input_info: bool = False,
        rounding: int | None = None,
        standardize: bool = False,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the price of an average price Asian option: what an option on each ticker is worth whose payoff
        depends on the average stock price over its life rather than the price at expiration.

        An Asian option pays on the average A of the stock price over its life rather than on the price at expiration: a
        call pays $$max(A - K, 0)$$ and a put $$max(K - A, 0)$$, with K the strike price. Averaging makes the payoff
        harder to move by trading near expiration and lowers its variance, which typically makes an Asian option cheaper
        than the equivalent vanilla option, and it locks in an average price over a period. The average is taken
        continuously, or over n equally spaced fixings, the first a 1/n-th of the life from now and the last at
        expiration. The arithmetic average, the kind that is traded, has no known distribution when the price is
        lognormal, so its price is approximated, while the geometric average of lognormal prices is itself lognormal and
        has an exact price.

        The Geometric Average Option (Kemna and Vorst, 1990) pays on the geometric average G of the stock price. As
        the logarithm of G is normally distributed, it is a Black-Scholes option on a price with its own mean and
        variance. The geometric average never exceeds the arithmetic average, so its call is a lower bound for the
        arithmetic call and its put an upper bound for the arithmetic put, and Kemna and Vorst use it as the control
        variate for a simulation of the arithmetic option.

        The formula for the Geometric Average Option starts from the mean and the variance of the logarithm of G,
        with S the stock price, $$b = r - q$$ the cost of carry with r the continuously compounded risk free rate and q
        the continuously compounded dividend yield, $$sigma$$ the annualized volatility, T the time to expiration in years
        and n the number of fixings, $$n = Infinity$$ for a continuous average:

        - E(ln G) = ln(S) + (b - sigma^2 / 2) * T / 2 if n = Infinity
        - Var(ln G) = sigma^2 * T / 3 if n = Infinity
        - E(ln G) = ln(S) + (b - sigma^2 / 2) * T * (n + 1) / (2 * n) if n < Infinity
        - Var(ln G) = sigma^2 * T * (n + 1) * (2 * n + 1) / (6 * n^2) if n < Infinity

        The call is the Black-Scholes call on that lognormal average, discounted over T, with K the strike price and N
        the standard normal cumulative distribution function, and the put its mirror image:

        - d_1 = (E(ln G) - ln(K) + Var(ln G)) / sqrt(Var(ln G))
        - d_2 = d_1 - sqrt(Var(ln G))
        - Call = exp(-r * T) * (exp(E(ln G) + Var(ln G) / 2) * N(d_1) - K * N(d_2))
        - Put = exp(-r * T) * (K * N(-d_2) - exp(E(ln G) + Var(ln G) / 2) * N(-d_1))

        The variance of a continuous average is a third of that of the price at expiration, so the option is worth
        less than the vanilla option. It prices options on a geometric average exactly, but traded Asian options
        average arithmetically, and their call is worth more than this.

        The Turnbull-Wakeman Approximation (Turnbull and Wakeman, 1991) takes the arithmetic average A to be lognormal
        with its exact first two moments and prices it as a Black-Scholes option on that lognormal price. For a
        continuous average that starts today, Levy (1992) matches the same two moments and gives the same price.

        The formula for the Turnbull-Wakeman Approximation starts from the first two moments of the arithmetic average
        A relative to the stock price S, with $$b = r - q$$ the cost of carry with r the continuously compounded risk free
        rate and q the continuously compounded dividend yield, $$sigma$$ the annualized volatility, T the time to
        expiration in years, n the number of fixings at the times $$t_i = i * T / n$$, $$n = Infinity$$ for a continuous
        average, and Integral(0, T, f) the integral of f over t from 0 to T:

        - M_1 = (exp(b * T) - 1) / (b * T) if n = Infinity
        - M_2 = 2 / T^2 * Integral(0, T, exp(b * t) * (exp((b + sigma^2) * t) - 1) / (b + sigma^2)) if n = Infinity
        - M_1 = sum(i=1..n, exp(b * t_i)) / n if n < Infinity
        - M_2 = sum(i=1..n, sum(j=1..n, exp(b * (t_i + t_j) + sigma^2 * min(t_i, t_j)))) / n^2 if n < Infinity

        The lognormal price with those moments has the forward price $$F_A$$ and the total variance v:

        - F_A = S * M_1
        - v = ln(M_2 / M_1^2)

        The call is the Black-Scholes call on that price, with K the strike price and N the standard normal cumulative
        distribution function, and the put follows from put-call parity of the average:

        - d_1 = (ln(F_A / K) + v / 2) / sqrt(v)
        - d_2 = d_1 - sqrt(v)
        - Call = exp(-r * T) * (F_A * N(d_1) - K * N(d_2))
        - Put = Call - exp(-r * T) * (F_A - K)

        It is fast and close at low volatilities and short maturities, but loses accuracy as both grow, as the
        distribution of the arithmetic average moves further from a lognormal one (off by up to 0.8 on a stock price
        of 100 at 60% volatility over two years).

        Set the Turnbull-Wakeman value against the simulated value of the arithmetic average when the two differ much,
        since the gap then measures the error of the lognormal assumption.

        The Curran Approximation (Curran, 1994) conditions on the geometric average G. On the paths where G ends above
        the strike, the arithmetic average does too (A >= G >= K), so that part of the price is exact; only the paths
        where G ends below the strike are approximated.

        The formula for the Curran Approximation starts from the mean $$mu_i$$ and the variance $$sigma_i^2$$ of the log
        price at each fixing $$t_i = i * T / n$$, and the mean $$mu_G$$ and the variance $$sigma_G^2$$ of the log of the
        geometric average, with S the stock price, $$b = r - q$$ the cost of carry with r the continuously compounded risk
        free rate and q the continuously compounded dividend yield, $$sigma$$ the annualized volatility, T the time to
        expiration in years and n the number of fixings:

        - mu_i = ln(S) + (b - sigma^2 / 2) * t_i
        - sigma_i^2 = sigma^2 * t_i
        - mu_G = sum(i=1..n, mu_i) / n
        - sigma_G^2 = sigma^2 * sum(i=1..n, sum(j=1..n, min(t_i, t_j))) / n^2

        The covariance $$sigma_{i,G}$$ of each log price with the log of the geometric average sets the price the
        arithmetic average is expected to reach given G, and $$K_hat$$ is the value of G at which that conditional
        expectation equals the strike price K:

        - sigma_{i,G} = sigma^2 * sum(j=1..n, min(t_i, t_j)) / n
        - K_hat = 2 * K - sum(i=1..n, exp(mu_i + sigma_{i,G} / sigma_G^2 * (ln(K) - mu_G) +
          (sigma_i^2 - sigma_{i,G}^2 / sigma_G^2) / 2)) / n

        The call adds up the expected value of each fixing on the paths where G ends above $$K_hat$$, less the strike,
        with N the standard normal cumulative distribution function, and the put follows from put-call parity of the
        average A:

        - Call = exp(-r * T) * (sum(i=1..n, exp(mu_i + sigma_i^2 / 2) * N((mu_G - ln(K_hat)) / sigma_G +
          sigma_{i,G} / sigma_G)) / n - K * N((mu_G - ln(K_hat)) / sigma_G))
        - Put = Call - exp(-r * T) * (E(A) - K)

        For a continuous average the sums become integrals over the time to expiration. It lies within 0.05 of a
        simulation with 200,000 paths on a stock price of 100 at volatilities up to 60% and maturities up to two
        years, and within 0.002 at 15% volatility.

        Compare the Curran value with the Monte Carlo value for the same inputs, and read a gap within the Monte Carlo
        standard error as no difference, since Curran itself carries no error bar.

        The Monte Carlo Simulation prices the arithmetic Asian option by simulating paths of the stock price, averaging
        each path arithmetically and discounting the mean payoff. It corrects the simulation error with the Geometric
        Average Option as control variate (Kemna and Vorst, 1990): its simulated and exact prices differ by an error that
        is closely correlated with that of the arithmetic option.

        The formula for the Monte Carlo Simulation moves the stock price S from one fixing to the next over steps of
        length $$Delta t$$, with $$b = r - q$$ the cost of carry with r the continuously compounded risk free rate and q
        the continuously compounded dividend yield, $$sigma$$ the annualized volatility and Z a standard normal draw:

        - S(t_i) = S(t_{i-1}) * exp((b - sigma^2 / 2) * Delta t + sigma * sqrt(Delta t) * Z)

        Each path gives the discounted payoff Y of the arithmetic average A and X of the geometric average G, with K
        the strike price and T the time to expiration in years:

        - Y = exp(-r * T) * max(A - K, 0)
        - X = exp(-r * T) * max(G - K, 0)

        The price is the mean of Y corrected by the error of the mean of X against the exact price of the Geometric
        Average Option, scaled by the coefficient beta of a regression of Y on X across the paths:

        - beta = cov(Y, X) / var(X)
        - Call = mean(Y) - beta * (mean(X) - Geometric Call)

        The put is priced the same way with the put payoffs. The control variate makes the price about 50 to 100 times
        more precise than a plain simulation with the same paths; the remaining standard error falls with the square
        root of the number of paths.

        Averaging lowers the variance of the payoff, so the arithmetic Asian call is worth less than the vanilla call
        with the same strike and expiry, and the difference is the discount the average gives the buyer.

        Read a small difference between two Monte Carlo runs as noise until a second seed confirms it, since the
        estimate carries a standard error.

        For more information, see the following sources:

        - Geometric Average Option, Monte Carlo Simulation: Kemna, A.G.Z. and Vorst, A.C.F. (1990). "A Pricing Method
        for Options Based on Average Asset Values." Journal of Banking and Finance, 14(1), 113-129.
        - Turnbull-Wakeman Approximation: Turnbull, S.M. and Wakeman, L.M. (1991). "A Quick Algorithm for Pricing
        European Average Options." Journal of Financial and Quantitative Analysis, 26(3), 377-389.
        - Turnbull-Wakeman Approximation: Levy, E. (1992). "Pricing European Average Rate Currency Options." Journal
        of International Money and Finance, 11(5), 474-491.
        - Curran Approximation: Curran, M. (1994). "Valuing Asian and Portfolio Options by Conditioning on the
        Geometric Mean Price." Management Science, 40(12), 1705-1711.
        - Geometric Average Option, Turnbull-Wakeman Approximation, Curran Approximation: Haug, E.G. (2007). "The
        Complete Guide to Option Pricing Formulas." 2nd edition, McGraw-Hill, section 4.20.

        Also known as:
        - Geometric Average Option: geometric Asian option, Kemna-Vorst, geometric average rate option
        - Turnbull-Wakeman Approximation: arithmetic Asian option, Levy approximation, average rate option
        - Curran Approximation: Curran's approximation, arithmetic average price option
        - Monte Carlo Simulation: Monte Carlo Asian option, control variate, average price option

        Referenced against:
        - QuantLib, AnalyticDiscreteGeometricAveragePriceAsianEngine (Geometric Average Option, fixings): https://www.quantlib.org/reference/class_quant_lib_1_1_analytic_discrete_geometric_average_price_asian_engine.html
        - QuantLib, TurnbullWakemanAsianEngine (Turnbull-Wakeman Approximation): https://www.quantlib.org/reference/class_quant_lib_1_1_turnbull_wakeman_asian_engine.html
        - QuantLib, ContinuousArithmeticAsianLevyEngine (Turnbull-Wakeman Approximation, continuous): https://www.quantlib.org/reference/class_quant_lib_1_1_continuous_arithmetic_asian_levy_engine.html
        - QuantLib, MCDiscreteArithmeticAPEngine (Curran Approximation, Monte Carlo Simulation): https://www.quantlib.org/reference/class_quant_lib_1_1_m_c_discrete_arithmetic_a_p_engine.html

        Shares similar logic:
        - QuantLib, AnalyticContinuousGeometricAveragePriceAsianEngine (Geometric Average Option, continuous): https://www.quantlib.org/reference/class_quant_lib_1_1_analytic_continuous_geometric_average_price_asian_engine.html
        - FinancePy, EquityAsianOption.value_geometric (Geometric Average Option): https://github.com/domokane/FinancePy/blob/V1.1.2/financepy/products/equity/equity_asian_option.py#L180
        - FinancePy, EquityAsianOption.value_turnbull_wakeman (Turnbull-Wakeman Approximation): https://github.com/domokane/FinancePy/blob/V1.1.2/financepy/products/equity/equity_asian_option.py#L332
        - FinancePy, EquityAsianOption.value_curran (Curran Approximation): https://github.com/domokane/FinancePy/blob/V1.1.2/financepy/products/equity/equity_asian_option.py#L256

        Args:
            start_date (str | None, optional): The date whose price, volatility and rates the values
            start from; a date without prices (a weekend or a holiday) uses the last trading day before it, and a
            ticker without a price on that day is left out with a warning. Defaults to None, which uses the
            last date of the historical data.
            put_option (bool, optional): Whether to calculate the put option price. Defaults to False which means
            it will calculate the call option price.
            method (str, optional): The pricing method. Options are: "geometric" (Geometric Average Option),
            "turnbull_wakeman" (Turnbull-Wakeman Approximation, arithmetic average), "curran" (Curran
            Approximation, arithmetic average), "monte_carlo" (Monte Carlo Simulation, arithmetic average). Defaults
            to "geometric".
            fixings (int | None, optional): The number of equally spaced fixings of the average, at least 1, the last on the
            expiration date. Defaults to None, which averages continuously.
            strike_price_range (float): The percentage range to use for the strike prices, between 0 and 1. Defaults to 0.25 which equals
            25% and thus results in strike prices from 75 to 125 if the current stock price is 100.
            strike_step_size (float): The step size to use for the strike prices, above 0. Defaults to 5 which means that the
            strike prices will be 75, 80, 85, ..., 120 and 125 if the current stock price is 100.
            strike_price (float | list[float] | None, optional): The strike price or strike prices to value, each above 0,
            such as 250 or [240, 250, 260], instead of the range around the stock price (strike_price_range and
            strike_step_size are then not used). Defaults to None, which uses the range.
            expiration_time_range (int): The number of days to use for the time to expiration: the columns are the
            expirations 1 up to expiration_time_range - 1 days after the start date, so at least 2. Defaults to 30, which gives
            expirations of 1 to 29 days.
            days_to_expiration (int | list[int] | None, optional): The days to expiration to value, each a whole
            number of at least 1, such as 60 or [30, 60, 90], instead of the range of expiration_time_range (which is
            then not used). Defaults to None, which uses the range.
            risk_free_rate (float, optional): The risk free rate to use for the calculation. Defaults to None, which
            uses the Toolkit's risk-free rate on the pricing date: the 10-year Treasury yield unless the Toolkit's
            risk_free_rate parameter selects another rate, converted from its semi-annual bond-equivalent
            quote to continuous compounding. A rate passed here is used as given, as a continuously compounded rate.
            dividend_yield (float, optional): The dividend yield to use for the calculation. Defaults to None, which
            uses the dividend yield on the pricing date (the dividends of the 365 days up to it relative to its close,
            as the continuously compounded ln(1 + q)). A given value is used as a continuous yield.
            simulations (int, optional): The number of simulated paths of the Monte Carlo method, at least 1. Defaults
            to 10,000.
            time_steps (int, optional): The fixings that approximate a continuous average with the Monte Carlo method,
            at least 1 (fixings, when given, take their place). Defaults to 100.
            seed (int | None, optional): The seed of the random number generator of the Monte Carlo method, which
            makes the results reproducible; None draws new paths on every call. Defaults to 0.
            show_input_info (bool, optional): Whether to show the input information. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            standardize (bool, optional): Whether to standardize (Z-Score) the result across the
                time to expiration columns for each ticker and strike price. Defaults to False.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Asian option values containing the tickers and strike prices as the index and the time to
            expiration as the columns.

        Raises:
            InvalidArgumentError: If method is not one of the methods or fixings, simulations or time_steps is not a whole
            number of at least 1.

        Notes:
        - S is the stock price (the traded close on the pricing date), r the Toolkit's risk free rate converted to
        continuous compounding, q the dividend yield as $$ln(1 + Dividend Yield)$$, $$sigma$$ the standard deviation of
        the daily returns over the trailing 252 trading days times $$sqrt(252)$$ and T the days to expiration divided by
        365.
        - The Monte Carlo Simulation simulates n fixings, or `time_steps` fixings for a continuous average, so it
        approximates a continuous average by discrete fixings. cov and var are sample estimates (with $$n - 1$$ in the
        denominator).
        - The Monte Carlo prices are reproducible with a seed, and all strike prices of an expiry are priced on the
        same paths. Its standard error is around 0.1% of the price with the defaults.
        - The Geometric Average Option and the Monte Carlo Simulation price the put directly; the Turnbull-Wakeman and
        Curran Approximations price it from the call by put-call parity of the average.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["XOM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-01-01",
            end_date="2025-12-31",
        )

        asian_option = toolkit.options.get_asian_option(
            method="curran", fixings=21, strike_price_range=0.1, strike_step_size=2, expiration_time_range=91
        )

        asian_option.loc["XOM", ["2026-01-30", "2026-03-01", "2026-03-31"]]
        ```

        Which returns:

        |   Strike Price |   2026-01-30 |   2026-03-01 |   2026-03-31 |
        |---------------:|-------------:|-------------:|-------------:|
        |            108 |      12.3465 |      12.4086 |      12.5336 |
        |            110 |      10.3676 |      10.5055 |      10.7123 |
        |            112 |       8.4205 |       8.678  |       8.9842 |
        |            114 |       6.5487 |       6.9662 |       7.3786 |
        |            116 |       4.8214 |       5.4133 |       5.9236 |
        |            118 |       3.3215 |       4.0579 |       4.6412 |
        |            120 |       2.1184 |       2.9257 |       3.5445 |
        |            122 |       1.2399 |       2.0242 |       2.6359 |
        |            124 |       0.6617 |       1.3417 |       1.9077 |
        |            126 |       0.3207 |       0.8511 |       1.3431 |
        |            128 |       0.1408 |       0.5164 |       0.9198 |
        |            130 |       0.056  |       0.2997 |       0.6128 |
        |            132 |       0.0202 |       0.1665 |       0.3973 |
        |            134 |       0.0066 |       0.0885 |       0.2507 |
        """
        methods = ("geometric", "turnbull_wakeman", "curran", "monte_carlo")
        check_option("method", method, methods)
        validate_window("simulations", simulations)
        validate_window("time_steps", time_steps)
        validate_window("fixings", fixings)

        start_date = self._pricing_date(start_date)
        stock_price = self._prices.loc[start_date]
        volatility = self._volatility.loc[start_date]

        risk_free_rate = (
            risk_free_rate
            if risk_free_rate is not None
            else self._risk_free_rate.loc[start_date]
        )

        time_to_expiration_list = helpers.define_times_to_expiration(
            expiration_time_range, days_to_expiration
        )

        strike_prices_per_ticker = helpers.define_strike_prices(
            tickers=self._tickers,
            stock_price=stock_price,
            strike_step_size=strike_step_size,
            strike_price=strike_price,
            strike_price_range=strike_price_range,
            # A Monte Carlo value evaluates every path with its control variate per strike:
            # about 1 millisecond a value at 10,000 paths, so it counts as a value per 500
            # paths.
            values_per_strike=len(time_to_expiration_list)
            * (-(-simulations // 500) if method == "monte_carlo" else 1),
        )

        asian_option: dict[str, dict[float, dict[float, float]]] = {}
        dividend_yield_value: dict[str, float] = {}

        for ticker, strike_prices in strike_prices_per_ticker.items():
            asian_option[ticker] = {strike_price: {} for strike_price in strike_prices}
            dividend_yield_value[ticker] = (
                dividend_yield
                if dividend_yield is not None
                else self._dividend_yield_on(ticker, start_date)
            )
            inputs = {
                "stock_price": float(stock_price.loc[ticker]),
                "risk_free_rate": float(risk_free_rate),
                "volatility": float(volatility.loc[ticker]),
                "dividend_yield": float(dividend_yield_value[ticker]),
                "put_option": put_option,
            }

            if method == "geometric":
                # Every strike price and time to expiration in one call on arrays.
                asian_option[ticker] = helpers.evaluate_on_grid(
                    lambda strike_price, time_to_expiration, inputs=inputs: (
                        exotics_model.get_asian_option(
                            **inputs,
                            strike_price=strike_price,
                            time_to_expiration=time_to_expiration,
                        )
                        if fixings is None
                        else path_dependent_model.get_geometric_asian_option(
                            **inputs,
                            strike_price=strike_price,
                            time_to_expiration=time_to_expiration,
                            fixings=fixings,
                        )
                    ),
                    strike_prices,
                    time_to_expiration_list,
                )
                continue

            for time_to_expiration in time_to_expiration_list:
                if method == "monte_carlo":
                    # Every strike is priced on the same simulated paths of an expiry.
                    prices, _ = path_dependent_model.get_monte_carlo_asian_options(
                        **inputs,
                        strike_prices=np.asarray(strike_prices, dtype=float),
                        time_to_expiration=time_to_expiration,
                        fixings=fixings if fixings is not None else time_steps,
                        simulations=simulations,
                        seed=seed,
                    )
                    for strike, price in zip(strike_prices, prices, strict=True):
                        asian_option[ticker][strike][time_to_expiration] = float(price)
                    continue

                # The moments (Turnbull-Wakeman) and the conditioning on the geometric
                # average (Curran) of an expiration are shared by all its strikes.
                values = {
                    "turnbull_wakeman": path_dependent_model.get_turnbull_wakeman,
                    "curran": path_dependent_model.get_curran,
                }[method](
                    **inputs,
                    strike_price=np.asarray(strike_prices, dtype=float),
                    time_to_expiration=time_to_expiration,
                    fixings=fixings,
                )
                for strike, value in zip(strike_prices, values, strict=True):
                    asian_option[ticker][strike][time_to_expiration] = float(value)

        asian_option_df = helpers.create_greek_dataframe(
            greek_dictionary=asian_option,
            start_date=start_date,
        )

        asian_option_df = asian_option_df.pipe(
            apply_rounding, rounding if rounding is not None else self._rounding
        )

        if standardize:
            asian_option_df = calculate_standardization(
                dataset=asian_option_df,
                rounding=rounding if rounding is not None else self._rounding,
                axis="columns",
            )

        if show_input_info:
            helpers.show_input_info(
                start_date=self._daily_historical.index[0],
                end_date=self._daily_historical.index[-1],
                stock_prices=stock_price,
                volatility=volatility,
                risk_free_rate=risk_free_rate,
                dividend_yield=dividend_yield_value,
            )

        return asian_option_df

    @handle_errors
    def get_lookback_option(
        self,
        start_date: str | None = None,
        put_option: bool = False,
        strike_type: str = "fixed",
        lookback_period: float = 1.0,
        strike_price_range: float = 0.25,
        strike_step_size: float = 5,
        strike_price: float | list[float] | None = None,
        expiration_time_range: int = 30,
        days_to_expiration: int | list[int] | None = None,
        risk_free_rate: float | None = None,
        dividend_yield: float | None = None,
        show_input_info: bool = False,
        rounding: int | None = None,
        standardize: bool = False,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the closed-form price of a lookback option: what an option on each ticker is worth whose payoff
        depends on the highest or lowest stock price over its life.

        A lookback option pays on the best price the stock reached over the option's life, so its holder looks back at
        expiration and buys at the lowest or sells at the highest price. That removes the risk of timing the market
        badly, which makes a lookback option more expensive than the vanilla option. The formulas are those of Conze
        and Viswanathan (1991) for a fixed strike, Goldman, Sosin and Gatto (1979) for a floating strike and Heynen
        and Kat (1994) for a partial-time lookback.

        The three kinds of lookback options are the following:

        - Fixed strike: the call pays $$max(S_max - K, 0)$$ and the put $$max(K - S_min, 0)$$, the
          best price reached against the strike.
        - Floating strike: the call pays $$S(T) - S_min$$, buying at the lowest price, and the
          put $$S_max - S(T)$$, selling at the highest. It has no strike, so the result has a row per ticker.
        - Partial-time (a lookback period below 1): the extreme is only watched during part of the life, the
          first part for a floating strike and the last part for a fixed strike, which makes
          the option cheaper.

        The options start on the pricing date, so the highest and lowest price so far are the stock price.

        The formula for the term x and the Correction that every case shares is as follows:

        - x = (ln(S / E) + (b + sigma^2 / 2) * T) / (sigma * sqrt(T))
        - Correction(s) = s * sigma^2 / (2 * b) * (exp(b * T) * N(s * x) - (S / E)^(-2 * b / sigma^2) *
          N(s * (x - 2 * b * sqrt(T) / sigma)))

        The formula for the fixed strike call is as follows:

        - E = max(S, K)
        - Fixed Call = exp(-r * T) * (E - K) + S * exp((b - r) * T) * N(x) - E * exp(-r * T) * N(x - sigma * sqrt(T)) +
          S * exp(-r * T) * Correction(1)

        The formula for the fixed strike put is as follows:

        - E = min(S, K)
        - Fixed Put = exp(-r * T) * (K - E) - S * exp((b - r) * T) * N(-x) + E * exp(-r * T) * N(-x + sigma * sqrt(T)) +
          S * exp(-r * T) * Correction(-1)

        The formula for the floating strike call is as follows:

        - E = S
        - Floating Call = S * exp((b - r) * T) * N(x) - E * exp(-r * T) * N(x - sigma * sqrt(T)) +
          S * exp(-r * T) * Correction(-1)

        The formula for the floating strike put is as follows:

        - E = S
        - Floating Put = E * exp(-r * T) * N(-x + sigma * sqrt(T)) - S * exp((b - r) * T) * N(-x) +
          S * exp(-r * T) * Correction(1)

        A partial fixed strike lookback is watched only over the last part of the life, from $$t_1$$ on, and is the fixed
        strike price above over $$T - t_1$$ at the stock price $$S(t_1)$$, in closed form with the bivariate normal
        distribution.

        The formula for the partial fixed strike lookback is as follows:

        - Partial Fixed = exp(-r * t_1) * E(Fixed(S(t_1), T - t_1))

        A partial floating strike lookback is watched only over the first part of the life, up to $$t_1$$. Its call takes
        c, the Black-Scholes call on a unit stock price, at the strike $$exp(-X)$$, with $$X = ln(S(t_1) / S_min(t_1))$$,
        which is distributed as the running maximum of a Brownian motion with drift b + σ² / 2 (time reversal); the
        expectation is integrated over its density.

        The formula for the partial floating strike call is as follows:

        - Partial Floating Call = S * exp((b - r) * t_1) * E(c(exp(-X), T - t_1))

        Where S is the stock price, E the extreme so far, K is the strike price, r is the continuously compounded
        risk-free rate, q is the continuously compounded dividend yield, $$b = r - q$$ is the cost of carry, $$sigma$$ is
        the annualized volatility, T is the time to expiration in years, $$t_1$$ the time at which the watched part of a
        partial lookback starts or ends, E() in the partial lookbacks is the risk-neutral expectation and N is the
        cumulative standard normal distribution. Where b = 0 the formulas are taken at b = ±0.00001 and averaged, which
        equals their limit to within O(b²).

        The gap between a lookback value and a vanilla option with the same strike and expiry is what the holder gains
        by settling on the best price of the path rather than the price at expiration. A floating strike value has no
        strike and is a difference in the stock's own units, so compare it with the stock price rather than a strike.

        For more information, see the following sources:

        - Goldman, M. B., Sosin, H. B. and Gatto, M. A. (1979). "Path Dependent Options: Buy at the Low, Sell at the
          High." The Journal of Finance, 34(5), 1111-1127.
        - Conze, A. and Viswanathan (1991). "Path Dependent Options: The Case of Lookback Options." The Journal of
          Finance, 46(5), 1893-1907.
        - Heynen, R. C. and Kat, H. M. (1994). "Selective Memory." Risk, 7(11), 73-76.
        - Haug, E. G. (2007). "The Complete Guide to Option Pricing Formulas." 2nd edition, McGraw-Hill, section 4.15.

        Also known as: lookback option, fixed strike lookback, floating strike lookback, partial lookback, hindsight
        option, no-regret option.

        Referenced against:
        - QuantLib, AnalyticContinuousFixedLookbackEngine (fixed strike): https://www.quantlib.org/reference/class_quant_lib_1_1_analytic_continuous_fixed_lookback_engine.html
        - QuantLib, AnalyticContinuousFloatingLookbackEngine (floating strike): https://www.quantlib.org/reference/class_quant_lib_1_1_analytic_continuous_floating_lookback_engine.html
        - QuantLib, AnalyticContinuousPartialFixedLookbackEngine (partial fixed strike): https://www.quantlib.org/reference/class_quant_lib_1_1_analytic_continuous_partial_fixed_lookback_engine.html
        - QuantLib, AnalyticContinuousPartialFloatingLookbackEngine (partial floating strike): https://www.quantlib.org/reference/class_quant_lib_1_1_analytic_continuous_partial_floating_lookback_engine.html

        Args:
            start_date (str | None, optional): The date whose price, volatility and rates the values
            start from; a date without prices (a weekend or a holiday) uses the last trading day before it, and a
            ticker without a price on that day is left out with a warning. Defaults to None, which uses the
            last date of the historical data.
            put_option (bool, optional): Whether to calculate the put option price. Defaults to False which means
            it will calculate the call option price.
            strike_type (str, optional): The strike. Options are: "fixed" (fixed strike), "floating" (floating
            strike). Defaults to "fixed".
            lookback_period (float, optional): The share of the life over which the extreme is watched, above 0 and
            at most 1: the start of the life for a floating strike and the end for a fixed strike. Defaults to 1,
            the whole life.
            strike_price_range (float): The percentage range to use for the strike prices, between 0 and 1. Defaults to 0.25 which equals
            25% and thus results in strike prices from 75 to 125 if the current stock price is 100. Not used for a
            floating strike.
            strike_step_size (float): The step size to use for the strike prices, above 0. Defaults to 5 which means that the
            strike prices will be 75, 80, 85, ..., 120 and 125 if the current stock price is 100. Not used for a
            floating strike.
            strike_price (float | list[float] | None, optional): The strike price or strike prices to value, each above 0,
            such as 250 or [240, 250, 260], instead of the range around the stock price (strike_price_range and
            strike_step_size are then not used). Defaults to None, which uses the range.
            expiration_time_range (int): The number of days to use for the time to expiration: the columns are the
            expirations 1 up to expiration_time_range - 1 days after the start date, so at least 2. Defaults to 30, which gives
            expirations of 1 to 29 days.
            days_to_expiration (int | list[int] | None, optional): The days to expiration to value, each a whole
            number of at least 1, such as 60 or [30, 60, 90], instead of the range of expiration_time_range (which is
            then not used). Defaults to None, which uses the range.
            risk_free_rate (float, optional): The risk free rate to use for the calculation. Defaults to None, which
            uses the Toolkit's risk-free rate on the pricing date: the 10-year Treasury yield unless the Toolkit's
            risk_free_rate parameter selects another rate, converted from its semi-annual bond-equivalent
            quote to continuous compounding. A rate passed here is used as given, as a continuously compounded rate.
            dividend_yield (float, optional): The dividend yield to use for the calculation. Defaults to None, which
            uses the dividend yield on the pricing date (the dividends of the 365 days up to it relative to its close,
            as the continuously compounded ln(1 + q)). A given value is used as a continuous yield.
            show_input_info (bool, optional): Whether to show the input information. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            standardize (bool, optional): Whether to standardize (Z-Score) the result across the
                time to expiration columns for each ticker (and strike price). Defaults to False.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Lookback option values containing the tickers and strike prices (only the tickers for a
            floating strike) as the index and the time to expiration as the columns.

        Raises:
            InvalidArgumentError: If strike_type is not "fixed" or "floating" or lookback_period is not above 0 and at most 1.

        Notes:
        - S is the traded close on the pricing date, q the dividend yield as $$ln(1 + Dividend Yield)$$, $$sigma$$ the
          standard deviation of the daily returns over the trailing 252 trading days times $$sqrt(252)$$ and T the days
          to expiration divided by 365.
        - A fixed strike call pays $$max(S_max - K, 0)$$ and put $$max(K - S_min, 0)$$; a floating strike call pays
          $$S(T) - S_min$$ and put $$S_max - S(T)$$. A floating strike option has no strike, so the result has a row per
          ticker.
        - A partial lookback has a lookback period below 1: a fixed strike one is watched from
          $$t_1 = (1 - `lookback_period`) * T$$ and a floating strike one up to $$t_1 = `lookback_period` * T$$.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["NVDA"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-01-01",
            end_date="2025-12-31",
        )

        lookback_option = toolkit.options.get_lookback_option(
            strike_price_range=0.1, strike_step_size=5, expiration_time_range=91
        )

        lookback_option.loc["NVDA", ["2026-01-30", "2026-03-01", "2026-03-31"]]
        ```

        Which returns:

        |   Strike Price |   2026-01-30 |   2026-03-01 |   2026-03-31 |
        |---------------:|-------------:|-------------:|-------------:|
        |            165 |      43.8427 |      53.7637 |      61.6312 |
        |            170 |      38.8596 |      48.7974 |      56.6817 |
        |            175 |      33.8765 |      43.8312 |      51.7322 |
        |            180 |      28.8934 |      38.8649 |      46.7827 |
        |            185 |      23.9103 |      33.8986 |      41.8332 |
        |            190 |      19.1196 |      29.0713 |      36.9989 |
        |            195 |      15.0553 |      24.7714 |      32.6025 |
        |            200 |      11.6939 |      20.9915 |      28.6406 |
        |            205 |       8.9622 |      17.694  |      25.0864 |
        |            210 |       6.7797 |      14.8381 |      21.9116 |
        """
        check_option("strike_type", strike_type, ("fixed", "floating"))
        if not 0 < lookback_period <= 1:
            raise InvalidArgumentError(
                f"lookback_period must be above 0 and at most 1, received {lookback_period!r}."
            )

        start_date = self._pricing_date(start_date)
        stock_price = self._prices.loc[start_date]
        volatility = self._volatility.loc[start_date]

        risk_free_rate = (
            risk_free_rate
            if risk_free_rate is not None
            else self._risk_free_rate.loc[start_date]
        )

        time_to_expiration_list = helpers.define_times_to_expiration(
            expiration_time_range, days_to_expiration
        )

        strike_prices_per_ticker = helpers.define_strike_prices(
            tickers=self._tickers,
            stock_price=stock_price,
            strike_step_size=strike_step_size,
            strike_price=strike_price,
            strike_price_range=strike_price_range,
            values_per_strike=len(time_to_expiration_list),
        )

        lookback_option: dict[str, dict[float, dict[float, float]]] = {}
        dividend_yield_value: dict[str, float] = {}

        for ticker, strike_prices in strike_prices_per_ticker.items():
            try:
                dividend_yield_value[ticker] = (
                    dividend_yield
                    if dividend_yield is not None
                    else self._dividend_yield_on(ticker, start_date)
                )
                inputs = {
                    "stock_price": float(stock_price.loc[ticker]),
                    "risk_free_rate": float(risk_free_rate),
                    "volatility": float(volatility.loc[ticker]),
                    "dividend_yield": float(dividend_yield_value[ticker]),
                    "put_option": put_option,
                    "strike_type": strike_type,
                    "lookback_period": float(lookback_period),
                }

                # A floating strike has no strike price, so it is priced once per expiration.
                lookback_option[ticker] = helpers.evaluate_on_grid(
                    lambda strike, time, inputs=inputs: path_dependent_model.get_lookback_option(
                        **inputs, strike_price=strike, time_to_expiration=time
                    ),
                    (
                        strike_prices
                        if strike_type == "fixed"
                        else [inputs["stock_price"]]
                    ),
                    time_to_expiration_list,
                )
            except InvalidArgumentError:
                raise
            except ValueError as error:
                # One ticker the formula cannot value (such as a volatility of zero from constant
                # prices) is left out rather than emptying the result of every ticker.
                logger.warning("No lookback option value for %s: %s", ticker, error)

        if strike_type == "fixed":
            lookback_option_df = helpers.create_greek_dataframe(
                greek_dictionary=lookback_option,
                start_date=start_date,
            )
        else:
            lookback_option_df = helpers.create_expiration_dataframe(
                value_dictionary={
                    ticker: next(iter(values.values()))
                    for ticker, values in lookback_option.items()
                },
                start_date=start_date,
            )

        lookback_option_df = lookback_option_df.pipe(
            apply_rounding, rounding if rounding is not None else self._rounding
        )

        if standardize:
            lookback_option_df = calculate_standardization(
                dataset=lookback_option_df,
                rounding=rounding if rounding is not None else self._rounding,
                axis="columns",
            )

        if show_input_info:
            helpers.show_input_info(
                start_date=self._daily_historical.index[0],
                end_date=self._daily_historical.index[-1],
                stock_prices=stock_price,
                volatility=volatility,
                risk_free_rate=risk_free_rate,
                dividend_yield=dividend_yield_value,
            )

        return lookback_option_df

    @handle_errors
    def get_touch_option(
        self,
        start_date: str | None = None,
        option_type: str = "one-touch",
        barrier_percentage: float = 0.9,
        upper_barrier_percentage: float = 1.1,
        payment: str = "expiration",
        cash_payout: float = 1.0,
        monitoring: str = "continuous",
        expiration_time_range: int = 30,
        days_to_expiration: int | list[int] | None = None,
        risk_free_rate: float | None = None,
        dividend_yield: float | None = None,
        show_input_info: bool = False,
        rounding: int | None = None,
        standardize: bool = False,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the closed-form price of a one-touch, no-touch, double one-touch or double no-touch option: what a
        binary option on whether the stock price of each ticker touches a barrier before expiration is worth.

        A touch option is a binary option on whether the stock price touches a barrier before expiration. It pays a
        fixed cash amount, either when the barrier is touched or when it is not, which makes it a direct bet on how
        far the price will travel rather than where it ends. The formulas are those of Reiner and Rubinstein (1991)
        for a single barrier and Hui (1996) for two barriers.

        The four kinds of touch options are the following:

        - One-touch: pays the cash payout once the barrier is touched, at that moment or at expiration.
        - No-touch: pays the cash payout at expiration when the barrier is never touched.
        - Double one-touch: pays at expiration when either the lower or the upper barrier is touched.
        - Double no-touch: pays at expiration when the stock price stays between the two barriers.

        A barrier below the stock price is touched when the price falls to it, one above when the price rises to it.
        The price of a one-touch paid at expiration is the discounted risk-neutral probability of touching the
        barrier, so with a cash payout of 1 and the discounting removed it reads as that probability.

        The formula for the single barrier is as follows:

        - P_Touch = N(eta * (h - nu * T) / (sigma * sqrt(T))) + (H / S)^(2 * mu) *
          N(eta * (h + nu * T) / (sigma * sqrt(T)))
        - One Touch at Expiration = `cash_payout` * exp(-r * T) * P_Touch
        - One Touch at Hit = `cash_payout` * ((H / S)^(mu + lambda) * N(eta * z) + (H / S)^(mu - lambda) *
          N(eta * z - 2 * eta * lambda * sigma * sqrt(T)))
        - z = h / (sigma * sqrt(T)) + lambda * sigma * sqrt(T)
        - No Touch = `cash_payout` * exp(-r * T) * (1 - P_Touch)

        Where S is the stock price, H is the barrier, $$h = ln(H / S)$$, r is the continuously compounded risk-free
        rate, q is the continuously compounded dividend yield, ν = r - q - σ² / 2, μ = ν / σ², λ = √(μ² + 2r / σ²), η = 1
        for a barrier below and -1 for one above the stock price, $$sigma$$ is the annualized volatility, T is the time
        to expiration in years, N is the cumulative standard normal distribution and the cash payout is the amount
        paid. $$P_Touch$$ is the probability of touching the barrier.

        A discretely watched barrier moves away from the stock price (Broadie, Glasserman and Kou, 1997).

        The formula for discrete monitoring is as follows:

        - H_Discrete = H * exp(0.5826 * sigma * sqrt(Delta t)) if H > S
        - H_Discrete = H * exp(-0.5826 * sigma * sqrt(Delta t)) if H < S

        Where $$Delta t$$ is 1/252, 1/52 or 1/12 for daily, weekly or monthly monitoring.

        The Double Barrier Touch Option prices the double one-touch and the double no-touch from the probability that
        the stock price stays between the lower and the upper barrier until expiration.

        The formula for the Double Barrier Touch Option is as follows:

        - P_Stay = sum(n=-Infinity..Infinity, exp(2 * n * Z * nu / sigma^2) *
          (N((u - 2 * n * Z - nu * T) / (sigma * sqrt(T))) - N((l - 2 * n * Z - nu * T) / (sigma * sqrt(T)))) -
          exp(2 * nu * (l - n * Z) / sigma^2) * (N((u - 2 * l + 2 * n * Z - nu * T) / (sigma * sqrt(T))) -
          N((-l + 2 * n * Z - nu * T) / (sigma * sqrt(T)))))
        - Double No Touch = `cash_payout` * exp(-r * T) * P_Stay
        - Double One Touch = `cash_payout` * exp(-r * T) * (1 - P_Stay)

        Where $$l = ln(L / S)$$ and $$u = ln(U / S)$$ with L and U the lower and upper barrier, $$Z = u - l$$ and the
        other symbols are those of the single barrier. $$P_Stay$$ is the probability of staying between the barriers
        from the method of images, summed until its terms are below machine precision; Hui (1996) writes the same
        probability as a sine series.

        A touch value is the cash payout weighted by the probability that the barrier is reached, so a one-touch paid at
        expiration near the discounted payout means the barrier is almost sure to be touched, and near zero means it
        rarely is. The no-touch is the complement of the one-touch at expiration, so the two add up to the discounted
        payout. A one-touch paid when the barrier is hit is worth more than the same payout at expiration, since it
        arrives earlier.

        The double value is the probability that the stock stays between the two barriers, applied to the discounted
        payout: the double no-touch is that probability times the payout, and the double one-touch is the rest. A wider
        band raises the probability of staying inside, and a barrier close to the stock price leaves little room, so the
        value falls as either barrier moves towards the price.

        For more information, see the following sources:

        - Reiner, E. and Rubinstein, M. (1991). "Unscrambling the Binary Code." Risk, 4(9), 75-83.
        - Double Barrier Touch Option: Hui, C. H. (1996). "One-Touch Double Barrier Binary Option Values." Applied
          Financial Economics, 6(4), 343-346.
        - Broadie, M., Glasserman, P. and Kou, S. (1997). "A Continuity Correction for Discrete Barrier Options."
          Mathematical Finance, 7(4), 325-349.
        - Haug, E. G. (2007). "The Complete Guide to Option Pricing Formulas." 2nd edition, McGraw-Hill, section 4.19.

        Also known as: one-touch option, no-touch option, double one-touch, double no-touch, American digital option,
        barrier binary option.

        Referenced against:
        - QuantLib, AnalyticDigitalAmericanEngine (one-touch): https://www.quantlib.org/reference/class_quant_lib_1_1_analytic_digital_american_engine.html
        - QuantLib, AnalyticBinaryBarrierEngine (no-touch): https://www.quantlib.org/reference/class_quant_lib_1_1_analytic_binary_barrier_engine.html
        - QuantLib, AnalyticDoubleBarrierBinaryEngine (double one-touch, double no-touch): https://www.quantlib.org/reference/class_quant_lib_1_1_analytic_double_barrier_binary_engine.html

        Args:
            start_date (str | None, optional): The date whose price, volatility and rates the values
            start from; a date without prices (a weekend or a holiday) uses the last trading day before it, and a
            ticker without a price on that day is left out with a warning. Defaults to None, which uses the
            last date of the historical data.
            option_type (str, optional): The kind of touch option. Options are: "one-touch" (one-touch),
            "no-touch" (no-touch), "double-one-touch" (double one-touch), "double-no-touch" (double no-touch).
            Defaults to "one-touch".
            barrier_percentage (float, optional): The barrier (the lower barrier of a double touch option) as a
            percentage of the current stock price, above 0. Defaults to 0.9, 90% of the current stock price.
            upper_barrier_percentage (float, optional): The upper barrier of a double touch option as a percentage of
            the current stock price. Defaults to 1.1, 110% of the current stock price.
            payment (str, optional): When a one-touch option pays. Options are: "expiration" (at expiration),
            "hit" (when the barrier is touched). The other touch options pay at expiration. Defaults to
            "expiration".
            cash_payout (float, optional): The cash amount paid. Defaults to 1.0.
            monitoring (str, optional): How often the barrier is checked. Options are: "continuous"
            (continuously), "daily" (252 times a year), "weekly" (52 times a year), "monthly" (12 times a year).
            Defaults to "continuous".
            expiration_time_range (int): The number of days to use for the time to expiration: the columns are the
            expirations 1 up to expiration_time_range - 1 days after the start date, so at least 2. Defaults to 30, which gives
            expirations of 1 to 29 days.
            days_to_expiration (int | list[int] | None, optional): The days to expiration to value, each a whole
            number of at least 1, such as 60 or [30, 60, 90], instead of the range of expiration_time_range (which is
            then not used). Defaults to None, which uses the range.
            risk_free_rate (float, optional): The risk free rate to use for the calculation. Defaults to None, which
            uses the Toolkit's risk-free rate on the pricing date: the 10-year Treasury yield unless the Toolkit's
            risk_free_rate parameter selects another rate, converted from its semi-annual bond-equivalent
            quote to continuous compounding. A rate passed here is used as given, as a continuously compounded rate.
            dividend_yield (float, optional): The dividend yield to use for the calculation. Defaults to None, which
            uses the dividend yield on the pricing date (the dividends of the 365 days up to it relative to its close,
            as the continuously compounded ln(1 + q)). A given value is used as a continuous yield.
            show_input_info (bool, optional): Whether to show the input information. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            standardize (bool, optional): Whether to standardize (Z-Score) the result across the
                time to expiration columns for each ticker. Defaults to False.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Touch option values containing the tickers as the index and the time to expiration as the
            columns.

        Raises:
            InvalidArgumentError: If option_type, payment or monitoring is not one of its values, a touch option other
                than the one-touch is asked to pay at the hit, barrier_percentage is not above 0, the barrier is at the
                current stock price or a double touch option's barriers do not lie on either side of it.

        Notes:
        - S is the traded close on the pricing date, q the dividend yield as $$ln(1 + Dividend Yield)$$, $$sigma$$ the
          standard deviation of the daily returns over the trailing 252 trading days times $$sqrt(252)$$ and T the days
          to expiration divided by 365.
        - The barrier is `barrier_percentage` times the stock price, and the upper barrier of a double touch option
          `upper_barrier_percentage` times it: `barrier_percentage` below 1 sets a barrier below the stock price, above
          1 one above it. The payment argument sets whether a one-touch pays at the hit or at expiration.
        - The cash payout defaults to 1.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["TSLA", "KO"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-01-01",
            end_date="2025-12-31",
        )

        touch_option = toolkit.options.get_touch_option(
            option_type="double-no-touch", barrier_percentage=0.9, upper_barrier_percentage=1.1,
            expiration_time_range=91,
        )

        touch_option[["2026-01-07", "2026-01-30", "2026-03-01", "2026-03-31"]]
        ```

        Which returns:

        | Ticker   |   2026-01-07 |   2026-01-30 |   2026-03-01 |   2026-03-31 |
        |:---------|-------------:|-------------:|-------------:|-------------:|
        | TSLA     |       0.4951 |       0.0223 |       0.0004 |       0      |
        | KO       |       0.9991 |       0.9028 |       0.6768 |       0.4958 |
        """
        option_types = ("one-touch", "no-touch", "double-one-touch", "double-no-touch")
        check_option("option_type", option_type, option_types)
        check_option("payment", payment, ("expiration", "hit"))
        if payment == "hit" and option_type != "one-touch":
            raise InvalidArgumentError(
                f"Only a one-touch option pays at the hit; a {option_type} option pays at expiration."
            )
        check_option(
            "monitoring",
            monitoring,
            ("continuous", *path_dependent_model.MONITORING_INTERVALS),
        )
        if not barrier_percentage > 0:
            raise InvalidArgumentError(
                "barrier_percentage is the barrier as a fraction of the stock price, above 0 (0.9 for a barrier "
                f"10% below it), not {barrier_percentage!r}. Please pass a positive barrier_percentage."
            )
        double = option_type.startswith("double")
        if double and not barrier_percentage < 1 < upper_barrier_percentage:
            raise InvalidArgumentError(
                f"A double touch option needs barrier_percentage below 1 and upper_barrier_percentage above 1 "
                f"(received {barrier_percentage} and {upper_barrier_percentage})."
            )
        if not double and barrier_percentage == 1:
            raise InvalidArgumentError(
                "The barrier is at the current stock price, so it is touched already; use a barrier_percentage "
                "below 1 for a barrier below the stock price or above 1 for one above it."
            )

        start_date = self._pricing_date(start_date)
        stock_price = self._prices.loc[start_date]
        volatility = self._volatility.loc[start_date]

        risk_free_rate = (
            risk_free_rate
            if risk_free_rate is not None
            else self._risk_free_rate.loc[start_date]
        )

        time_to_expiration_list = helpers.define_times_to_expiration(
            expiration_time_range, days_to_expiration
        )
        interval = path_dependent_model.MONITORING_INTERVALS.get(monitoring, 0.0)

        touch_option: dict[str, dict[float, float]] = {}
        dividend_yield_value: dict[str, float] = {}

        for ticker in self._tickers:
            try:
                # A ticker without a price on the date is left out, as on the strike price grids.
                if pd.isna(stock_price.get(ticker)):
                    logger.warning(
                        "%s has no price on %s, so it is left out of the option values.",
                        ticker,
                        stock_price.name,
                    )
                    continue
                dividend_yield_value[ticker] = (
                    dividend_yield
                    if dividend_yield is not None
                    else self._dividend_yield_on(ticker, start_date)
                )
                ticker_price = float(stock_price.loc[ticker])
                ticker_volatility = float(volatility.loc[ticker])
                lower_barrier, upper_barrier = (
                    path_dependent_model.get_discrete_monitoring_barrier(
                        ticker_price * percentage,
                        ticker_price,
                        ticker_volatility,
                        interval,
                    )
                    for percentage in (barrier_percentage, upper_barrier_percentage)
                )
                inputs = {
                    "stock_price": ticker_price,
                    "risk_free_rate": float(risk_free_rate),
                    "volatility": ticker_volatility,
                    "dividend_yield": float(dividend_yield_value[ticker]),
                    "option_type": option_type,
                    "cash_payout": float(cash_payout),
                }

                touch_option[ticker] = {
                    time_to_expiration: (
                        path_dependent_model.get_double_touch_option(
                            **inputs,
                            lower_barrier=lower_barrier,
                            upper_barrier=upper_barrier,
                            time_to_expiration=time_to_expiration,
                        )
                        if double
                        else path_dependent_model.get_touch_option(
                            **inputs,
                            barrier=lower_barrier,
                            time_to_expiration=time_to_expiration,
                            payment=payment,
                        )
                    )
                    for time_to_expiration in time_to_expiration_list
                }
            except InvalidArgumentError:
                raise
            except ValueError as error:
                # One ticker the formula cannot value (such as a volatility of zero from constant
                # prices) is left out rather than emptying the result of every ticker.
                logger.warning("No touch option value for %s: %s", ticker, error)

        touch_option_df = helpers.create_expiration_dataframe(
            value_dictionary=touch_option,
            start_date=start_date,
        )

        touch_option_df = touch_option_df.pipe(
            apply_rounding, rounding if rounding is not None else self._rounding
        )

        if standardize:
            touch_option_df = calculate_standardization(
                dataset=touch_option_df,
                rounding=rounding if rounding is not None else self._rounding,
                axis="columns",
            )

        if show_input_info:
            helpers.show_input_info(
                start_date=self._daily_historical.index[0],
                end_date=self._daily_historical.index[-1],
                stock_prices=stock_price,
                volatility=volatility,
                risk_free_rate=risk_free_rate,
                dividend_yield=dividend_yield_value,
            )

        return touch_option_df

    @handle_errors
    def get_autocallable_note(
        self,
        start_date: str | None = None,
        years_to_maturity: float = 3.0,
        observation_frequency: Literal[
            "monthly", "quarterly", "semi-annual", "annual"
        ] = "quarterly",
        autocall_barrier: float | list[float | None] | None = 1.0,
        coupon_barrier: float = 0.7,
        protection_barrier: float = 0.6,
        memory: bool = True,
        monitoring: Literal[
            "expiration", "continuous", "daily", "weekly", "monthly"
        ] = "expiration",
        coupon_rate: float | None = None,
        issue_price: float = 1.0,
        credit_spread: float = 0.0,
        volatility: float | None = None,
        risk_free_rate: float | None = None,
        dividend_yield: float | None = None,
        output: Literal["summary", "schedule"] = "summary",
        show_input_info: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the fair coupon and the value of an autocallable note on each ticker, with the probability that it
        is redeemed early and that it ends in a loss. Without an autocall barrier it is a barrier reverse convertible.

        An autocallable note is a structured product that banks sell to private investors. It pays a high coupon as
        long as the stock does not fall too far, and repays the nominal early once the stock is back at its starting
        price. In return the holder takes the loss of the stock when it ends below the protection barrier. The high
        coupon is the price of that risk: the holder has in effect sold a put option on the stock. The method shows
        what that risk is worth, so that the coupon a bank offers can be compared with the fair one.

        The note is observed on N equally spaced dates, on each of which the following happens:

        - The coupon is paid when the stock is at or above the coupon barrier. With a memory coupon, those missed before
          are paid as well.
        - The note is redeemed at its nominal when the stock is at or above the autocall barrier.
        - At maturity a note that is still outstanding repays its nominal, unless the stock crossed the protection
          barrier. Then it repays the stock price relative to the starting price, up to the nominal.

        The usual notes are settings of these terms:

        - Phoenix note: a coupon barrier below the autocall barrier (the default).
        - Snowball or Athena note: `coupon_barrier` equal to `autocall_barrier` with memory, so the coupons of all
          periods are paid when the note is redeemed.
        - Barrier reverse convertible: `autocall_barrier=None` and `coupon_barrier=0`, which pays every coupon.
        - Step-down autocall barrier: a list with one barrier per observation date, None on a date without early
          redemption.

        The formula is as follows:

        - Annuity = tau * sum(i=1..N, D_i * Expected Coupons_i)
        - Redemption = sum(i=1..N, D_i * Redemption Probability_i) - D_N * Expected Loss
        - Value = Coupon Rate * Annuity + Redemption
        - Fair Coupon = (Issue Price - Redemption) / Annuity
        - D_i = exp(-(r + s) * i * tau)
        - Expected Coupons_i = E(O_i * C_i * (1 + M_i))
        - Redemption Probability_i = E(O_i * H_i)
        - Expected Loss = E(O_N * (1 - H_N) * B * max(1 - S_N / S_0, 0))

        Where $$tau$$ is the years between two observation dates, r the risk-free rate and s the credit spread of the
        issuer. $$O_i$$ is 1 while the note is outstanding before date i, $$C_i$$ and $$H_i$$ are 1 when the stock price $$S_i$$
        is at or above the coupon barrier and the autocall barrier of that date, $$M_i$$ is the number of coupons missed
        since the last one paid (0 without memory), B is 1 when the protection barrier was crossed and $$S_0$$ is the
        starting price. On the last date every note that is still outstanding is redeemed, so the last Redemption
        Probability is $$E(O_N)$$.

        These probabilities follow from the density of the lognormal stock price over the paths on which the note is
        still outstanding, which is integrated from one observation date to the next (Andricopoulos et al., 2003). A
        protection barrier that is watched continuously is crossed between two dates with the probability of a Brownian
        bridge, and one that is watched daily, weekly or monthly is moved away from the stock price (Broadie, Glasserman
        and Kou, 1997).

        A coupon on offer below the Fair Coupon means the note is worth less than its issue price: the difference
        between 1 and the Value at that `coupon_rate` is the margin of the seller. The Early Redemption Probability is
        often high, so the Expected Life is much shorter than the maturity. The Loss Probability and Expected Loss are
        risk-neutral, as they belong to the price: the probability in the real world is lower when the stock is
        expected to return more than the risk-free rate.

        For more information, see the following sources:

        - Deng, G., Mallett, J. and McCann, C. (2011). "Modeling Autocallable Structured Products." Journal of
          Derivatives & Hedge Funds, 17(4), 326-340.
        - Guillaume, T. (2015). "Autocallable Structured Products." Journal of Derivatives, 22(3), 73-94.
        - Andricopoulos, A.D., Widdicks, M., Duck, P.W. and Newton, D.P. (2003). "Universal Option Valuation Using
          Quadrature Methods." Journal of Financial Economics, 67(3), 447-471.
        - Broadie, M., Glasserman, P. and Kou, S. (1997). "A Continuity Correction for Discrete Barrier Options."
          Mathematical Finance, 7(4), 325-349.

        Also known as: autocall, auto-callable, phoenix note, Athena note, snowball, express certificate, kick-out plan,
        barrier reverse convertible, equity-linked note, structured note.

        Args:
            start_date (str | None, optional): The issue date, whose price, volatility and rates the values start from; a
            date without prices (a weekend or a holiday) uses the last trading day before it, and a ticker without a
            price on that day is left out with a warning. Defaults to None, which uses the last date of the historical
            data.
            years_to_maturity (float, optional): The years to maturity, a whole number of observation periods and at most
            30. Defaults to 3.
            observation_frequency (str, optional): How often the note is observed and can pay a coupon. Options are:
            "monthly" (12 times a year), "quarterly" (4 times a year), "semi-annual" (twice a year), "annual" (once a
            year). Defaults to "quarterly".
            autocall_barrier (float | list[float | None] | None, optional): The autocall barrier as a fraction of the
            starting price, or a list with one per observation date. None is a date (or a note) without early
            redemption. Defaults to 1.0.
            coupon_barrier (float, optional): The coupon barrier as a fraction of the starting price. 0 pays every
            coupon. Defaults to 0.7.
            protection_barrier (float, optional): The protection barrier as a fraction of the starting price, at most 1.
            0 protects the full nominal. Defaults to 0.6.
            memory (bool, optional): Whether a coupon also pays those missed before it. Defaults to True.
            monitoring (str, optional): When the protection barrier is watched. Options are: "expiration" (at maturity
            only), "continuous" (continuously), "daily" (252 times a year), "weekly" (52 times a year), "monthly" (12
            times a year). Defaults to "expiration".
            coupon_rate (float | None, optional): The coupon on offer per year, 0.08 for 8%. Defaults to None, which
            uses the fair coupon, so that the Value is the issue price.
            issue_price (float, optional): The value the fair coupon has to give per unit of nominal. 0.98 leaves 2% for
            the costs and margin of the seller. Defaults to 1.0.
            credit_spread (float, optional): The credit spread of the issuer per year, continuously compounded, which
            its payments are discounted with on top of the risk-free rate. Defaults to 0.0.
            volatility (float | None, optional): The annualized volatility to use for every ticker, such as an implied
            volatility. Defaults to None, which uses the volatility of the daily returns of the year up to the start
            date.
            risk_free_rate (float, optional): The risk free rate to use for the calculation. Defaults to None, which
            uses the Toolkit's risk-free rate on the pricing date: the 10-year Treasury yield unless the Toolkit's
            risk_free_rate parameter selects another rate, converted from its semi-annual bond-equivalent
            quote to continuous compounding. A rate passed here is used as given, as a continuously compounded rate.
            dividend_yield (float, optional): The dividend yield to use for the calculation. Defaults to None, which
            uses the dividend yield on the pricing date (the dividends of the 365 days up to it relative to its close,
            as the continuously compounded ln(1 + q)). A given value is used as a continuous yield.
            output (str, optional): The result. Options are: "summary" (the coupon, value and probabilities per ticker),
            "schedule" (the probabilities per observation date). Defaults to "summary".
            show_input_info (bool, optional): Whether to show the input information. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per ticker the Fair Coupon (per year), the Value (per unit of nominal), the Early Redemption
            Probability, the Loss Probability, the Expected Loss and the Expected Life (in years). With
            output="schedule", the Redemption Probability, the Coupon Probability and the Expected Coupons per ticker and
            observation date.

        Raises:
            InvalidArgumentError: If observation_frequency, monitoring or output is not one of its values, the maturity is
                not a whole number of observation periods or longer than 30 years, a barrier is negative, the protection
                barrier is above 1 or the number of autocall barriers is not that of the observation dates.

        Notes:
        - One volatility is used for every price and date. Options with a strike near the protection barrier usually
          trade at a higher implied volatility, so with the volatility of the stock itself the loss and the fair coupon
          tend to be too low. Pass the implied volatility of that strike as `volatility` to see by how much.
        - The nominal, coupons and barriers belong to a note on one stock. Many notes are written on the worst of several
          stocks, which pay a higher coupon as the risk of a loss is larger.
        - The number of days to an observation date is 365 times the years, and the schedule names the nearest calendar
          day, which can fall on a weekend.
        - The Redemption Probabilities of the schedule add up to 1, as every note that is still outstanding is redeemed
          on the last date, at a loss or not.
        - In a Toolkit with a portfolio, its row is a note on the portfolio as a whole, as with the other options.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["TSLA", "KO"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2024-01-01",
            end_date="2025-12-31",
        )

        toolkit.options.get_autocallable_note(protection_barrier=0.6, coupon_barrier=0.7)
        ```

        Which returns:

        | Ticker   |   Fair Coupon |   Value |   Early Redemption Probability |   Loss Probability |   Expected Loss |   Expected Life |
        |:---------|--------------:|--------:|-------------------------------:|-------------------:|----------------:|----------------:|
        | TSLA     |        0.3095 |       1 |                         0.7472 |             0.2183 |          0.1626 |          1.1703 |
        | KO       |        0.0598 |       1 |                         0.8269 |             0.0308 |          0.0146 |          0.9793 |
        """
        check_option(
            "observation_frequency", observation_frequency, OBSERVATIONS_PER_YEAR
        )
        check_option("output", output, ("summary", "schedule"))
        check_option(
            "monitoring",
            monitoring,
            (
                "expiration",
                "continuous",
                *path_dependent_model.MONITORING_INTERVALS,
            ),
        )
        periods = years_to_maturity * OBSERVATIONS_PER_YEAR[observation_frequency]
        observations = round(periods) if np.isfinite(periods) else 0
        if (
            observations < 1
            or abs(periods - observations) > 1e-9  # noqa: PLR2004
            or years_to_maturity > MAX_NOTE_YEARS
        ):
            raise InvalidArgumentError(
                f"years_to_maturity must be a whole number of {observation_frequency} periods and at most "
                f"{MAX_NOTE_YEARS} years, not {years_to_maturity}."
            )
        for name, value in (
            ("coupon_barrier", coupon_barrier),
            ("protection_barrier", protection_barrier),
        ):
            if not value >= 0:
                raise InvalidArgumentError(
                    f"{name} is a fraction of the starting price, 0 or above, not {value!r}."
                )
        for name, value in (("volatility", volatility), ("issue_price", issue_price)):
            if value is not None and not value > 0:
                raise InvalidArgumentError(f"{name} must be above 0, not {value!r}.")

        start_date = self._pricing_date(start_date)
        stock_price = self._prices.loc[start_date]
        volatilities = (
            self._volatility.loc[start_date]
            if volatility is None
            else pd.Series(float(volatility), index=stock_price.index)
        )
        risk_free_rate = (
            risk_free_rate
            if risk_free_rate is not None
            else self._risk_free_rate.loc[start_date]
        )
        terms = {
            "risk_free_rate": float(risk_free_rate),
            "time_to_expiration": observations
            / OBSERVATIONS_PER_YEAR[observation_frequency],
            "observations": observations,
            "autocall_barrier": autocall_barrier,
            "coupon_barrier": coupon_barrier,
            "memory": memory,
            "monitoring": "expiration" if monitoring == "expiration" else "continuous",
        }

        notes: dict[str, pd.Series | pd.DataFrame] = {}
        dividend_yield_value: dict[str, float] = {}

        for ticker in self._tickers:
            try:
                # A ticker without a price on the date is left out, as on the strike price grids.
                if pd.isna(stock_price.get(ticker)):
                    logger.warning(
                        "%s has no price on %s, so it is left out of the note values.",
                        ticker,
                        stock_price.name,
                    )
                    continue
                dividend_yield_value[ticker] = (
                    dividend_yield
                    if dividend_yield is not None
                    else self._dividend_yield_on(ticker, start_date)
                )
                ticker_volatility = float(volatilities.loc[ticker])
                # The barriers are fractions of the starting price, so that price can be 1.
                inputs = {
                    **terms,
                    "stock_price": 1.0,
                    "volatility": ticker_volatility,
                    "dividend_yield": float(dividend_yield_value[ticker]),
                    "protection_barrier": path_dependent_model.get_discrete_monitoring_barrier(
                        float(protection_barrier),
                        1.0,
                        ticker_volatility,
                        path_dependent_model.MONITORING_INTERVALS.get(monitoring, 0.0),
                    ),
                }

                if output == "summary":
                    notes[ticker] = pd.Series(
                        structured_model.get_autocallable_note(
                            **inputs,
                            coupon_rate=coupon_rate,
                            issue_price=issue_price,
                            credit_spread=credit_spread,
                        )
                    )
                else:
                    schedule, _, _ = structured_model.get_autocallable_schedule(
                        **inputs
                    )
                    schedule.index = pd.PeriodIndex(
                        [start_date + round(365 * years) for years in schedule.index],
                        name="Observation Date",
                    )
                    notes[ticker] = schedule
            except InvalidArgumentError:
                raise
            except ValueError as error:
                # One ticker that can't be valued (such as a volatility of zero from constant
                # prices) is left out rather than emptying the result of every ticker.
                logger.warning("No autocallable note value for %s: %s", ticker, error)

        if show_input_info:
            helpers.show_input_info(
                start_date=self._daily_historical.index[0],
                end_date=self._daily_historical.index[-1],
                stock_prices=stock_price,
                volatility=volatilities,
                risk_free_rate=risk_free_rate,
                dividend_yield=dividend_yield_value,
            )

        if not notes:
            return pd.DataFrame()

        result = (
            pd.DataFrame(notes).T.rename_axis("Ticker")
            if output == "summary"
            else pd.concat(notes, names=["Ticker"])
        )

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_chooser_option(
        self,
        start_date: str | None = None,
        choice_period: float = 0.5,
        strike_price_range: float = 0.25,
        strike_step_size: float = 5,
        strike_price: float | list[float] | None = None,
        expiration_time_range: int = 30,
        days_to_expiration: int | list[int] | None = None,
        risk_free_rate: float | None = None,
        dividend_yield: float | None = None,
        show_input_info: bool = False,
        rounding: int | None = None,
        standardize: bool = False,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the closed-form price of a simple chooser option: what the right to decide at the choice time
        whether the option on each ticker becomes a European call or a European put is worth, with the formula of
        Rubinstein (1991).

        A chooser option gives its holder the right to decide at a later choice time whether it becomes a European
        call or a European put. The call and the put share the strike price and expiration, so the chooser is worth at
        least as much as either and at most as much as the straddle of both: it suits an investor who expects a large
        move but not its direction.

        The choice is made after a share of the life, the choice period: at a choice period of 0 the chooser is the
        larger of the call and the put today, at 1 a straddle. By put-call parity at the choice time t the chooser is
        a call on (K, T) plus a put on (K * e^(-(r - q)(T - t)), t), scaled by $$e^(-q(T - t))$$.

        The formula for the chooser option is as follows:

        - t = `choice_period` * T
        - d = (ln(S / K) + (r - q + sigma^2 / 2) * T) / (sigma * sqrt(T))
        - y = (ln(S / K) + (r - q) * T + sigma^2 * t / 2) / (sigma * sqrt(t))
        - Chooser = S * exp(-q * T) * N(d) - K * exp(-r * T) * N(d - sigma * sqrt(T)) - S * exp(-q * T) * N(-y) +
          K * exp(-r * T) * N(-y + sigma * sqrt(t))

        Where t is the choice time, the choice period times T, S is the stock price, K is the strike price, r is the
        continuously compounded risk-free rate, q is the continuously compounded dividend yield, $$sigma$$ is the
        annualized volatility, T is the time to expiration in years and N is the cumulative standard normal
        distribution.

        The chooser value is bounded below by the bigger of the call and the put and above by their sum, both with the
        same strike and expiry. A choice time of 0 gives the larger of the two, and a choice time at expiry gives the
        straddle, which is their sum. A later choice is worth more, since the holder chooses with more of the path
        known, and the excess over the bigger price is the value of waiting to choose.

        For more information, see the following sources:

        - Rubinstein, M. (1991). "Options for the Undecided." Risk, 4(4), 43.
        - Haug, E. G. (2007). "The Complete Guide to Option Pricing Formulas." 2nd edition, McGraw-Hill, section 4.10.

        Also known as: chooser option, as-you-like-it option, pay now choose later option.

        Referenced against:
        - QuantLib, AnalyticSimpleChooserEngine: https://www.quantlib.org/reference/class_quant_lib_1_1_analytic_simple_chooser_engine.html

        Shares similar logic:
        - FinancePy, EquityChooserOption: https://github.com/domokane/FinancePy/blob/V1.1.2/financepy/products/equity/equity_chooser_option.py#L67

        Args:
            start_date (str | None, optional): The date whose price, volatility and rates the values
            start from; a date without prices (a weekend or a holiday) uses the last trading day before it, and a
            ticker without a price on that day is left out with a warning. Defaults to None, which uses the
            last date of the historical data.
            choice_period (float, optional): The share of the life after which the holder chooses between the call
            and the put, at least 0 and at most 1. Defaults to 0.5, halfway.
            strike_price_range (float): The percentage range to use for the strike prices, between 0 and 1. Defaults to 0.25 which equals
            25% and thus results in strike prices from 75 to 125 if the current stock price is 100.
            strike_step_size (float): The step size to use for the strike prices, above 0. Defaults to 5 which means that the
            strike prices will be 75, 80, 85, ..., 120 and 125 if the current stock price is 100.
            strike_price (float | list[float] | None, optional): The strike price or strike prices to value, each above 0,
            such as 250 or [240, 250, 260], instead of the range around the stock price (strike_price_range and
            strike_step_size are then not used). Defaults to None, which uses the range.
            expiration_time_range (int): The number of days to use for the time to expiration: the columns are the
            expirations 1 up to expiration_time_range - 1 days after the start date, so at least 2. Defaults to 30, which gives
            expirations of 1 to 29 days.
            days_to_expiration (int | list[int] | None, optional): The days to expiration to value, each a whole
            number of at least 1, such as 60 or [30, 60, 90], instead of the range of expiration_time_range (which is
            then not used). Defaults to None, which uses the range.
            risk_free_rate (float, optional): The risk free rate to use for the calculation. Defaults to None, which
            uses the Toolkit's risk-free rate on the pricing date: the 10-year Treasury yield unless the Toolkit's
            risk_free_rate parameter selects another rate, converted from its semi-annual bond-equivalent
            quote to continuous compounding. A rate passed here is used as given, as a continuously compounded rate.
            dividend_yield (float, optional): The dividend yield to use for the calculation. Defaults to None, which
            uses the dividend yield on the pricing date (the dividends of the 365 days up to it relative to its close,
            as the continuously compounded ln(1 + q)). A given value is used as a continuous yield.
            show_input_info (bool, optional): Whether to show the input information. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            standardize (bool, optional): Whether to standardize (Z-Score) the result across the
                time to expiration columns for each ticker and strike price. Defaults to False.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Chooser option values containing the tickers and strike prices as the index and the time
            to expiration as the columns.

        Raises:
            InvalidArgumentError: If choice_period is not at least 0 and at most 1.

        Notes:
        - S is the traded close on the pricing date, q the dividend yield as $$ln(1 + Dividend Yield)$$, $$sigma$$ the
          standard deviation of the daily returns over the trailing 252 trading days times $$sqrt(252)$$ and T the days
          to expiration divided by 365.
        - A complex chooser, which chooses between a call and a put with their own strike and expiration, is priced
          by the model function `financetoolkit.options.pricing.compound_model.get_chooser_option` with
          `put_strike_price` and `put_time_to_expiration`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["NVDA"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-01-01",
            end_date="2025-12-31",
        )

        chooser_option = toolkit.options.get_chooser_option(
            strike_price_range=0.1, strike_step_size=5, expiration_time_range=91
        )

        chooser_option.loc["NVDA", ["2026-01-30", "2026-03-01", "2026-03-31"]]
        ```

        Which returns:

        |   Strike Price |   2026-01-30 |   2026-03-01 |   2026-03-31 |
        |---------------:|-------------:|-------------:|-------------:|
        |            165 |      25.515  |      30.5881 |      35.0495 |
        |            170 |      22.4621 |      28.3685 |      33.27   |
        |            175 |      20.1357 |      26.7519 |      32.0089 |
        |            180 |      18.6412 |      25.7699 |      31.2783 |
        |            185 |      18.0413 |      25.4352 |      31.0788 |
        |            190 |      18.3475 |      25.7412 |      31.4009 |
        |            195 |      19.5216 |      26.6638 |      32.226  |
        |            200 |      21.485  |      28.1649 |      33.5281 |
        |            205 |      24.1331 |      30.1962 |      35.2753 |
        |            210 |      27.3507 |      32.7032 |      37.4324 |
        """
        if not 0 <= choice_period <= 1:
            raise InvalidArgumentError(
                f"choice_period must be at least 0 and at most 1, received {choice_period!r}."
            )

        start_date = self._pricing_date(start_date)
        stock_price = self._prices.loc[start_date]
        volatility = self._volatility.loc[start_date]

        risk_free_rate = (
            risk_free_rate
            if risk_free_rate is not None
            else self._risk_free_rate.loc[start_date]
        )

        time_to_expiration_list = helpers.define_times_to_expiration(
            expiration_time_range, days_to_expiration
        )

        strike_prices_per_ticker = helpers.define_strike_prices(
            tickers=self._tickers,
            stock_price=stock_price,
            strike_step_size=strike_step_size,
            strike_price=strike_price,
            strike_price_range=strike_price_range,
            values_per_strike=len(time_to_expiration_list),
        )

        chooser_option: dict[str, dict[float, dict[float, float]]] = {}
        dividend_yield_value: dict[str, float] = {}

        for ticker, strike_prices in strike_prices_per_ticker.items():
            try:
                dividend_yield_value[ticker] = (
                    dividend_yield
                    if dividend_yield is not None
                    else self._dividend_yield_on(ticker, start_date)
                )
                inputs = {
                    "stock_price": float(stock_price.loc[ticker]),
                    "risk_free_rate": float(risk_free_rate),
                    "volatility": float(volatility.loc[ticker]),
                    "dividend_yield": float(dividend_yield_value[ticker]),
                }

                # Every strike price and time to expiration in one call on arrays.
                chooser_option[ticker] = helpers.evaluate_on_grid(
                    lambda strike_price, time_to_expiration, inputs=inputs: compound_model.get_chooser_option(
                        **inputs,
                        strike_price=strike_price,
                        time_to_expiration=time_to_expiration,
                        choice_time=choice_period * time_to_expiration,
                    ),
                    strike_prices,
                    time_to_expiration_list,
                )
            except InvalidArgumentError:
                raise
            except ValueError as error:
                # One ticker the formula cannot value (such as a volatility of zero from constant
                # prices) is left out rather than emptying the result of every ticker.
                logger.warning("No chooser option value for %s: %s", ticker, error)

        chooser_option_df = helpers.create_greek_dataframe(
            greek_dictionary=chooser_option,
            start_date=start_date,
        )

        chooser_option_df = chooser_option_df.pipe(
            apply_rounding, rounding if rounding is not None else self._rounding
        )

        if standardize:
            chooser_option_df = calculate_standardization(
                dataset=chooser_option_df,
                rounding=rounding if rounding is not None else self._rounding,
                axis="columns",
            )

        if show_input_info:
            helpers.show_input_info(
                start_date=self._daily_historical.index[0],
                end_date=self._daily_historical.index[-1],
                stock_prices=stock_price,
                volatility=volatility,
                risk_free_rate=risk_free_rate,
                dividend_yield=dividend_yield_value,
            )

        return chooser_option_df

    @handle_errors
    def get_forward_start_option(
        self,
        start_date: str | None = None,
        put_option: bool = False,
        start_period: float = 0.5,
        moneyness: float = 1.0,
        periods: int = 1,
        performance: bool = False,
        expiration_time_range: int = 30,
        days_to_expiration: int | list[int] | None = None,
        risk_free_rate: float | None = None,
        dividend_yield: float | None = None,
        show_input_info: bool = False,
        rounding: int | None = None,
        standardize: bool = False,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the closed-form price of a forward-start option: what a European option on each ticker is worth
        whose strike is set later at a share of the stock price then, with the formula of Rubinstein (1990), or of a
        cliquet (ratchet) option, a series of them, or of their performance versions.

        A forward-start option is a European option whose strike is not known today: it is set later, at the start of
        the option, to a share of the stock price then, the moneyness. A series of forward-start options, each
        starting when the previous one ends, forms a cliquet or
        ratchet option, which locks in the gains of every period.

        The three kinds are the following:

        - Forward-start (one period): a European option whose strike is set after the start period of the life to
          moneyness times the stock price then, paying max(S(T) - α * S(t1), 0) for a call.
        - Cliquet (more than one period): the time from the start to expiration is split into equal periods, and each
          period is a forward-start option whose strike is reset to moneyness times the stock price at its start and
          whose payoff is paid at its end. With a start period of 0 the first period starts today.
        - Performance: each period pays the return S(t(i+1)) / S(ti) beyond the moneyness
          instead, max(S(t(i+1)) / S(ti) - α, 0) for a call, a decimal per unit of notional.

        The formula for the forward-start option is as follows:

        - t_i = t_1 + (i - 1) * (T - t_1) / m
        - t_{m+1} = T
        - Forward Start = sum(i=1..m, S * exp(-q * t_i) * BS(1, alpha, t_{i+1} - t_i))
        - Performance = sum(i=1..m, exp(-r * t_i) * BS(1, alpha, t_{i+1} - t_i))
        - BS(1, alpha, tau) = exp(-q * tau) * N(d_1) - alpha * exp(-r * tau) * N(d_1 - sigma * sqrt(tau))
        - BS(1, alpha, tau) = alpha * exp(-r * tau) * N(-d_1 + sigma * sqrt(tau)) - exp(-q * tau) * N(-d_1)
        - d_1 = (ln(1 / alpha) + (r - q + sigma^2 / 2) * tau) / (sigma * sqrt(tau))

        Where the first BS line is the call and the second the put, $$t_1$$ is the start, the start period times T, m is
        the number of periods, S is the stock price, α is the moneyness, r is the continuously compounded risk-free
        rate, q is the continuously compounded dividend yield, $$sigma$$ is the annualized volatility, T is the time to
        expiration in years and N is the cumulative standard normal distribution. A performance option is a
        forward-start option divided by S only when $$r = q$$.

        A forward-start option struck at a moneyness of 1 is at the money when it starts, and a higher moneyness puts
        the strike further above the stock price at that date. For a cliquet, the value is the sum of the periods, so a
        higher total can come from many small gains as well as from one large one. A performance value is a return per
        unit of notional, a decimal, so compare it with other performance values rather than with the stock price.

        For more information, see the following sources:

        - Rubinstein, M. (1990). "Pay Now, Choose Later." Risk, 3(2).
        - Haug, E. G. (2007). "The Complete Guide to Option Pricing Formulas." 2nd edition, McGraw-Hill, section 4.6.

        Also known as: forward-start option, delayed option, performance option.

        Referenced against:
        - QuantLib, AnalyticCliquetEngine (cliquet): https://www.quantlib.org/reference/class_quant_lib_1_1_analytic_cliquet_engine.html
        - QuantLib, AnalyticPerformanceEngine (performance): https://www.quantlib.org/reference/class_quant_lib_1_1_analytic_performance_engine.html

        Shares similar logic:
        - QuantLib, ForwardEuropeanEngine (forward-start): https://www.quantlib.org/reference/class_quant_lib_1_1_forward_vanilla_engine.html

        Args:
            start_date (str | None, optional): The date whose price, volatility and rates the values
            start from; a date without prices (a weekend or a holiday) uses the last trading day before it, and a
            ticker without a price on that day is left out with a warning. Defaults to None, which uses the
            last date of the historical data.
            put_option (bool, optional): Whether to calculate the put option price. Defaults to False which means
            it will calculate the call option price.
            start_period (float, optional): The share of the life after which the (first) strike is set, at least
            0 and below 1. Defaults to 0.5, halfway.
            moneyness (float, optional): The strike as a share of the stock price at each start, above 0. Defaults
            to 1, at the money.
            periods (int, optional): The number of equal periods from the start to expiration, 1 for a
            forward-start option and more for a cliquet. Defaults to 1.
            performance (bool, optional): Whether each period pays its return beyond the moneyness instead of the
            price difference. Defaults to False.
            expiration_time_range (int): The number of days to use for the time to expiration: the columns are the
            expirations 1 up to expiration_time_range - 1 days after the start date, so at least 2. Defaults to 30, which gives
            expirations of 1 to 29 days.
            days_to_expiration (int | list[int] | None, optional): The days to expiration to value, each a whole
            number of at least 1, such as 60 or [30, 60, 90], instead of the range of expiration_time_range (which is
            then not used). Defaults to None, which uses the range.
            risk_free_rate (float, optional): The risk free rate to use for the calculation. Defaults to None, which
            uses the Toolkit's risk-free rate on the pricing date: the 10-year Treasury yield unless the Toolkit's
            risk_free_rate parameter selects another rate, converted from its semi-annual bond-equivalent
            quote to continuous compounding. A rate passed here is used as given, as a continuously compounded rate.
            dividend_yield (float, optional): The dividend yield to use for the calculation. Defaults to None, which
            uses the dividend yield on the pricing date (the dividends of the 365 days up to it relative to its close,
            as the continuously compounded ln(1 + q)). A given value is used as a continuous yield.
            show_input_info (bool, optional): Whether to show the input information. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            standardize (bool, optional): Whether to standardize (Z-Score) the result across the
                time to expiration columns for each ticker. Defaults to False.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Forward-start option values containing the tickers as the index and the time to expiration
            as the columns.

        Raises:
            InvalidArgumentError: If start_period is not at least 0 and below 1, moneyness is not positive or periods is not
            a positive whole number.

        Notes:
        - S is the traded close on the pricing date, q the dividend yield as $$ln(1 + Dividend Yield)$$, $$sigma$$ the
          standard deviation of the daily returns over the trailing 252 trading days times $$sqrt(252)$$ and T the days
          to expiration divided by 365.
        - $$t_1$$ is `start_period` times T and the time from $$t_1$$ to T is split into periods equal parts.
        - The options have no strike today, so the result has a row per ticker.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["NVDA", "AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-01-01",
            end_date="2025-12-31",
        )

        forward_start_option = toolkit.options.get_forward_start_option(
            expiration_time_range=91
        )

        forward_start_option[["2026-01-30", "2026-03-01", "2026-03-31"]]
        ```

        Which returns:

        | Ticker   |   2026-01-30 |   2026-03-01 |   2026-03-31 |
        |:---------|-------------:|-------------:|-------------:|
        | NVDA     |       7.6351 |      10.8773 |      13.393  |
        | AAPL     |       7.3395 |      10.4915 |      12.9514 |
        | MSFT     |       9.834  |      14.0922 |      17.4287 |
        """
        if not 0 <= start_period < 1:
            raise InvalidArgumentError(
                f"start_period must be at least 0 and below 1, received {start_period!r}."
            )
        if moneyness <= 0:
            raise InvalidArgumentError(
                f"moneyness must be positive, received {moneyness!r}."
            )
        if (
            isinstance(periods, bool)
            or not isinstance(periods, numbers.Integral)
            or periods < 1
        ):
            raise InvalidArgumentError(
                f"periods must be a positive whole number, received {periods!r}."
            )

        start_date = self._pricing_date(start_date)
        stock_price = self._prices.loc[start_date]
        volatility = self._volatility.loc[start_date]

        risk_free_rate = (
            risk_free_rate
            if risk_free_rate is not None
            else self._risk_free_rate.loc[start_date]
        )

        time_to_expiration_list = helpers.define_times_to_expiration(
            expiration_time_range, days_to_expiration
        )

        forward_start_option: dict[str, dict[float, float]] = {}
        dividend_yield_value: dict[str, float] = {}

        for ticker in self._tickers:
            try:
                # A ticker without a price on the date is left out, as on the strike price grids.
                if pd.isna(stock_price.get(ticker)):
                    logger.warning(
                        "%s has no price on %s, so it is left out of the option values.",
                        ticker,
                        stock_price.name,
                    )
                    continue
                dividend_yield_value[ticker] = (
                    dividend_yield
                    if dividend_yield is not None
                    else self._dividend_yield_on(ticker, start_date)
                )
                inputs = {
                    "stock_price": float(stock_price.loc[ticker]),
                    "risk_free_rate": float(risk_free_rate),
                    "volatility": float(volatility.loc[ticker]),
                    "moneyness": float(moneyness),
                    "dividend_yield": float(dividend_yield_value[ticker]),
                    "put_option": put_option,
                    "performance": performance,
                }

                # The pricing date itself (no time to expiration) has no periods and is left out of the result.
                forward_start_option[ticker] = {
                    time_to_expiration: (
                        compound_model.get_cliquet_option(
                            **inputs,
                            time_to_expiration=time_to_expiration,
                            reset_times=[
                                time_to_expiration
                                * (start_period + (1 - start_period) * period / periods)
                                for period in range(periods)
                            ],
                        )
                        if time_to_expiration > 0
                        else np.nan
                    )
                    for time_to_expiration in time_to_expiration_list
                }
            except InvalidArgumentError:
                raise
            except ValueError as error:
                # One ticker the formula cannot value (such as a volatility of zero from constant
                # prices) is left out rather than emptying the result of every ticker.
                logger.warning(
                    "No forward start option value for %s: %s", ticker, error
                )

        forward_start_option_df = helpers.create_expiration_dataframe(
            value_dictionary=forward_start_option,
            start_date=start_date,
        )

        forward_start_option_df = forward_start_option_df.pipe(
            apply_rounding, rounding if rounding is not None else self._rounding
        )

        if standardize:
            forward_start_option_df = calculate_standardization(
                dataset=forward_start_option_df,
                rounding=rounding if rounding is not None else self._rounding,
                axis="columns",
            )

        if show_input_info:
            helpers.show_input_info(
                start_date=self._daily_historical.index[0],
                end_date=self._daily_historical.index[-1],
                stock_prices=stock_price,
                volatility=volatility,
                risk_free_rate=risk_free_rate,
                dividend_yield=dividend_yield_value,
            )

        return forward_start_option_df

    @handle_errors
    def get_strategy_payoff(
        self,
        legs: list[dict[str, float | bool | str]] | None = None,
        start_date: str | None = None,
        stock_price_range: float = 0.5,
        stock_price_step_size: int = 1,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the net expiration profit and loss (P&L) profile of a multi-leg option (and, optionally, stock)
        strategy: what the combined position earns or loses at expiration across a range of stock prices.

        An option strategy combines several option positions, and sometimes a stock position, into one trade with a
        payoff no single option has. Its expiration profile shows what the combined position earns or loses at each
        stock price at expiration, which makes its maximum profit, maximum loss and break-even prices visible at a
        glance.

        Common strategies combine legs as follows:

        - Straddle: long call + long put, same strike.
        - Strangle: long call + long put, different (OTM) strikes.
        - Bull call spread: long call (lower strike) + short call (higher strike).
        - Bear put spread: long put (higher strike) + short put (lower strike).
        - Covered call: long stock + short call.
        - Protective put: long stock + long put.
        - Iron condor: short put + long put (lower strikes) + short call + long call
          (higher strikes).

        The formula for the strategy payoff is as follows:

        - Call Leg Value = max(S(T) - K, 0)
        - Put Leg Value = max(K - S(T), 0)
        - Stock Leg Value = S(T)
        - Leg PnL = Leg Value - Premium
        - Leg PnL = Premium - Leg Value
        - Strategy PnL = sum(l=1..L, Leg PnL_l)

        Where $$S(T)$$ is the stock price at expiration, the first Leg PnL line is a long leg and the second a short leg,
        L is the number of legs, K is the leg's strike price and the premium is the price paid (long) or received
        (short) for the leg, or the entry price of a stock leg, each for one unit per leg. The P&L (PnL) is not
        discounted.

        The profile is the result at expiration only, before time value and before the financing of the premium. The
        points where it crosses zero are the break-even prices. A net premium paid lowers the whole profile by that
        amount and a net premium received raises it, so the premium shifts the profile rather than changing its shape.
        Because the result is not discounted, compare strategies on the same expiry.

        Also known as: payoff diagram, profit and loss diagram.

        For more information, see the following book:

        - Hull, J.C. (2022). "Options, Futures, and Other Derivatives." Pearson, 11th edition, chapter 12.

        Args:
            legs (list[dict] | None, optional): A list of leg dictionaries as described above. Must
            contain at least one leg. The same legs are applied to every ticker, so
            strike prices should be chosen with the relevant tickers' price levels in
            mind. Defaults to None, which buys an at-the-money straddle on each ticker: a
            call and a put with the stock price on the start date as strike and 30 days to
            expiration, priced with the Black Scholes model on the volatility, risk free rate
            and dividend yield of that date, as `get_black_scholes_model` does.
            start_date (str | None, optional): The date whose price, volatility and rates the values
            start from; a date without prices (a weekend or a holiday) uses the last trading day before it, and a
            ticker without a price on that day is left out with a warning. Defaults to None, which uses the
            last date of the historical data.
            stock_price_range (float): The percentage range to use for the stock prices at expiration. Defaults
            to 0.5 which equals 50% and thus results in stock prices from 50 to 150 if the current stock price is
            100.
            stock_price_step_size (int): The step size to use for the stock prices at expiration. Defaults to 1.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The strategy's net P&L (the Profit and Loss column) per ticker and stock price at
            expiration (rows), each ticker on its own range of stock prices around its own price.

        Notes:
        - A strategy is a list of legs, each a dictionary that describes an option or a stock position:
          an option leg has "instrument": "option" (default), `"strike_price"` (float, required), `"put_option"`
          (bool, defaults to False), "position" ("long" or "short", defaults to "long") and "premium" (float,
          defaults to 0); a stock leg has "instrument": "stock", "position" ("long" or "short", defaults to
          "long") and "premium" (float, the entry price, defaults to 0).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["TSLA"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-01-01",
            end_date="2025-12-31",
        )

        toolkit.options.get_strategy_payoff(stock_price_range=0.25, stock_price_step_size=5)
        ```

        Which returns:

        | Ticker   |   Stock Price |   Profit and Loss |
        |:---------|--------------:|------------------:|
        | TSLA     |           335 |           49.7822 |
        | TSLA     |           340 |           44.7822 |
        | TSLA     |           345 |           39.7822 |
        | TSLA     |           350 |           34.7822 |
        | TSLA     |           355 |           29.7822 |
        | TSLA     |           360 |           24.7822 |
        | TSLA     |           365 |           19.7822 |
        | TSLA     |           370 |           14.7822 |
        | TSLA     |           375 |            9.7822 |
        | TSLA     |           380 |            4.7822 |
        | TSLA     |           385 |           -0.2178 |
        | TSLA     |           390 |           -5.2178 |
        | TSLA     |           395 |          -10.2178 |
        | TSLA     |           400 |          -15.2178 |
        | TSLA     |           405 |          -20.2178 |
        | TSLA     |           410 |          -25.2178 |
        | TSLA     |           415 |          -30.2178 |
        | TSLA     |           420 |          -35.2178 |
        | TSLA     |           425 |          -40.2178 |
        | TSLA     |           430 |          -45.2178 |
        | TSLA     |           435 |          -50.2178 |
        | TSLA     |           440 |          -55.2178 |
        | TSLA     |           445 |          -60.2178 |
        | TSLA     |           450 |          -64.6578 |
        | TSLA     |           455 |          -59.6578 |
        | TSLA     |           460 |          -54.6578 |
        | TSLA     |           465 |          -49.6578 |
        | TSLA     |           470 |          -44.6578 |
        | TSLA     |           475 |          -39.6578 |
        | TSLA     |           480 |          -34.6578 |
        | TSLA     |           485 |          -29.6578 |
        | TSLA     |           490 |          -24.6578 |
        | TSLA     |           495 |          -19.6578 |
        | TSLA     |           500 |          -14.6578 |
        | TSLA     |           505 |           -9.6578 |
        | TSLA     |           510 |           -4.6578 |
        | TSLA     |           515 |            0.3422 |
        | TSLA     |           520 |            5.3422 |
        | TSLA     |           525 |           10.3422 |
        | TSLA     |           530 |           15.3422 |
        | TSLA     |           535 |           20.3422 |
        | TSLA     |           540 |           25.3422 |
        | TSLA     |           545 |           30.3422 |
        | TSLA     |           550 |           35.3422 |
        | TSLA     |           555 |           40.3422 |
        | TSLA     |           560 |           45.3422 |
        | TSLA     |           565 |           50.3422 |
        """
        # Checked here, as define_strike_prices names its own strike parameters.
        if not 0 <= stock_price_range <= 1:
            raise InvalidArgumentError(
                "stock_price_range is a fraction of the stock price between 0 and 1, e.g. 0.25 "
                f"for prices from 75% to 125% of the price, not {stock_price_range!r}. Please "
                "pass a value between 0 and 1 as stock_price_range."
            )
        if not stock_price_step_size > 0:
            raise InvalidArgumentError(
                "stock_price_step_size is the distance between stock prices, above 0, not "
                f"{stock_price_step_size!r}. Please pass a positive step such as 5 or 2.5 as "
                "stock_price_step_size."
            )

        start_date = self._pricing_date(start_date)
        stock_price = self._prices.loc[start_date]

        stock_price_range_per_ticker = helpers.define_strike_prices(
            tickers=self._tickers,
            stock_price=stock_price,
            strike_step_size=stock_price_step_size,
            strike_price_range=stock_price_range,
        )

        strategy_payoff: dict[str, pd.Series] = {}
        if legs is None:
            # The default straddle is priced at each ticker's volatility.
            self._report_short_history()

        for ticker, price_range in stock_price_range_per_ticker.items():
            price_range_series = pd.Series(price_range, index=price_range, name=ticker)

            strategy_payoff[ticker] = binomial_trees_model.get_strategy_payoff(
                stock_price=price_range_series,
                legs=(
                    legs
                    if legs is not None
                    else self._at_the_money_straddle(ticker, start_date)
                ),
            )

        # Every ticker has its own grid of stock prices around its own price, so the tickers
        # are a row level: side by side, each would be empty on the other's prices.
        strategy_payoff_df = pd.concat(
            strategy_payoff, names=["Ticker", "Stock Price"]
        ).to_frame("Profit and Loss")

        strategy_payoff_df = apply_rounding(
            strategy_payoff_df, rounding if rounding is not None else self._rounding
        )

        return strategy_payoff_df

    def _at_the_money_straddle(
        self, ticker: str, date
    ) -> list[dict[str, float | bool | str]]:
        """
        The legs of a long straddle bought on a date: a call and a put struck at that day's
        stock price with 30 days to expiration, at their Black Scholes prices.
        """
        stock_price = float(self._prices.loc[date, ticker])

        return [
            {
                "strike_price": stock_price,
                "put_option": put_option,
                "position": "long",
                "premium": float(
                    black_scholes_model.get_black_scholes(
                        stock_price=stock_price,
                        strike_price=stock_price,
                        risk_free_rate=float(self._risk_free_rate.loc[date]),
                        volatility=float(self._trailing_volatility.loc[date, ticker]),
                        time_to_expiration=30 / 365,
                        dividend_yield=self._dividend_yield_on(ticker, date),
                        put_option=put_option,
                    )
                ),
            }
            for put_option in (False, True)
        ]
