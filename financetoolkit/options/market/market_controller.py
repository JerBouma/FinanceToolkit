"""Option Market Metrics Module"""

__docformat__ = "google"

from functools import partial

import numpy as np
import pandas as pd

from financetoolkit.helpers import mask_non_trading_days
from financetoolkit.options import options_model
from financetoolkit.options.helpers import (
    get_days_to_expiration,
    get_time_to_expiration,
    no_options_reason,
    validate_positive_inputs,
    validate_price_change,
    validate_risk_aversion,
)
from financetoolkit.options.market import (
    earnings_volatility_model,
    hedging_model,
    implied_dividend_model,
    market_metrics_model,
    option_implied_return_model,
)
from financetoolkit.utilities import logger_model
from financetoolkit.utilities.dataframe_model import filter_shown_columns
from financetoolkit.utilities.error_model import (
    InvalidArgumentError,
    count_request_failures,
    handle_errors,
    validate_window,
)
from financetoolkit.utilities.sources_model import track_sources
from financetoolkit.utilities.statistics_model import (
    apply_rounding,
    to_period_index,
)

# ruff: noqa: E501

logger = logger_model.get_logger()

# What the market metrics take from the historical data while the option chains are live.
_CHAIN_INPUTS_FROM_HISTORY = (
    "the risk free rate, the dividend yield and, when a chain quotes no price of "
    "the underlying, the stock price come from that date"
)

# Above this bid-ask spread, as a fraction of the straddle, the middle of the quotes says
# little about where the straddle trades.
_WIDE_STRADDLE_SPREAD = 0.5

# The index whose options are American; those of the other indices are European.
_AMERICAN_INDEX_OPTIONS = ("^OEX",)

# The fewest days to expiration of an expiry before the earnings announcement: the volatility of
# the last few days says little about that of the weeks that follow.
_MINIMUM_DAYS_BEFORE_EARNINGS = 5

# The most days between the announcement and an expiry after it, as a company can publish its
# next quarter about two months after the yearly results.
_MAXIMUM_DAYS_AFTER_EARNINGS = 60


def _implied_move_noting_quotes(
    unquoted: list[str],
    ticker: str,
    expiration_date: str,
    calls: pd.DataFrame,
    puts: pd.DataFrame,
    stock_price: float,
    *_,
) -> pd.Series:
    """
    The implied move of one expiry, with a warning when its straddle is priced from a last
    trade or its bid-ask spread is wider than half the straddle. An expiry whose chain has no
    bid at all (Yahoo Finance outside US market hours) is added to `unquoted` instead, so that
    the caller warns once for all of them.
    """
    move = market_metrics_model.get_implied_move(calls, puts, stock_price)
    if np.isnan(move["Straddle Strike"]):
        return move
    bids = pd.concat(
        [chain.get("Bid", pd.Series(dtype=float)) for chain in (calls, puts)]
    )
    if not (pd.to_numeric(bids, errors="coerce") > 0).any():
        unquoted.append(f"{ticker} {expiration_date}")
        return move
    if (
        move["Last Trade Legs"] == 0
        and not move["Bid-Ask Spread"] > _WIDE_STRADDLE_SPREAD
    ):
        return move

    strike = f"{move['Straddle Strike']:g}"
    legs = market_metrics_model.get_straddle_quotes(
        calls, puts, move["Straddle Strike"]
    )
    if move["Last Trade Legs"] == 0:
        reasons = [
            f"the bid-ask spread of the {strike} straddle is "
            f"{move['Bid-Ask Spread']:.0%} of its price"
        ]
    else:
        reasons = []
        for leg, quote in legs.iterrows():
            if quote["Last Trade"]:
                reason = (
                    f"the {strike} {leg.lower()} has no two-sided quote and is priced at "
                    "its last trade"
                )
                if isinstance(quote["Last Trade Date"], str):
                    reason += f" of {quote['Last Trade Date']}"
                if pd.notna(quote["Open Interest"]):
                    reason += f" (open interest {quote['Open Interest']:g})"
            else:
                reason = (
                    f"the {leg.lower()}'s bid-ask spread is "
                    f"{quote['Bid-Ask Spread'] / move['Straddle Price']:.0%} of the straddle"
                )
            reasons.append(reason)
    logger.warning(
        "%s %s: %s, so the implied move may not reflect the live market.",
        ticker,
        expiration_date,
        ", and ".join(reasons),
    )
    return move


def _with_solved_volatility(
    calls: pd.DataFrame,
    puts: pd.DataFrame,
    stock_price: float,
    time_to_expiration: float,
    risk_free_rate: float,
    dividend_yield: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    The calls and puts of one expiry with the implied volatility solved from their mid
    prices (see `market_metrics_model.get_chain_implied_volatility`) in place of the one
    the source quotes, so the skew and the gamma exposure agree with `get_implied_volatility`
    of the same chain. Each chain is solved once and then used for every delta and price.
    """
    inputs = (stock_price, time_to_expiration, risk_free_rate, dividend_yield)
    return (
        calls.assign(
            **{
                "Implied Volatility": market_metrics_model.get_chain_implied_volatility(
                    calls, *inputs, put_option=False
                )
            }
        ),
        puts.assign(
            **{
                "Implied Volatility": market_metrics_model.get_chain_implied_volatility(
                    puts, *inputs, put_option=True
                )
            }
        ),
    )


def _volatility_skew_from_solved_volatility(
    calls: pd.DataFrame,
    puts: pd.DataFrame,
    stock_price: float,
    time_to_expiration: float,
    risk_free_rate: float,
    dividend_yield: float,
    deltas: list[float] | None = None,
) -> pd.Series:
    """The volatility skew of one expiry on the implied volatilities solved from the mid prices."""
    inputs = (stock_price, time_to_expiration, risk_free_rate, dividend_yield)
    return market_metrics_model.get_volatility_skew(
        *_with_solved_volatility(calls, puts, *inputs), *inputs, deltas=deltas
    )


def _is_american(ticker: str, american_option: bool | None) -> bool:
    """
    Whether the options on a ticker can be exercised early: as given, or else True for everything
    but an index other than those in _AMERICAN_INDEX_OPTIONS.
    """
    if american_option is not None:
        return american_option
    return not ticker.startswith("^") or ticker in _AMERICAN_INDEX_OPTIONS


@filter_shown_columns
@track_sources
class MarketOptions:
    """
    Metrics from the option chains: the put-call ratio, max pain, gamma exposure, the implied volatility term structure and skew, the implied move, the model-free implied volatility, the volatility risk premium, the risk-neutral moments, the SKEW index, the fair strikes of variance, volatility, gamma and corridor variance swaps, the implied dividends, forward price and interest rate, the expected returns that option prices imply, and the implied volatility of the next earnings announcement.
    """

    def _expiries(
        self,
        ticker: str,
        expiration_dates: list[str] | None,
        number_of_expirations: int,
    ) -> list[str]:
        """The expiries of a ticker to use: as given, otherwise the nearest ones."""
        validate_window("number_of_expirations", number_of_expirations)
        with count_request_failures() as failed_requests:
            available = options_model.get_option_expiry_dates(ticker)
        if not available:
            # Said here, as a ticker without expiries is otherwise left out without a word;
            # after a failed request (a timeout, a rate limit) it is not known that there are none.
            logger.warning(
                "No options data is available for %s, so it is left out: %s.",
                ticker,
                no_options_reason(bool(failed_requests())),
            )
            return []
        if expiration_dates is not None:
            invalid = [date for date in expiration_dates if date not in available]
            if invalid:
                raise InvalidArgumentError(
                    f"The expiration date(s) {', '.join(invalid)} are not available for "
                    f"{ticker}. Choose from {', '.join(available)}"
                )
            # An expiry given for today has settled once the market closed.
            open_dates = []
            for date in expiration_dates:
                if get_time_to_expiration(date, self._current_time()) <= 0:
                    logger.warning(
                        "The options of %s expiring on %s have expired and are left out.",
                        ticker,
                        date,
                    )
                else:
                    open_dates.append(date)
            return open_dates
        now = self._current_time()
        upcoming = [date for date in available if get_days_to_expiration(date, now) > 0]
        return upcoming[:number_of_expirations]

    def _warn_if_history_is_stale(self, purpose: str) -> None:
        """
        Warn when the historical data ends more than 5 days before today. The option chains
        are always live, so history that ends earlier (an `end_date` in the past) mixes old
        prices, rates and dividends with today's option quotes.
        """
        last_date = to_period_index(self._daily_historical.index)[-1].to_timestamp()
        lag = (pd.Timestamp.today().normalize() - last_date).days
        if lag > 5:  # noqa: PLR2004
            logger.warning(
                "The historical data ends on %s, %d days before today, while the option "
                "chains are live: %s. Leave end_date at today for these metrics.",
                last_date.strftime("%Y-%m-%d"),
                lag,
                purpose,
            )

    def _expiry_inputs(
        self, ticker: str, expiration_date: str
    ) -> tuple[pd.DataFrame, pd.DataFrame, float, float, float, float]:
        """
        The calls, puts, stock price, time to expiration, risk free rate and dividend yield.
        The stock price is the one quoted with the chain when available (see _spot_price),
        the time to expiration runs from _current_time to 16:00 New York time on the
        expiration date, and the dividend yield is the continuously compounded trailing
        yield on the last historical date (see _dividend_yield_on).
        """
        calls = options_model.get_option_chains([ticker], expiration_date, False)
        puts = options_model.get_option_chains([ticker], expiration_date, True)
        calls = calls.loc[ticker] if not calls.empty else calls
        puts = puts.loc[ticker] if not puts.empty else puts
        stock_price = self._spot_price(ticker, calls, puts)
        # The time left up to the close on the expiration date, so that an expiry this
        # afternoon is not priced as a whole day away.
        time_to_expiration = get_time_to_expiration(
            expiration_date, self._current_time()
        )
        if time_to_expiration <= 0:
            raise InvalidArgumentError(
                f"The options of {ticker} expiring on {expiration_date} have expired. Choose an "
                "expiration date that lies ahead."
            )
        risk_free_rate = float(self._risk_free_rate.dropna().iloc[-1])
        # The trailing dividend yield on the last historical date, continuously compounded
        # as ln(1 + q) like the risk free rate, and 0 for a ticker without dividend data.
        dividend_yield = (
            self._dividend_yield_on(ticker, self._daily_historical.index[-1])
            if not self._dividend_yield[ticker].empty
            else 0.0
        )
        if np.isnan(dividend_yield):
            dividend_yield = 0.0
        return (
            calls,
            puts,
            stock_price,
            time_to_expiration,
            risk_free_rate,
            dividend_yield,
        )

    def _per_expiry(
        self,
        calculate,
        expiration_dates: list[str] | dict[str, list[str]] | None,
        number_of_expirations: int,
        rounding: int | None,
        with_ticker: bool = False,
    ) -> pd.DataFrame:
        """
        Run a calculation on every expiry of every ticker, rows (ticker, expiration). The
        expiries are the same for every ticker, or given per ticker as a dictionary, which
        then also selects the tickers. With `with_ticker` the calculation also receives the
        ticker and the expiration date, before the chain inputs.
        """
        self._warn_if_history_is_stale(_CHAIN_INPUTS_FROM_HISTORY)
        per_ticker = (
            expiration_dates
            if isinstance(expiration_dates, dict)
            else dict.fromkeys(self._tickers, expiration_dates)
        )
        rows = {}
        for ticker, ticker_expiration_dates in per_ticker.items():
            for expiration_date in self._expiries(
                ticker, ticker_expiration_dates, number_of_expirations
            ):
                inputs = self._expiry_inputs(ticker, expiration_date)
                if inputs[0].empty or inputs[1].empty:
                    continue
                result = (
                    calculate(ticker, expiration_date, *inputs)
                    if with_ticker
                    else calculate(*inputs)
                )
                rows[(ticker, expiration_date)] = pd.concat(
                    [
                        pd.Series(
                            {
                                "Days to Expiration": get_days_to_expiration(
                                    expiration_date, self._current_time()
                                )
                            }
                        ),
                        result,
                    ]
                )

        if not rows:
            raise ValueError("No option chains are available for these tickers.")

        table = pd.DataFrame(rows).T.astype(float)
        table.index.names = ["Ticker", "Expiration"]
        return apply_rounding(
            table, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_put_call_ratio(
        self,
        expiration_dates: list[str] | None = None,
        number_of_expirations: int = 6,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the put-call ratio of every expiry, by volume and by open interest:
        how many puts are traded or held per call, above one when more puts than calls
        are traded or held.

        The put-call ratio compares the number of put options on an underlying with the number of call options. Puts
        gain when the price falls and calls when it rises, so the ratio shows how investors position around a stock: a
        ratio above one means more puts than calls, so more positions that gain from or protect against a fall, and a
        ratio below one the other way round.

        The formula for the put-call ratio is as follows:

        - Volume Put-Call Ratio = Put Volume / Call Volume
        - Open Interest Put-Call Ratio = Put Open Interest / Call Open Interest

        Where the volume is the number of contracts traded today and the open interest the number of contracts
        outstanding, each summed over all strikes of an expiry, from the option chains Yahoo Finance publishes. By
        volume it reflects today's trading, by open interest the positions that remain. After the expiries of a ticker,
        an All row gives the summed volume and open interest of every expiry shown and the ratios of those sums.

        A high ratio is often read as bearish sentiment or as demand for protection, and a low one as optimism. Pan and
        Poteshman (2006) find that put-call ratios built from the volume of new positions opened by buyers predict stock
        returns over the following weeks, but that information sits in the opening trades of buyers, which the total
        volume here mixes with closing trades and with the trades of sellers.

        A put is not always a bet on a fall: investors who own the stock buy puts as insurance, and the trader on the
        other side of every put is short it, so the same volume can come from bearish and bullish positions. Puts are
        also used in hedged trades (a long stock with a protective put, a conversion), which raise the ratio without any
        view on the price. Stocks differ in their normal level, as some have a habit of heavy put buying, so compare a
        stock's ratio with its own history rather than across stocks. Volume on a single day is noisy, and open interest
        is reported with a delay of a day. The max pain, the gamma exposure and the volatility skew read the same chains
        from other angles.

        For more information, see the following paper:

        - Pan, J. and Poteshman, A.M. (2006). "The Information in Option Volume for Future Stock Prices." Review of
          Financial Studies, 19(3), 871-908.
          https://doi.org/10.1093/rfs/hhj024

        Also known as: PCR, put/call ratio.

        Data source:
        - Yahoo Finance, option chains (options):
          https://finance.yahoo.com/quote/AAPL/options/

        Args:
            expiration_dates (list[str] | None, optional): The expiries to use. Defaults to
                None, the nearest `number_of_expirations` expiries.
            number_of_expirations (int, optional): The number of nearest expiries to use when
                no dates are given, at least 1. Defaults to 6.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per ticker and expiry, and over all of them ("All"), the Days to
            Expiration, Call Volume, Put Volume, Volume Put-Call Ratio, Call Open Interest,
            Put Open Interest and Open Interest Put-Call Ratio.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(["AAPL", "TSLA"], api_key="FINANCIAL_MODELING_PREP_KEY")

        toolkit.options.get_put_call_ratio(number_of_expirations=3)
        ```

        Which returns:

        |      |     |   Days to Expiration |   Call Volume |   Put Volume |   Volume Put-Call Ratio |   Call Open Interest |   Put Open Interest |   Open Interest Put-Call Ratio |
        |:-----|:----|---------------------:|--------------:|-------------:|------------------------:|---------------------:|--------------------:|-------------------------------:|
        | AAPL | All |                      |        117895 |       172939 |                  1.4669 |               467397 |              454917 |                         0.9733 |
        | TSLA | All |                      |        222838 |       192067 |                  0.8619 |               383562 |              508747 |                         1.3264 |
        """
        table = self._per_expiry(
            lambda calls, puts, *_: market_metrics_model.get_put_call_ratio(
                calls, puts
            ),
            expiration_dates,
            number_of_expirations,
            None,
        )
        # Each ticker's expiries are followed by an "All" row with the summed volume and
        # open interest and the ratios of those sums.
        parts = []
        for ticker in table.index.get_level_values(0).unique():
            total = table.loc[ticker].sum()
            total["Days to Expiration"] = np.nan
            for ratio, side in (
                ("Volume Put-Call Ratio", "Volume"),
                ("Open Interest Put-Call Ratio", "Open Interest"),
            ):
                calls = total[f"Call {side}"]
                total[ratio] = total[f"Put {side}"] / calls if calls else np.nan
            parts += [
                table.loc[[ticker]],
                pd.DataFrame(
                    [total], index=pd.MultiIndex.from_tuples([(ticker, "All")])
                ),
            ]
        combined = pd.concat(parts)
        combined.index.names = ["Ticker", "Expiration"]
        return apply_rounding(
            combined, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_max_pain(
        self,
        expiration_dates: list[str] | None = None,
        number_of_expirations: int = 6,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the max pain strike of every expiry: the expiry price at which the
        options outstanding would pay their holders the least, the sum over every call of
        open interest times max(price - strike, 0) and over every put of open interest
        times max(strike - price, 0) being smallest.

        Max pain is the price at which the options on a stock would expire with the least value to their holders. At
        expiration a call pays the amount by which the price exceeds its strike and a put the amount by which it falls
        short of it. Weighted by the open interest, these payouts add up to what all option holders receive at a given
        expiry price, and the max pain strike is the price where that sum is smallest.

        The formula for the max pain is as follows:

        - Payout(P) = sum(i=1..N_c, OI_i * max(P - K_i, 0)) + sum(j=1..N_p, OI_j * max(K_j - P, 0))
        - Distance to Max Pain = Max Pain / Stock Price - 1

        Where P is an expiry price, $$K_i$$ and $$OI_i$$ the strike and open interest of each of the $$N_c$$ calls and
        $$K_j$$ and $$OI_j$$ those of each of the $$N_p$$ puts of the expiry, from the option chains Yahoo Finance
        publishes. The candidate prices are the listed strikes, and the max pain strike is the one with the smallest
        Payout. The Distance to Max Pain is how far it lies from the current price, as a decimal: -0.03 means the max pain
        strike is 3% below the price.

        Option writers pay out the least there, and some traders expect the price to drift towards it as the expiry
        nears. There is some evidence for a pull towards strikes around expiry: Ni, Pearson and Poteshman (2005) find
        that the prices of stocks with listed options cluster at strike prices on expiration dates, which they trace to
        the hedging of option market makers and to traders who sell options and move the price. That is a pull towards
        strikes in general with heavy open interest, not a forecast of the max pain strike.

        It is best read as a description of where open interest is concentrated. The calculation treats the open
        interest as if every holder were long and every writer short, while much of it is part of spreads and hedges
        whose payouts offset each other. Open interest is reported with a delay of a day and changes up to expiry, so
        the max pain of a far expiry moves a lot before it matters. For a stock that moves with the market, news and the
        market itself outweigh any pull towards a strike. The gamma exposure measures the hedging flows behind the
        pinning effect more directly, and the put-call ratio summarizes the same open interest.

        For more information, see the following paper:

        - Ni, S.X., Pearson, N.D. and Poteshman, A.M. (2005). "Stock Price Clustering on Option Expiration Dates."
          Journal of Financial Economics, 78(1), 49-87.
          https://doi.org/10.1016/j.jfineco.2004.08.005

        Also known as: max pain, maximum pain, option pain.

        Data source:
        - Yahoo Finance, option chains (options):
          https://finance.yahoo.com/quote/AAPL/options/

        Args:
            expiration_dates (list[str] | None, optional): The expiries to use. Defaults to
                None, the nearest `number_of_expirations` expiries.
            number_of_expirations (int, optional): The number of nearest expiries to use when
                no dates are given, at least 1. Defaults to 6.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per ticker and expiry the Days to Expiration, Max Pain strike,
            Stock Price and the Distance to Max Pain (as a fraction of the price).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(["AAPL"], api_key="FINANCIAL_MODELING_PREP_KEY")

        toolkit.options.get_max_pain(number_of_expirations=4)
        ```

        Which returns:

        |      |            |   Days to Expiration |   Max Pain |   Stock Price |   Distance to Max Pain |
        |:-----|:-----------|---------------------:|-----------:|--------------:|-----------------------:|
        | AAPL | 2026-11-18 |                    2 |      355   |        352.78 |                 0.0063 |
        | AAPL | 2026-11-20 |                    4 |      337.5 |        352.78 |                -0.0433 |
        | AAPL | 2026-11-23 |                    7 |      355   |        352.78 |                 0.0063 |
        | AAPL | 2026-11-25 |                    9 |      357.5 |        352.78 |                 0.0134 |
        """

        return self._per_expiry(
            lambda calls, puts, stock_price, *_: market_metrics_model.get_max_pain_distance(
                calls, puts, stock_price
            ),
            expiration_dates,
            number_of_expirations,
            rounding,
        )

    @handle_errors
    def get_gamma_exposure(
        self,
        expiration_dates: list[str] | None = None,
        number_of_expirations: int = 6,
        by_strike: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the dealer gamma exposure (GEX): the dollar value of shares market makers
        would have to buy or sell for every 1% move in the underlying to keep their option
        books delta-neutral.

        Gamma exposure (GEX) estimates how much stock the market makers who take the other side of option trades
        must buy or sell to stay hedged. A market maker hedges the options it holds with shares, and as the price
        moves the delta of each option changes by its gamma, so the hedge has to be adjusted. Summed over strikes
        and expiries and weighted by the open interest, this gives the dollar value of shares the dealers would
        trade for a 1% move in the underlying.

        Following SqueezeMetrics (2017), dealers are assumed long the calls and short the puts that investors
        trade, so the exposure is positive for calls and negative for puts.

        The formula for the gamma exposure is as follows:

            - Gamma Exposure = Gamma * Open Interest * 100 * Price^2 * 0.01

        Where $$Gamma$$ is the gamma of each option, 100 the number of shares per contract, Price the price of the
        underlying and 0.01 the 1% move.

        With positive exposure dealers buy dips and sell rallies, which dampens volatility;
        with negative exposure they trade in the direction of the move and amplify it. The
        gamma flip point is the price at which the total exposure changes sign.

        For more information, see the following sources:

        - SqueezeMetrics (2017). "Gamma Exposure (GEX)." White paper.

        Also known as: GEX, dealer gamma exposure, net gamma exposure.

        Args:
            expiration_dates (list[str] | None, optional): The expiries to include. Defaults
                to None, the nearest `number_of_expirations` expiries.
            number_of_expirations (int, optional): The number of nearest expiries to include
                when no dates are given, at least 1. Defaults to 6.
            by_strike (bool, optional): Whether to return the exposure per strike instead of
                the totals. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per ticker the Stock Price, Call, Put and Net Gamma Exposure (in
            dollars per 1% move) and the Gamma Flip Point; or, when returned per strike, the
            Call, Put and Net Gamma Exposure per ticker and strike.

        Notes:
        - The assumption about who holds which side is the main uncertainty: when
          investors sell calls (covered calls) the sign of that part flips.
        - Gamma uses each option's own implied volatility, solved from its mid price with the
          Black-Scholes formula as `get_implied_volatility` does, so the exposure agrees with
          `get_implied_volatility` of the same chain. Where the price admits no solution (no
          quote, or a price outside the no-arbitrage bounds) the implied volatility Yahoo
          Finance quotes is used.
        - The stock price is the price of the underlying quoted with the live option chain
          (Yahoo Finance's regular market price), so both come from the same moment; when
          the chain quotes none, the traded Close of the last historical date is used. The
          implied volatilities and the gamma use the risk free rate and the dividend yield of
          the last historical date (both continuously compounded), so leave `end_date` at
          today: a warning is logged when the history ends more than 5 days before today.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(["QQQ", "AAPL"], api_key="FINANCIAL_MODELING_PREP_KEY")

        toolkit.options.get_gamma_exposure()
        ```

        Which returns:

        |      |   Stock Price |   Call Gamma Exposure |   Put Gamma Exposure |   Net Gamma Exposure |   Gamma Flip Point |
        |:-----|--------------:|----------------------:|---------------------:|---------------------:|-------------------:|
        | QQQ  |        650.99 |           2.14996e+09 |         -2.08893e+09 |          6.10351e+07 |            650.208 |
        | AAPL |        358.54 |           3.62448e+08 |         -1.84064e+08 |          1.78383e+08 |            352.148 |
        """
        self._warn_if_history_is_stale(_CHAIN_INPUTS_FROM_HISTORY)
        summary, strikes = {}, {}
        for ticker in self._tickers:
            expiries = []
            per_strike = []
            stock_price = risk_free_rate = dividend_yield = np.nan
            for expiration_date in self._expiries(
                ticker, expiration_dates, number_of_expirations
            ):
                (
                    calls,
                    puts,
                    stock_price,
                    time_to_expiration,
                    risk_free_rate,
                    dividend_yield,
                ) = self._expiry_inputs(ticker, expiration_date)
                if calls.empty or puts.empty:
                    continue
                calls, puts = _with_solved_volatility(
                    calls,
                    puts,
                    stock_price,
                    time_to_expiration,
                    risk_free_rate,
                    dividend_yield,
                )
                expiries.append((calls, puts, time_to_expiration))
                per_strike.append(
                    market_metrics_model.get_gamma_exposure(
                        calls,
                        puts,
                        stock_price,
                        time_to_expiration,
                        risk_free_rate,
                        dividend_yield,
                    )
                )
            if not per_strike:
                continue
            combined = pd.concat(per_strike).groupby(level=0).sum()
            strikes[ticker] = combined
            summary[ticker] = pd.Series(
                {
                    "Stock Price": stock_price,
                    **combined.sum(),
                    "Gamma Flip Point": market_metrics_model.get_gamma_flip(
                        expiries, stock_price, risk_free_rate, dividend_yield
                    ),
                }
            )

        if not summary:
            raise ValueError("No option chains are available for these tickers.")

        result = (
            pd.concat(strikes, names=["Ticker", "Strike Price"])
            if by_strike
            else pd.DataFrame(summary).T
        )
        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_implied_volatility_term_structure(
        self,
        expiration_dates: list[str] | None = None,
        number_of_expirations: int = 10,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the term structure of implied volatility: the at-the-money implied
        volatility of every expiry, interpolated at the current price and averaged over
        calls and puts.

        The term structure of implied volatility shows how the volatility the options market prices in changes with the
        time to expiration. Taking the at-the-money volatility of each expiry, averaged over calls and puts, leaves out
        the effect of the strike, so the curve shows how much movement the market expects over each horizon: whether it
        sees a calm or a turbulent stretch ahead, and when.

        The formula for the at-the-money volatility of an expiry is as follows:

        - ATM Volatility = (IV_call(S) + IV_put(S)) / 2

        Where S is the current price of the underlying and $$IV_call(S)$$ and $$IV_put(S)$$ the implied volatilities of
        the calls and of the puts of that expiry, interpolated linearly between the two listed strikes around S, from the
        option chains Yahoo Finance publishes. Strikes without a positive implied volatility are left out, and an expiry
        with fewer than two such strikes on a side uses the other side alone. The volatilities are annualized, as
        decimals.

        A curve in which longer expiries carry a higher volatility is in contango. An inverted curve, with short-dated
        options dearer than long-dated ones, shows that the market expects more movement soon than later, as before an
        earnings release or in a sell-off. Gatheral (2006) treats the term structure as one dimension of the volatility
        surface, and Vasquez (2017) finds that the slope of a stock's term structure predicts the returns of its
        options, so the shape carries information beyond the level.

        A single event in the life of short expiries, such as an earnings date, lifts their implied volatility without
        saying anything about the market's view of later periods; the implied move isolates that. The implied
        volatilities come from quoted prices, which for far expiries and illiquid strikes can be stale or wide, so the
        far end of the curve is less reliable than the near end. Interpolating linearly in the strike ignores the
        curvature of the skew, and an at-the-money volatility near the edge of the listed strikes can be off. The
        volatility skew shows the strike dimension of the same chains, and the model-free implied volatility, the
        variance swap and the volatility risk premium of the same module measure the expected volatility of an expiry
        from all strikes.

        For more information, see the following sources:

        - Gatheral, J. (2006). "The Volatility Surface: A Practitioner's Guide." Wiley.
        - Vasquez, A. (2017). "Equity Volatility Term Structures and the Cross Section of Option Returns." Journal of
          Financial and Quantitative Analysis, 52(6), 2727-2754.
          https://doi.org/10.1017/S002210901700076X

        Also known as: volatility term structure, IV curve, volatility curve.

        Data source:
        - Yahoo Finance, option chains (options):
          https://finance.yahoo.com/quote/AAPL/options/

        Args:
            expiration_dates (list[str] | None, optional): The expiries to use. Defaults to
                None, the nearest `number_of_expirations` expiries.
            number_of_expirations (int, optional): The number of nearest expiries to use when
                no dates are given, at least 1. Defaults to 10.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per ticker and expiry the Days to Expiration and the At-the-Money
            Volatility (annualized, as a decimal).

        Notes:
        - The stock price is the price of the underlying quoted with the live option chain
          (Yahoo Finance's regular market price), so both come from the same moment; when
          the chain quotes none, the traded Close of the last historical date is used. The
          risk free rate and dividend yield come from the historical data as well, so
          leave `end_date` at today: a warning is logged when the history ends more than 5
          days before today.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(["AAPL", "TSLA"], api_key="FINANCIAL_MODELING_PREP_KEY")

        toolkit.options.get_implied_volatility_term_structure(number_of_expirations=5)
        ```

        Which returns:

        |      |            |   Days to Expiration |   At-the-Money Volatility |
        |:-----|:-----------|---------------------:|--------------------------:|
        | AAPL | 2026-11-18 |                    2 |                    0.2889 |
        | AAPL | 2026-11-20 |                    4 |                    0.2983 |
        | AAPL | 2026-11-23 |                    7 |                    0.2516 |
        | AAPL | 2026-11-25 |                    9 |                    0.2711 |
        | AAPL | 2026-11-27 |                   11 |                    0.2508 |
        | TSLA | 2026-11-18 |                    2 |                    0.6121 |
        | TSLA | 2026-11-20 |                    4 |                    0.6225 |
        | TSLA | 2026-11-23 |                    7 |                    0.526  |
        | TSLA | 2026-11-25 |                    9 |                    0.5349 |
        | TSLA | 2026-11-27 |                   11 |                    0.5078 |
        """
        return self._per_expiry(
            lambda calls, puts, stock_price, *_: pd.Series(
                {
                    "At-the-Money Volatility": market_metrics_model.get_at_the_money_volatility(
                        calls, puts, stock_price
                    )
                }
            ),
            expiration_dates,
            number_of_expirations,
            rounding,
        )

    @handle_errors
    def get_volatility_skew(
        self,
        expiration_dates: list[str] | None = None,
        number_of_expirations: int = 6,
        deltas: list[float] | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the volatility skew of every expiry: how much more the market pays for
        downside than for upside protection (the risk reversal) and how much both tails cost
        relative to the centre (the butterfly), from the 25-delta and 10-delta options, so
        skew compares across underlyings and dates.

        The volatility skew describes how implied volatility differs across the strikes of one expiry. Measuring it
        at a fixed delta rather than at a fixed strike makes it comparable across underlyings and dates. Two
        measures summarise it: the risk reversal, how much more the market pays for downside than for upside
        protection, and the butterfly, how much both tails cost relative to the centre.

        The formula for the risk reversal and the butterfly at each delta is as follows:

        - Risk Reversal(Delta) = IV_Call(Delta) - IV_Put(Delta)
        - Butterfly(Delta) = (IV_Call(Delta) + IV_Put(Delta)) / 2 - ATM IV

        Where $$Delta$$ is the delta of the options (25 for 0.25), $$IV_Call(Delta)$$ and $$IV_Put(Delta)$$ the implied
        volatility of the call and the put with that delta and ATM IV the at-the-money volatility.

        For equities the risk reversal is usually negative: out-of-the-money puts are dearer than calls. A more negative
        risk reversal means more fear of a fall, and a higher butterfly a more curved smile: the market prices large
        moves either way as more likely than a normal distribution does. The 10-delta options lie further in the tails,
        so their risk reversal and butterfly show the price of crash and tail protection that the 25-delta options only
        partly reflect.

        For more information, see the following books:

        - Gatheral, J. (2006). "The Volatility Surface: A Practitioner's Guide." Wiley.
        - Clark, I. J. (2011). "Foreign Exchange Option Pricing: A Practitioner's Guide." Wiley.

        Also known as: volatility smirk, implied volatility skew.

        Args:
            expiration_dates (list[str] | None, optional): The expiries to use. Defaults to
                None, the nearest `number_of_expirations` expiries.
            number_of_expirations (int, optional): The number of nearest expiries to use when
                no dates are given, at least 1. Defaults to 6.
            deltas (list[float] | None, optional): The absolute deltas of the wings, each
                between 0 and 0.5. Defaults to None, which uses 0.25 and 0.10.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per ticker and expiry the Days to Expiration, per delta the Put
            Volatility, the At-the-Money Volatility, per delta the Call Volatility, and per
            delta the Risk Reversal and Butterfly (decimals), such as "25-Delta Risk
            Reversal" and "10-Delta Butterfly".

        Notes:
        - The stock price is the price of the underlying quoted with the live option chain
          (Yahoo Finance's regular market price), so both come from the same moment; when
          the chain quotes none, the traded Close of the last historical date is used. The
          implied volatilities and the deltas use the risk free rate and the dividend yield
          of the last historical date (both continuously compounded), so leave `end_date` at
          today: a warning is logged when the history ends more than 5 days before today.
        - A delta that the quoted strikes of an expiry do not reach (often 10 delta on the
          nearest expiries, which list few far out-of-the-money strikes) is NaN.
        - Risk Reversal(Delta) and Butterfly(Delta) are the Delta-Delta Risk Reversal and Butterfly columns.
        - The implied volatility of each option is solved from its mid price with the Black-Scholes formula, the
          continuously compounded risk free rate and dividend yield, as `get_implied_volatility` does, so the skew
          agrees with `get_implied_volatility` of the same chain. Where the price admits no solution (no quote, or a
          price outside the no-arbitrage bounds) the implied volatility Yahoo Finance quotes is used. The delta of
          each option is its Black-Scholes spot delta, e^(-qT) N(d1) for a call and -e^(-qT) N(-d1) for a put, from
          that implied volatility, and the volatility at exactly the delta is interpolated linearly in delta between
          the quoted strikes around it (not from a fitted smile). The at-the-money volatility is that of calls and
          puts interpolated at the stock price and averaged.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(["QQQ", "AAPL"], api_key="FINANCIAL_MODELING_PREP_KEY")

        toolkit.options.get_volatility_skew(
            number_of_expirations=3,
            show_columns=["At-the-Money Volatility", "25-Delta Risk Reversal", "10-Delta Risk Reversal"],
        )
        ```

        Which returns:

        |      |            |   At-the-Money Volatility |   25-Delta Risk Reversal |   10-Delta Risk Reversal |
        |:-----|:-----------|--------------------------:|-------------------------:|-------------------------:|
        | QQQ  | 2026-11-30 |                    0.2501 |                  -0.0919 |                  -0.1139 |
        | QQQ  | 2026-12-01 |                    0.2889 |                  -0.0956 |                  -0.1337 |
        | QQQ  | 2026-12-02 |                    0.3073 |                  -0.1022 |                  -0.1542 |
        | AAPL | 2026-11-30 |                    0.1668 |                  -0.0298 |                  -0.0572 |
        | AAPL | 2026-12-02 |                    0.2059 |                  -0.0417 |                  -0.0913 |
        | AAPL | 2026-12-04 |                    0.2215 |                  -0.0472 |                  -0.101  |
        """
        return self._per_expiry(
            partial(_volatility_skew_from_solved_volatility, deltas=deltas),
            expiration_dates,
            number_of_expirations,
            rounding,
        )

    @handle_errors
    def get_implied_move(
        self,
        expiration_dates: list[str] | None = None,
        number_of_expirations: int = 4,
        around_earnings: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the move the options market expects up to every expiry: the size of
        the move, in either direction, that the price of the at-the-money straddle
        (buying the call and the put at the strike closest to the current price) prices
        in.

        The implied move is the size of the price move, in either direction, that the options market expects up to
        an expiry. It is read from the at-the-money straddle, buying the call and the put at the strike closest to
        the current price. The straddle pays the absolute move, so its price is the market's expected size of the
        move, regardless of direction.

        The formula for the implied move is as follows:

            - Implied Move = (Call Price + Put Price) / Stock Price
            - Upper Range = Stock Price + Straddle Price
            - Lower Range = Stock Price - Straddle Price
            - Bid Ask Spread = (Call Ask - Call Bid + Put Ask - Put Bid) / Straddle Price

        Where the Straddle Price is the Call Price plus the Put Price. The Upper and Lower Range give the range the
        market expects the price to end in, and the Bid Ask Spread shows how firmly the straddle is quoted.

        Around earnings the first expiry after the next earnings date gives the move the market prices for the
        earnings announcement (an expiry on the announcement day itself settles at that day's close, before an
        announcement made after the close).

        Also known as: expected move, straddle-implied move.

        Data source:
        - Yahoo Finance, option chains (options):
          https://finance.yahoo.com/quote/AAPL/options/
        - FinancialModelingPrep, Earnings Report (earnings):
          https://site.financialmodelingprep.com/developer/docs/stable/earnings-company

        Args:
            expiration_dates (list[str] | None, optional): The expiries to use. Defaults to
                None, the nearest `number_of_expirations` expiries.
            number_of_expirations (int, optional): The number of nearest expiries to use when
                no dates are given, at least 1. Defaults to 4.
            around_earnings (bool, optional): Whether to use the first expiry after the next
                earnings date instead. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per ticker and expiry the Days to Expiration, Straddle Strike,
            Straddle Price, Bid-Ask Spread (as a fraction of the straddle price), Last Trade
            Legs, Implied Move (as a fraction of the price) and the Lower and Upper Price of
            the expected range.

        Notes:
        - The move up to an expiry after earnings also includes the ordinary daily moves
          until then; the closer the expiry is to the announcement, the purer the measure.
        - The prices are the middle of the bid and ask, or the last traded price of an option
          without a two-sided quote that is still held or traded. The Bid-Ask Spread shows
          how firmly the straddle is quoted (NaN when a leg has no two-sided quote) and the
          Last Trade Legs how many of the two legs (0, 1 or 2) are priced from their last
          trade, which can be days or weeks old.
        - A warning names the ticker, expiry and strike when a leg is priced from its last
          trade (with its last trade date and open interest) or when the bid-ask spread is
          wider than half the straddle (above 0.5), as the implied move then may not reflect
          the live market. Outside US market hours Yahoo Finance reports a bid and ask of 0,
          so every leg is priced from its last trade; one warning then names the expiries.
        - The stock price is the price of the underlying quoted with the live option chain
          (Yahoo Finance's regular market price), so both come from the same moment; when
          the chain quotes none, the traded Close of the last historical date is used. The
          risk free rate and dividend yield come from the historical data as well, so
          leave `end_date` at today: a warning is logged when the history ends more than 5
          days before today.
        - The Upper and Lower Range are the Expected Range and the Bid Ask Spread is the Bid-Ask Spread column.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(["AAPL", "NVDA"], api_key="FINANCIAL_MODELING_PREP_KEY")

        toolkit.options.get_implied_move(around_earnings=True)
        ```

        Which returns:

        |      |            | Earnings Date   |   Days to Expiration |   Straddle Strike |   Straddle Price |   Bid-Ask Spread |   Last Trade Legs |   Implied Move |   Lower Price |   Upper Price |
        |:-----|:-----------|:----------------|---------------------:|------------------:|-----------------:|-----------------:|------------------:|---------------:|--------------:|--------------:|
        | AAPL | 2027-02-19 | 2027-02-04      |                   85 |               360 |           36.925 |           0.0447 |                 0 |         0.1038 |       318.655 |       392.505 |
        | NVDA | 2027-03-19 | 2027-02-24      |                  113 |               150 |           38.725 |           0.0374 |                 0 |         0.2594 |       110.575 |       188.025 |
        """
        earnings_dates = None
        if around_earnings:
            if self._earnings_function is None:
                raise InvalidArgumentError(
                    "The earnings dates come from the Toolkit. Please use this method from a "
                    "Toolkit (toolkit.options), pass earnings_function when creating the Options "
                    "class, or set around_earnings=False."
                )
            earnings_dates = self._earnings_function()
            # Each ticker uses the first expiry after its own earnings date.
            expiration_dates = {}
            for ticker in self._tickers:
                earnings_date = earnings_dates.get(ticker)
                if not earnings_date:
                    logger.warning("No upcoming earnings date is known for %s.", ticker)
                    continue
                after = [
                    date
                    for date in options_model.get_option_expiry_dates(ticker)
                    if date > earnings_date
                ]
                if after:
                    expiration_dates[ticker] = [after[0]]
            if not expiration_dates:
                raise ValueError("No expiry after an upcoming earnings date was found.")

        unquoted: list[str] = []
        table = self._per_expiry(
            partial(_implied_move_noting_quotes, unquoted),
            expiration_dates,
            number_of_expirations,
            rounding,
            with_ticker=True,
        )
        if unquoted:
            logger.warning(
                "The option chains of %s have no bid quotes, so their implied moves are priced "
                "from the last trades, which may not reflect the live market. Outside US market "
                "hours Yahoo Finance reports a bid and ask of 0; try again during market hours.",
                ", ".join(unquoted),
            )
        if earnings_dates is not None:
            table.insert(
                0,
                "Earnings Date",
                table.index.get_level_values("Ticker").map(earnings_dates),
            )
        return table

    def _next_earnings_dates(
        self, earnings_dates: str | dict[str, str] | None
    ) -> dict[str, str]:
        """
        The date (YYYY-MM-DD) of the next earnings announcement of every ticker that has one: as
        given, for all tickers or per ticker, or else from the earnings function of the Toolkit.
        """
        if earnings_dates is None:
            if self._earnings_function is None:
                raise InvalidArgumentError(
                    "The earnings dates come from the Toolkit. Please use this method from a "
                    "Toolkit (toolkit.options), pass earnings_function when creating the Options "
                    "class, or give the earnings_dates."
                )
            given = self._earnings_function()
        elif isinstance(earnings_dates, str):
            given = dict.fromkeys(self._tickers, earnings_dates)
        elif isinstance(earnings_dates, dict):
            unknown = [name for name in earnings_dates if name not in self._tickers]
            if unknown:
                raise InvalidArgumentError(
                    f"The earnings_dates name {', '.join(map(str, unknown))}, which are not "
                    f"among the tickers {', '.join(self._tickers)}."
                )
            given = earnings_dates
        else:
            raise InvalidArgumentError(
                "The earnings_dates must be a date (YYYY-MM-DD) or a dictionary with one per "
                f"ticker, not {earnings_dates!r}."
            )

        dates = {}
        for ticker in self._tickers:
            if not given.get(ticker):
                logger.warning(
                    "No upcoming earnings date is known for %s, so it is left out. Give it with "
                    "earnings_dates.",
                    ticker,
                    extra=logger_model.QUALIFIES_ANSWER,
                )
                continue
            date = pd.to_datetime(given[ticker], errors="coerce")
            if pd.isna(date):
                raise InvalidArgumentError(
                    f"The earnings date {given[ticker]!r} of {ticker} is not a date (YYYY-MM-DD)."
                )
            dates[ticker] = date.strftime("%Y-%m-%d")
            if get_days_to_expiration(dates[ticker], self._current_time()) < 0:
                raise InvalidArgumentError(
                    f"The earnings date {dates[ticker]} of {ticker} lies in the past. Give the "
                    "date of the next announcement."
                )
        return dates

    @handle_errors
    def get_earnings_volatility(
        self,
        earnings_dates: str | dict[str, str] | None = None,
        american_option: bool | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate how far the options market expects the stock price to move on the next earnings
        announcement itself, apart from the ordinary moves of the days around it.

        The options that expire after an earnings announcement cost more than their ordinary days explain. The
        implied move of `get_implied_move` contains both, and thus grows with the days up to the expiry. This method
        separates the two, so that the announcements of companies can be compared, also when they are weeks away or
        when the first expiry after them is not close.

        The formula for the earnings volatility is as follows:

            - w(T) = sigma(T)^2 * T
            - Earnings Volatility = sqrt(w_after(t) - w_before(t))
            - Expected Earnings Move = 4 * N(Earnings Volatility / 2) - 2
            - Earnings Share = Earnings Volatility^2 / w(T_1)

        Where $$sigma(T)$$ is the implied volatility at the forward price of the expiry at time T in years, w its variance
        up to that expiry, t the time of the announcement, $$T_1$$ the first expiry after it and N the cumulative standard
        normal distribution. The variance of the ordinary days grows with time and that of the announcement is added at
        once, so w makes a step at t. $$w_before$$ and $$w_after$$ are the lines through w of the two closest expiries before
        and after the announcement, and the difference between them at t is the step.

        Without an expiry before the announcement the ordinary volatility before it is taken equal to the one after,
        which gives the term structure estimator of Dubinsky, Johannes, Kaeck and Seeger (2019):

            - Earnings Volatility = sqrt((sigma(T_1)^2 - sigma(T_2)^2) / (1 / T_1 - 1 / T_2))

        For more information, see the following papers:

        - Dubinsky, A., Johannes, M., Kaeck, A. and Seeger, N.J. (2019). "Option Pricing of Earnings Announcement Risks."
          The Review of Financial Studies, 32(2), 646-687.
        - Leung, T. and Santoli, M. (2014). "Accounting for Earnings Announcements in the Pricing of Equity Options."
          Journal of Financial Engineering, 1(4), 1450031.

        The Volatility After is what the implied volatility of these options falls to after the announcement if nothing
        else changes, known as the volatility crush. Compare the Expected Earnings Move with the price reactions of
        `toolkit.get_earnings_surprise` to see whether the options price a larger move than the company usually makes.

        Also known as: implied earnings move, earnings jump volatility, event volatility, implied event move.

        Data source:
        - Yahoo Finance, option chains (options):
          https://finance.yahoo.com/quote/AAPL/options/
        - FinancialModelingPrep, Earnings Report (earnings):
          https://site.financialmodelingprep.com/developer/docs/stable/earnings-company

        Args:
            earnings_dates (str | dict[str, str] | None, optional): The date of the next announcement
                (YYYY-MM-DD), one for all tickers or a dictionary with one per ticker. Another event,
                such as a court ruling or a trial result, works as well. Defaults to None, which
                retrieves the next earnings date of every ticker.
            american_option (bool | None, optional): Whether the options can be exercised early.
                Defaults to None, which is False for an index (a ticker that starts with ^, other
                than ^OEX) and True for the others.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per ticker the Earnings Date, the Days to Earnings, the Earnings Volatility and
            Expected Earnings Move (not per year), the first Expiration after the announcement and its
            At-the-Money Volatility, the ordinary Volatility Before and Volatility After the announcement
            (per year), the Earnings Share of the variance up to that expiration, and the number of
            Expiries used.

        Raises:
            InvalidArgumentError: If an earnings date is not a date, lies in the past or belongs to
                another ticker, or if no dates are given and there is no source for them.

        Notes:
        - The announcement is placed at the close of its date. One before the opening moves the price that same day,
          which hardly matters as both lines are read at the same time. An expiry on the date itself is not used,
          as it is unknown whether it includes the announcement.
        - An unconfirmed date that is off by more than the days to the next expiry puts expiries on the wrong side of the
          announcement, and the result is then wrong as well. A Volatility After far above the Volatility
          Before can show that the options expect the announcement later.
        - Any other event between the closest expiries on both sides, such as a decision on interest rates, counts as
          part of the step.
        - Expiries more than 60 days after the announcement are left out as they can contain the next one, and those
          before it with fewer than 5 days left as well. With one expiry after the announcement the ordinary
          volatility before it is used on both sides.
        - The volatilities are risk-neutral and include any premium that buyers of these options pay.
        - The volatility is NaN, with a warning, when the variance makes no upward step at the announcement. For a small
          expected move the noise in the quotes can be larger than the step.
        - Outside US market hours Yahoo Finance can report a bid and ask of 0, and the values are NaN.
        - Related measures: `get_implied_move`, `get_implied_volatility_term_structure`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(["JPM", "NVDA"], api_key="FINANCIAL_MODELING_PREP_KEY")

        toolkit.options.get_earnings_volatility(
            earnings_dates={"JPM": "2027-01-14", "NVDA": "2027-02-24"}
        )
        ```

        Which returns:

        | Ticker   | Earnings Date   |   Days to Earnings |   Earnings Volatility |   Expected Earnings Move | Expiration   |   At-the-Money Volatility |   Volatility Before |   Volatility After |   Earnings Share |   Expiries |
        |:---------|:----------------|-------------------:|----------------------:|-------------------------:|:-------------|--------------------------:|--------------------:|-------------------:|-----------------:|-----------:|
        | JPM      | 2027-01-14      |                 14 |                0.0451 |                   0.036  | 2027-01-15   |                    0.3123 |              0.2212 |             0.1914 |           0.507  |          3 |
        | NVDA     | 2027-02-24      |                 55 |                0.0862 |                   0.0687 | 2027-03-19   |                    0.5257 |              0.4907 |             0.4623 |           0.1258 |          4 |
        """
        dates = self._next_earnings_dates(earnings_dates)
        now = self._current_time()
        expirations: dict[str, list[str]] = {}
        for ticker, earnings_date in dates.items():
            available = options_model.get_option_expiry_dates(ticker)
            limit = pd.Timestamp(earnings_date) + pd.Timedelta(
                days=_MAXIMUM_DAYS_AFTER_EARNINGS
            )
            before = [
                date
                for date in available
                if date < earnings_date
                and get_days_to_expiration(date, now) >= _MINIMUM_DAYS_BEFORE_EARNINGS
            ]
            after = [
                date
                for date in available
                if date > earnings_date and pd.Timestamp(date) <= limit
            ]
            nearest = earnings_volatility_model.EXPIRIES_PER_SIDE
            expirations[ticker] = before[-nearest:] + after[:nearest]
        if not expirations:
            raise ValueError("No upcoming earnings date is known for these tickers.")

        # Per ticker and expiry the time to expiration and the volatility. The clock runs on between
        # the expiries, so an expiry is found by its date.
        volatilities: dict[str, dict[str, tuple[float, float]]] = {
            name: {} for name in expirations
        }

        def at_the_money(
            ticker, expiration_date, calls, puts, stock_price, time, rate, _
        ) -> pd.Series:
            forward, smile = self._forward_and_volatility(
                ticker,
                expiration_date,
                calls,
                puts,
                stock_price,
                time,
                rate,
                _is_american(ticker, american_option),
            )
            if not smile.empty and smile.index[0] <= forward <= smile.index[-1]:
                level = np.interp(
                    np.log(forward),
                    np.log(smile.index.to_numpy(dtype=float)),
                    smile.to_numpy(),
                )
                volatilities[ticker][expiration_date] = (time, float(level))
            return pd.Series(dtype=float)

        self._per_expiry(at_the_money, expirations, 1, None, with_ticker=True)

        rows = {}
        for ticker, earnings_date in dates.items():
            # Without any expiry, such as a portfolio; `_expiries` says so.
            if not options_model.get_option_expiry_dates(ticker):
                continue
            time_to_earnings = max(get_time_to_expiration(earnings_date, now), 0.0)
            quoted = pd.Series(dict(volatilities[ticker].values()), dtype=float)
            terms = earnings_volatility_model.get_earnings_volatility_terms(
                quoted, time_to_earnings
            )
            first = next(
                (
                    date
                    for date in expirations[ticker]
                    if date > earnings_date and date in volatilities[ticker]
                ),
                None,
            )
            if np.isnan(terms["Earnings Volatility"]):
                logger.warning(
                    "The options of %s give no earnings volatility for %s: %s.",
                    ticker,
                    earnings_date,
                    (
                        "their variance makes no upward step on that date, so the date may be "
                        "wrong or the expected move too small for the quotes to show"
                        if first is not None and terms["Expiries"] > 1
                        else "too few expiries around that date could be retrieved with a bid on "
                        "their options. Outside US market hours Yahoo Finance can report a bid and "
                        "ask of 0; try again during market hours"
                    ),
                    extra=logger_model.QUALIFIES_ANSWER,
                )
            row = terms.astype(object)
            row["Earnings Date"] = earnings_date
            row["Days to Earnings"] = float(get_days_to_expiration(earnings_date, now))
            row["Expiration"] = first
            rows[ticker] = row

        table = pd.DataFrame(rows).T[
            [
                "Earnings Date",
                "Days to Earnings",
                "Earnings Volatility",
                "Expected Earnings Move",
                "Expiration",
                "At-the-Money Volatility",
                "Volatility Before",
                "Volatility After",
                "Earnings Share",
                "Expiries",
            ]
        ]
        table.index.name = "Ticker"
        numbers = table.columns.difference(["Earnings Date", "Expiration"])
        table[numbers] = apply_rounding(
            table[numbers].astype(float),
            rounding if rounding is not None else self._rounding,
        )
        return table

    def _constant_maturity_terms(
        self, ticker: str, days: int
    ) -> list[tuple[str, pd.DataFrame, pd.DataFrame, float, float]]:
        """
        The near and next term around `days` that the Cboe VIX and SKEW methodologies
        interpolate between: per term the expiration date, calls, puts, time to expiration
        and risk free rate. The terms have at least `MINIMUM_DAYS` to expiration.
        """
        now = self._current_time()
        usable = [
            date
            for date in options_model.get_option_expiry_dates(ticker)
            if get_days_to_expiration(date, now) >= market_metrics_model.MINIMUM_DAYS
        ]
        if len(usable) < 2:  # noqa: PLR2004
            raise ValueError(
                f"{ticker} has too few expiries to interpolate to {days} days."
            )

        # Beyond the furthest expiry there is nothing to interpolate towards, and holding
        # the last expiry's value would present it as the value of a longer span.
        if days > get_days_to_expiration(usable[-1], now):
            raise ValueError(
                f"The longest usable expiry of {ticker} is {usable[-1]} "
                f"({get_days_to_expiration(usable[-1], now)} days), shorter than days={days}."
            )

        # A target shorter than the nearest usable expiry is extrapolated from the two
        # nearest terms, as the Cboe does when no expiry lies before the 30 days.
        near_candidates = [
            date for date in usable if get_days_to_expiration(date, now) <= days
        ]
        near = near_candidates[-1] if near_candidates else usable[0]
        following = [date for date in usable if date > near]
        next_term = following[0] if following else near

        terms = []
        for date in (near, next_term):
            calls, puts, _, time, rate, _ = self._expiry_inputs(ticker, date)
            # A ValueError reaches the per-ticker warning, so the other tickers still answer.
            if calls.empty or puts.empty:
                raise ValueError(f"{ticker} has no option chain for {date}.")
            # Without bids on both sides of the forward there is no strip (the Cboe methodology selects the strikes on their bids). The last traded prices are no substitute: they are of different moments of the session, so put-call parity and the tails no longer agree.  # noqa: E501
            strip, _ = market_metrics_model.get_model_free_strip(
                calls, puts, time, rate
            )
            if strip.empty:
                raise ValueError(
                    f"{ticker} has no bid quotes for its {date} options to build the strip from. "
                    "Outside US market hours Yahoo Finance reports a bid and ask of 0; try again "
                    "during market hours."
                )
            terms.append((date, calls, puts, time, rate))
        return terms

    def _model_free_volatility(self, ticker: str, days: int) -> pd.Series:
        """The constant-maturity model-free implied volatility of one ticker."""
        near, following = self._constant_maturity_terms(ticker, days)
        near_date, near_calls, near_puts, near_time, near_rate = near
        next_date, next_calls, next_puts, next_time, next_rate = following
        near_variance, forward = market_metrics_model.get_model_free_variance(
            near_calls, near_puts, near_time, near_rate
        )
        next_variance, _ = market_metrics_model.get_model_free_variance(
            next_calls, next_puts, next_time, next_rate
        )
        # The interpolation weighs the terms by the same time to expiration as the
        # variance, in days with the fraction of the day left (the Cboe counts minutes).
        volatility = market_metrics_model.get_constant_maturity_volatility(
            near_variance, near_time * 365, next_variance, next_time * 365, days
        )
        return pd.Series(
            {
                "Near-Term Expiration": near_date,
                "Next-Term Expiration": next_date,
                "Near-Term Volatility": (
                    np.sqrt(near_variance) if near_variance > 0 else np.nan
                ),
                "Next-Term Volatility": (
                    np.sqrt(next_variance) if next_variance > 0 else np.nan
                ),
                "Forward Price": forward,
                "Model-Free Implied Volatility": volatility,
            }
        )

    @handle_errors
    def get_model_free_implied_volatility(
        self,
        days: int = 30,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the model-free implied volatility with the Cboe VIX methodology, for
        any ticker with listed options: the volatility the options market expects over
        the coming days, without a pricing model.

        Model-free implied volatility is the volatility the options market expects over a coming period, read from
        option prices without a pricing model. Rather than inverting a model such as Black-Scholes for one option,
        it reads the expected variance directly from the prices of out-of-the-money options across all strikes,
        weighted by 1/K², for the two expiries around the target maturity, and interpolates their variances to a
        constant maturity. This is the methodology of the Cboe Volatility Index (VIX).

        The formula for the model-free implied volatility is as follows:

            - sigma^2 = 2 / T * sum(i=1..n, Delta K_i / K_i^2 * exp(R * T) * Q(K_i)) - 1 / T * (F / K_0 - 1)^2
            - Volatility = sqrt(Variance(`days`))

        Where T is the time to expiration in years, $$K_i$$ the strike of the i-th out-of-the-money option, $$Delta K_i$$
        the interval between the strikes around it, $$Q(K_i)$$ the midpoint of its bid and ask, R the continuously
        compounded risk free rate, F the forward price and $$K_0$$ the first strike at or below the forward price. The
        variance of the two expiries is interpolated at the target number of days.

        Applied to the S&P 500 index options ("^SPX") over 30 days it approximates the VIX,
        which differs in that the Cboe counts the time to expiry in
        minutes, uses Treasury rates for each expiry and the Friday expiries between 23 and
        37 days away. For a single stock it gives the equivalent volatility index.

        For more information, see the following papers:

        - Cboe Global Markets (2023). "Cboe Volatility Index (VIX) White Paper."
        - Britten-Jones, M. and Neuberger, A. (2000). "Option Prices, Implied Price
          Processes, and Stochastic Volatility." The Journal of Finance, 55(2), 839-866.

        Also known as: MFIV, VIX-style implied volatility.

        Args:
            days (int, optional): The constant maturity in calendar days, at least 1. Defaults to 30.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per ticker the Near-Term and Next-Term Expiration and Volatility,
            the Forward Price and the Model-Free Implied Volatility (annualized, as a
            decimal).

        Notes:
        - Options without a bid are left out of the strip, as in the Cboe method. Outside
          market hours Yahoo Finance reports a bid and ask of 0, so a ValueError names the
          ticker and expiry. Last traded prices are not used instead: they are of different
          moments of the session, so put-call parity and the tails no longer agree.
        - A target shorter than the nearest usable expiry (at least 7 days away) is
          extrapolated from the two nearest terms, as in the Cboe method. A target beyond
          the longest usable expiry raises a ValueError naming the ticker and that expiry,
          since there is no later term to interpolate towards.
        - The time to each expiry runs from the current time to 16:00 New York time on the
          expiration date, in minutes over the 525,600 minutes of a year as in the Cboe method, and
          the variance of a term and its weight in the interpolation use that same time.
        - The risk free rate comes from the historical data, so leave `end_date` at today: a
          warning is logged when the history ends more than 5 days before today.
        - Variance(days) in the formula is the variance interpolated between the two expiries at the days
          argument.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(["^SPX", "AAPL"], api_key="FINANCIAL_MODELING_PREP_KEY")

        toolkit.options.get_model_free_implied_volatility()
        ```

        Which returns:

        |      | Near-Term Expiration   | Next-Term Expiration   |   Near-Term Volatility |   Next-Term Volatility |   Forward Price |   Model-Free Implied Volatility |
        |:-----|:-----------------------|:-----------------------|-----------------------:|-----------------------:|----------------:|--------------------------------:|
        | ^SPX | 2026-12-16             | 2026-12-17             |                 0.2274 |                 0.2284 |        7436.64  |                          0.2276 |
        | AAPL | 2026-12-11             | 2026-12-18             |                 0.2655 |                 0.2724 |         353.871 |                          0.2709 |
        """
        validate_window("days", days)
        self._warn_if_history_is_stale("the risk free rate comes from that date")
        rows, errors = {}, []
        for ticker in self._tickers:
            try:
                rows[ticker] = self._model_free_volatility(ticker, days)
            except ValueError as error:
                logger.warning("%s", error)
                errors.append(str(error))

        if not rows:
            raise ValueError(
                "No model-free implied volatility could be calculated. "
                + " ".join(errors)
            )

        table = pd.DataFrame(rows).T
        numeric = table.columns.drop(["Near-Term Expiration", "Next-Term Expiration"])
        table[numeric] = apply_rounding(
            table[numeric].astype(float),
            rounding if rounding is not None else self._rounding,
        )
        return table

    @handle_errors
    def get_volatility_risk_premium(
        self,
        days: int = 30,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the volatility risk premium: the model-free implied volatility over the
        coming days minus the volatility the stock actually realized over the same span
        in the past, and the same in variance units.

        The volatility risk premium is the gap between the volatility the options market prices in and the
        volatility the stock actually delivers. Implied volatility usually exceeds realized volatility (Carr and
        Wu, 2009), a premium investors pay for protection and option sellers earn. A premium that turns negative
        means the market prices less movement than it has just seen.

        The formula for the volatility risk premium is as follows:

            - Realized Volatility = std(Return) * sqrt(252)
            - Volatility Risk Premium = Implied Volatility - Realized Volatility
            - Variance Risk Premium = Implied Volatility^2 - Realized Volatility^2

        Where Implied Volatility is the model-free implied volatility and $$std(Return)$$ the standard deviation of
        the daily returns over the same number of calendar days in the past.

        Both compare the implied figure with the realized one of the past, which is known
        today, as Bollerslev, Tauchen and Zhou (2009) do. Carr and Wu (2009) measure the
        premium after the fact instead: the variance realized over the coming days minus
        the variance swap rate, which is negative on average.

        For more information, see the following papers:

        - Bollerslev, T., Tauchen, G. and Zhou, H. (2009). "Expected Stock Returns and
          Variance Risk Premia." The Review of Financial Studies, 22(11), 4463-4492.
        - Carr, P. and Wu, L. (2009). "Variance Risk Premiums." The Review of Financial
          Studies, 22(3), 1311-1341.

        Also known as: VRP, variance risk premium.

        Args:
            days (int, optional): The horizon in calendar days of both volatilities, at least 1.
                Defaults to 30.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per ticker the Implied Volatility, Realized Volatility, Volatility
            Risk Premium, Variance Risk Premium and the ratio of implied to realized
            volatility.

        Notes:
        - The realized volatility covers the last `days` calendar days of the historical
          data, while the implied volatility comes from the live option chains. Leave
          `end_date` at today so both describe the same moment: a warning is logged when the
          history ends more than 5 days before today.
        - A `days` beyond the longest usable expiry raises a ValueError, see
          `get_model_free_implied_volatility`.
        - The realized volatility is the standard deviation of the daily returns over the last days calendar days,
          annualized with the square root of 252.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(["QQQ", "AAPL", "TSLA"], api_key="FINANCIAL_MODELING_PREP_KEY")

        toolkit.options.get_volatility_risk_premium()
        ```

        Which returns:

        |      |   Implied Volatility |   Realized Volatility |   Volatility Risk Premium |   Variance Risk Premium |   Implied to Realized Ratio |
        |:-----|---------------------:|----------------------:|--------------------------:|------------------------:|----------------------------:|
        | QQQ  |               0.3272 |                0.3555 |                   -0.0283 |                 -0.0193 |                      0.9203 |
        | AAPL |               0.2709 |                0.2745 |                   -0.0036 |                 -0.002  |                      0.9867 |
        | TSLA |               0.5498 |                0.5943 |                   -0.0445 |                 -0.0509 |                      0.9251 |
        """
        validate_window("days", days)
        self._warn_if_history_is_stale(
            "the realized volatility covers the days up to that date instead of the days "
            "up to today, and the risk free rate comes from that date"
        )
        rows, errors = {}, []
        for ticker in self._tickers:
            try:
                implied = float(
                    self._model_free_volatility(ticker, days)[
                        "Model-Free Implied Volatility"
                    ]
                )
            except ValueError as error:
                logger.warning("%s", error)
                errors.append(str(error))
                continue
            returns = self._daily_historical["Return"][ticker].dropna()
            dates = to_period_index(returns.index).to_timestamp()
            recent = returns[dates > dates.max() - pd.Timedelta(days=days)]
            realized = float(recent.std() * np.sqrt(252))
            rows[ticker] = {
                "Implied Volatility": implied,
                "Realized Volatility": realized,
                "Volatility Risk Premium": implied - realized,
                "Variance Risk Premium": implied**2 - realized**2,
                "Implied to Realized Ratio": (
                    implied / realized if realized > 0 else np.nan
                ),
            }

        if not rows:
            raise ValueError(
                "No volatility risk premium could be calculated. " + " ".join(errors)
            )

        return apply_rounding(
            pd.DataFrame(rows).T, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_risk_neutral_moments(
        self,
        expiration_dates: list[str] | None = None,
        number_of_expirations: int = 4,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the risk-neutral (option-implied) volatility, skewness and kurtosis of
        the log return up to every expiry: the shape of the return distribution that the
        option prices imply, with the method of Bakshi, Kapadia and Madan (2003).

        The risk-neutral moments describe the shape of the return distribution that option prices imply. Any
        payoff can be built from a position in the underlying and a strip of out-of-the-money options (Carr and
        Madan, 2001), so the prices of the quadratic, cubic and quartic contracts on the log return follow from the
        option prices, and with them the volatility, skewness and kurtosis the market prices in, without a pricing
        model.

        The formula for the risk-neutral moments is as follows:

            - V = sum(i=1..n, 2 * (1 - y_i) * Q(K_i) * Delta K_i / K_i^2)
            - W = sum(i=1..n, (6 * y_i - 3 * y_i^2) * Q(K_i) * Delta K_i / K_i^2)
            - X = sum(i=1..n, (12 * y_i^2 - 4 * y_i^3) * Q(K_i) * Delta K_i / K_i^2)
            - mu = F / K_0 - 1 - exp(r * T) * V / 2 - exp(r * T) * W / 6 - exp(r * T) * X / 24
            - Skewness = (exp(r * T) * W - 3 * mu * exp(r * T) * V + 2 * mu^3) / (exp(r * T) * V - mu^2)^(3 / 2)
            - Kurtosis = (exp(r * T) * X - 4 * mu * exp(r * T) * W + 6 * exp(r * T) * mu^2 * V - 3 * mu^4) /
              (exp(r * T) * V - mu^2)^2
            - Volatility = sqrt((exp(r * T) * V - mu^2) / T)
            - Expected Log Return = mu - ln(F / K_0)

        Where $$R = ln(S_T / K_0)$$ is the log return, $$y_i = ln(K_i / K_0)$$, $$K_i$$, $$Q(K_i)$$ and $$Delta K_i$$ the
        strikes, prices and intervals of the VIX methodology, F the forward price, $$K_0$$ the first strike at or below
        it, r the continuously compounded risk free rate and T the time to expiration in years. V, W and X are the prices
        of the quadratic, cubic and quartic contracts and the Expected Log Return is $$E(ln(S_T / F))$$.

        A negative skewness means the options price a larger chance of a fall than of a rise of the same size; a
        kurtosis above 3 means fatter tails than a normal distribution.

        For more information, see the following papers:

        - Bakshi, G., Kapadia, N. and Madan, D. (2003). "Stock Return Characteristics, Skew
          Laws, and the Differential Pricing of Individual Equity Options." The Review of
          Financial Studies, 16(1), 101-143.
        - Carr, P. and Madan, D. (2001). "Optimal Positioning in Derivative Securities."
          Quantitative Finance, 1(1), 19-37.
        - Cboe Global Markets (2023). "Cboe Volatility Index (VIX) White Paper."

        Also known as: BKM moments, option-implied moments.

        Args:
            expiration_dates (list[str] | None, optional): The expiries to use. Defaults to
                None, the nearest `number_of_expirations` expiries.
            number_of_expirations (int, optional): The number of nearest expiries to use when
                no dates are given, at least 1. Defaults to 4.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per ticker and expiry the Days to Expiration, Forward Price,
            Expected Log Return (relative to the forward price, over the time to
            expiration), Volatility (annualized), Skewness and Kurtosis of the log return.

        Notes:
        - The sums approximate the integrals over the strikes, so the moments depend on how
          finely the strikes are spaced and how far they reach into the tails; the kurtosis is
          the most sensitive. On a Black-Scholes chain (20% volatility, 30 days) with strikes
          from 50% to 150% of the price, the kurtosis is within 0.031 of the normal value of 3
          (and the skewness within 0.001 of 0) for strikes 1% of the price apart, and within
          0.001 for strikes 0.1% apart; strikes from 10% to 190% give the same values, as the
          options beyond 50% and 150% are worth almost nothing. The reach matters when the
          strip ends within a few standard deviations of the price: from 80% to 120% (3.5
          standard deviations) the kurtosis is 0.008 low at the finest spacing.
        - Prices are the middle of the bid and ask, or the last price of an option with
          volume or open interest when there is no two-sided quote. Outside market hours,
          when bids are missing, an expiry has no strip and its moments are NaN.
        - The time to each expiry runs from the current time to 16:00 New York time on the
          expiration date, in minutes over the 525,600 minutes of a year. The risk free rate
          comes from the historical data, so leave `end_date` at today: a warning is logged
          when the history ends more than 5 days before today.
        - The integrals of the paper are discretised as in the Cboe VIX methodology: the forward price F follows from
          put-call parity at the strike where call and put prices are closest, $$K_0$$ is the first strike at or below it,
          $$Q(K_i)$$ is the put price below $$K_0$$, the call price above and their average at $$K_0$$, and $$Delta K_i$$
          is half the distance between the neighbouring strikes (the distance to the one neighbour at the ends). Puts and
          calls are added away from $$K_0$$ while they have a bid, up to two consecutive strikes without one.
        - The paper expands around the spot price without dividends (F / S = e^(rT)); the expansion around $$K_0$$
          keeps the replication exact and takes in dividends through the forward price, and leaves the skewness and
          kurtosis unchanged.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(["^SPX", "AAPL"], api_key="FINANCIAL_MODELING_PREP_KEY")

        toolkit.options.get_risk_neutral_moments(
            number_of_expirations=3, show_columns=["Volatility", "Skewness", "Kurtosis"]
        )
        ```

        Which returns:

        |      |            |   Volatility |   Skewness |   Kurtosis |
        |:-----|:-----------|-------------:|-----------:|-----------:|
        | ^SPX | 2026-11-19 |       0.2852 |    -0.9794 |    10.6888 |
        | ^SPX | 2026-11-20 |       0.2745 |    -2.5062 |    28.0073 |
        | ^SPX | 2026-11-23 |       0.2381 |    -3.069  |    41.0756 |
        | AAPL | 2026-11-20 |       0.3401 |    -1.4245 |    12.0253 |
        | AAPL | 2026-11-23 |       0.2615 |    -1.4104 |     9.5121 |
        | AAPL | 2026-11-25 |       0.2763 |    -1.4946 |     8.8768 |
        """

        return self._per_expiry(
            lambda calls, puts, _, time, rate, *__: market_metrics_model.get_chain_risk_neutral_moments(
                calls, puts, time, rate
            ),
            expiration_dates,
            number_of_expirations,
            rounding,
        )

    def _skew_index(self, ticker: str, days: int) -> pd.Series:
        """The constant-maturity Cboe SKEW-style index of one ticker."""
        terms = {}
        for label, (date, calls, puts, time, rate) in zip(
            ("Near-Term", "Next-Term"),
            self._constant_maturity_terms(ticker, days),
            strict=True,
        ):
            strip, forward = market_metrics_model.get_model_free_strip(
                calls, puts, time, rate
            )
            skewness = market_metrics_model.get_cboe_skewness(
                strip.index.to_numpy(dtype=float),
                strip["Call Price"].to_numpy(),
                strip["Put Price"].to_numpy(),
                forward,
                rate,
                time,
            )
            # The weights use the time to expiration in days with the fraction of the day
            # left, proportional to the minutes the Cboe counts.
            terms[label] = (date, skewness, forward, time * 365)

        near_date, near_skewness, forward, near_days = terms["Near-Term"]
        next_date, next_skewness, _, next_days = terms["Next-Term"]
        skewness, index = market_metrics_model.get_skew_index(
            near_skewness, near_days, next_skewness, next_days, days
        )
        return pd.Series(
            {
                "Near-Term Expiration": near_date,
                "Next-Term Expiration": next_date,
                "Near-Term Skewness": near_skewness,
                "Next-Term Skewness": next_skewness,
                "Forward Price": forward,
                "Skewness": skewness,
                "SKEW Index": index,
            }
        )

    @handle_errors
    def get_skew_index(
        self,
        days: int = 30,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate a SKEW index with the Cboe SKEW Index methodology, for any ticker with
        listed options: the risk-neutral skewness S of the log return over the coming
        days, read from the prices of out-of-the-money options and expressed as
        100 - 10 S.

        The SKEW index measures the tail risk the options market prices in: the risk-neutral skewness of the log
        return, read from the prices of out-of-the-money options and expressed on a scale on which 100 is a
        symmetric distribution. The higher the index, the more the options price a large fall.

        The formula for the skewness of each expiry is as follows:

            - P_1 = -exp(r * T) * sum(i=1..n, Q(K_i) * Delta K_i / K_i^2) + epsilon_1
            - P_2 = exp(r * T) * sum(i=1..n, 2 * (1 - y_i) * Q(K_i) * Delta K_i / K_i^2) + epsilon_2
            - P_3 = exp(r * T) * sum(i=1..n, 3 * (2 * y_i - y_i^2) * Q(K_i) * Delta K_i / K_i^2) + epsilon_3
            - epsilon_1 = -(1 + ln(F_0 / K_0) - F_0 / K_0)
            - epsilon_2 = 2 * ln(K_0 / F_0) * (F_0 / K_0 - 1) + ln(K_0 / F_0)^2
            - epsilon_3 = 3 * ln(K_0 / F_0)^2 * (ln(K_0 / F_0) / 3 - 1 + F_0 / K_0)
            - S = (P_3 - 3 * P_1 * P_2 + 2 * P_1^3) / (P_2 - P_1^2)^(3 / 2)

        Where $$R = ln(S_T / F_0)$$ is the log return, $$y_i = ln(K_i / F_0)$$, $$K_i$$, $$Q(K_i)$$ and $$Delta K_i$$ the
        strikes, prices and intervals of the VIX methodology, $$P_1$$, $$P_2$$ and $$P_3$$ the prices of R, $$R^2$$ and
        $$R^3$$, $$F_0$$ the forward price, $$K_0$$ the first strike at or below it, r the continuously compounded risk
        free rate and T the time to expiration in years. The epsilon terms correct for the expansion around the forward
        price $$F_0$$ while the puts and calls are split at $$K_0$$.

        The formula over the near and next term around the target number of days is as follows:

            - w = (T_next - T_days) / (T_next - T_near)
            - Skewness = w * S_near + (1 - w) * S_next
            - SKEW Index = 100 - 10 * Skewness

        Where $$T_near$$ and $$T_next$$ are the times to the near and next expiry and $$T_days$$ the target time. Unlike
        the variance of the VIX, the skewness is interpolated linearly in time. Applied to the S&P 500 index options
        ("^SPX") over 30 days it approximates the Cboe SKEW Index, which uses the Cboe's own quotes and Treasury bill
        rates per expiry.

        For more information, see the following papers:

        - Cboe Global Markets (2010). "The Cboe SKEW Index - SKEW." White paper.
        - Bakshi, G., Kapadia, N. and Madan, D. (2003). "Stock Return Characteristics, Skew
          Laws, and the Differential Pricing of Individual Equity Options." The Review of
          Financial Studies, 16(1), 101-143.

        The SKEW index reads against 100, the value of a symmetric distribution: each 10 points above it is a risk-
        neutral skewness of one unit below zero. Because it is read from out-of-the-money options over the constant
        maturity (30 days by default), it prices tail risk and is not a forecast of a crash. Compare it over time for
        the same ticker, since each ticker's options have their own skew.

        Also known as: SKEW index.

        Args:
            days (int, optional): The constant maturity in calendar days, at least 1. Defaults to 30.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per ticker the Near-Term and Next-Term Expiration and Skewness, the
            Forward Price of the near term, the Skewness at `days` and the SKEW Index.

        Notes:
        - The skewness depends on how far the strikes reach into the tails, so a stock with
          few listed strikes shows a SKEW closer to 100 than its options imply.
        - A target shorter than the nearest usable expiry (at least 7 days away) is
          extrapolated from the two nearest terms, as in the Cboe method. A target beyond
          the longest usable expiry raises a ValueError naming the ticker and that expiry.
        - Outside market hours (at the weekend) Yahoo Finance reports a bid and ask of 0, so
          a ValueError names the ticker and expiry instead of a NaN index. Last traded
          prices are not used: they are of different moments of the session, which gives a
          forward price and tails that do not agree (for ^SPX a skewness of -12 on a Sunday).
        - The near and next term are the expiries just before and after `days` (at least 7
          days away), whichever weekday they expire on. The Cboe VIX only uses the SPX
          options that expire on a Friday, more than 23 and less than 37 days away, so for
          ^SPX the terms can be daily expiries with fewer strikes than the Cboe's.
        - The time to each expiry runs from the current time to 16:00 New York time on the
          expiration date, in minutes over the 525,600 minutes of a year. The risk free rate
          comes from the historical data, so leave `end_date` at today: a warning is logged
          when the history ends more than 5 days before today.
        - The terms, the forward price, $$K_0$$ and the strikes used are those of the VIX methodology (see
          `get_model_free_implied_volatility`), as the white paper prescribes. $$epsilon_2$$ holds the full
          $$ln(K_0 / F_0)^2$$ of the expansion of $$R^2$$ around $$K_0$$, where the white paper prints half of it (see
          `market_metrics_model.get_cboe_skewness`); for index options the difference is negligible.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(["^SPX", "AAPL"], api_key="FINANCIAL_MODELING_PREP_KEY")

        toolkit.options.get_skew_index(
            show_columns=["Near-Term Expiration", "Next-Term Expiration", "Skewness", "SKEW Index"]
        )
        ```

        Which returns:

        |      | Near-Term Expiration   | Next-Term Expiration   |   Skewness |   SKEW Index |
        |:-----|:-----------------------|:-----------------------|-----------:|-------------:|
        | ^SPX | 2026-12-18             | 2026-12-21             |    -4.2626 |      142.626 |
        | AAPL | 2026-12-18             | 2026-12-24             |    -1.7288 |      117.288 |
        """
        validate_window("days", days)
        self._warn_if_history_is_stale("the risk free rate comes from that date")
        rows, errors = {}, []
        for ticker in self._tickers:
            try:
                rows[ticker] = self._skew_index(ticker, days)
            except ValueError as error:
                logger.warning("%s", error)
                errors.append(str(error))

        if not rows:
            raise ValueError("No SKEW index could be calculated. " + " ".join(errors))

        table = pd.DataFrame(rows).T
        numeric = table.columns.drop(["Near-Term Expiration", "Next-Term Expiration"])
        table[numeric] = apply_rounding(
            table[numeric].astype(float),
            rounding if rounding is not None else self._rounding,
        )
        return table

    @handle_errors
    def get_variance_swap(
        self,
        expiration_dates: list[str] | None = None,
        number_of_expirations: int = 4,
        strike: float | None = None,
        trade_date: str | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the fair strike of a variance swap up to every expiry from the option
        chain: the variance at which a swap on the stock's realized variance is worth
        nothing today, replicated with the discrete strike weights of Demeterfi, Derman,
        Kamal and Zou (1999), and with a strike the value of a swap, also of one traded
        in the past.

        A variance swap pays the variance the stock realizes up to maturity minus the strike agreed at the start.
        Its fair strike is the variance at which the swap is worth nothing today: the price of a portfolio of
        out-of-the-money options that replicates the log contract, whose payoff grows with the realized variance
        whatever the path. Once traded, the swap's value follows from the variance realized so far and the fair
        variance of the time that remains.

        The formula for the variance swap is as follows:

            - f(S) = 2 / T * ((S - S_star) / S_star - ln(S / S_star))
            - w(K_0) = (f(K_1) - f(K_0)) / abs(K_1 - K_0)
            - w(K_i) = (f(K_{i+1}) - f(K_i)) / abs(K_{i+1} - K_i) - sum(j=0..i-1, w(K_j))
            - Fair Variance = 2 / T * (ln(F / S_star) - (F / S_star - 1)) +
              exp(r * T) * (sum(p=1..n_p, w(K_p) * P(K_p)) + sum(c=1..n_c, w(K_c) * C(K_c)))
            - Fair Volatility = sqrt(Fair Variance)
            - Realized Variance = 252 / m * sum(i=1..m, ln(S_i / S_{i-1})^2)
            - Value = exp(-r * (T - t)) * (t / T * Realized Variance + (T - t) / T * Fair Variance - `strike`^2)

        Where the weight $$w(K_i)$$ of each strike is the change in the slope of f at $$K_i$$, with f linear between the
        strikes, F the forward price and $$S_star = K_0$$ the boundary strike, the highest strike at or below it, both
        from put-call parity as in the Cboe VIX methodology, $$P(K_p)$$ the $$n_p$$ puts below $$S_star$$ and $$C(K_c)$$
        the $$n_c$$ calls above it, r the continuously compounded risk free rate, T the time to expiration in years, t the
        time since the trade date, m the number of returns since the trade date and strike the swap's strike.

        For more information, see the following papers:

        - Demeterfi, K., Derman, E., Kamal, M. and Zou, J. (1999). "More Than You Ever Wanted
          to Know About Volatility Swaps." Goldman Sachs Quantitative Strategies Research
          Notes.
        - Carr, P. and Madan, D. (1998). "Towards a Theory of Volatility Trading." In Volatility:
          New Estimation Techniques for Pricing Derivatives, Risk Books, 417-427.

        The fair strike is an annualized variance, and its square root is the volatility the options price for the whole
        period. Compare it with the variance the stock realized over the same dates, not with one point of implied
        volatility. The value is for the buyer of variance, and it is positive when the realized variance so far,
        weighted with the fair variance of the time left, is above the strike. The strike is a volatility that the value
        squares, so pass the volatility, not the variance.

        Also known as: variance strike, fair variance strike.

        Referenced against:
        - QuantLib, ReplicatingVarianceSwapEngine: https://www.quantlib.org/reference/class_quant_lib_1_1_replicating_variance_swap_engine.html
        - FinancePy, EquityVarianceSwap.fair_strike: https://github.com/domokane/FinancePy/blob/V1.1.2/financepy/products/equity/equity_variance_swap.py#L102
        - FinancePy, EquityVarianceSwap.value: https://github.com/domokane/FinancePy/blob/V1.1.2/financepy/products/equity/equity_variance_swap.py#L61

        Shares similar logic:
        - QuantLib, VarianceSwap: https://www.quantlib.org/reference/class_quant_lib_1_1_variance_swap.html

        Args:
            expiration_dates (list[str] | None, optional): The expiries to use, the maturities
                of the swaps. Defaults to None, the nearest `number_of_expirations` expiries.
            number_of_expirations (int, optional): The number of nearest expiries to use when
                no dates are given, at least 1. Defaults to 4.
            strike (float | None, optional): The volatility strike of the swap as a decimal
                (0.25 for 25%), whose square is the variance strike. Defaults to None, which
                gives the fair strike only.
            trade_date (str | None, optional): The date the swap was traded, whose returns
                since then count towards the realized variance. Requires a strike. Defaults to
                None, a swap traded today.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per ticker and expiry the Days to Expiration, Forward Price, Boundary
            Strike, Fair Variance, Fair Volatility and Cboe Variance (annualized, as decimals),
            and with a strike the Variance Strike, the Realized Variance and its share of the
            swap (Elapsed Fraction) and the Variance Swap Value per unit of variance notional.

        Notes:
        - The value is per unit of variance notional, paying σ² - K² on decimal variances. A
          vega notional $$N_vega$$, the profit per volatility point, is $$N_vega / (2 * Strike)$$ units of
          variance notional, so $$Value * 100 / (2 * Strike)$$ is the value per unit of vega notional
          in volatility points.
        - The fair strike uses the strip of the Cboe methodology: options with a bid, walking
          away from $$K_0$$ until two strikes in a row have none. Outside US market hours Yahoo
          Finance reports a bid of 0, and the fair strike is NaN.
        - The realized variance counts the daily log returns of the Adjusted Close since
          `trade_date`, without subtracting their mean, as variance swaps settle. The share t/T
          counts those returns against the returns still to come, the weekdays up to the
          expiry, and the value discounts over the time to expiration with the risk free rate
          of the historical data (continuously compounded). Leave `end_date` at today: a warning
          is logged when the history ends more than 5 days before today.
        - The Cboe Variance column is the VIX methodology's variance of the same expiry (see
          `get_model_free_implied_volatility`): it discretises the same integral with the midpoint rule, so the two
          agree when the strikes are close together and the Fair Variance replicates the payoff at the quoted
          strikes exactly when they are not.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(["AAPL", "^SPX"], api_key="FINANCIAL_MODELING_PREP_KEY")

        toolkit.options.get_variance_swap(
            number_of_expirations=2,
            strike=0.3,
            show_columns=["Forward Price", "Fair Variance", "Fair Volatility", "Cboe Variance", "Variance Swap Value"],
        )
        ```

        Which returns:

        |      |            |   Forward Price |   Fair Variance |   Fair Volatility |   Cboe Variance |   Variance Swap Value |
        |:-----|:-----------|----------------:|----------------:|------------------:|----------------:|----------------------:|
        | AAPL | 2026-11-25 |          349.55 |          0.1281 |            0.358  |          0.1281 |                0.0381 |
        | AAPL | 2026-11-27 |          349.65 |          0.0887 |            0.2979 |          0.0887 |               -0.0013 |
        | ^SPX | 2026-11-24 |         7253.05 |          0.1076 |            0.328  |          0.1076 |                0.0176 |
        | ^SPX | 2026-11-25 |         7255    |          0.1055 |            0.3248 |          0.1055 |                0.0155 |
        """
        if trade_date is not None and strike is None:
            raise InvalidArgumentError(
                "A swap traded on an earlier date needs its strike: the option chains of that "
                "date are not available to find its fair strike."
            )
        if strike is not None and strike <= 0:
            raise InvalidArgumentError("The strike must be a positive volatility.")

        prices = mask_non_trading_days(self._daily_historical, "Adj Close")

        return self._per_expiry(
            lambda ticker, expiration_date, calls, puts, _, time, rate, __: (
                market_metrics_model.get_variance_swap_terms(
                    calls,
                    puts,
                    time,
                    rate,
                    prices,
                    ticker,
                    expiration_date,
                    strike,
                    trade_date,
                )
            ),
            expiration_dates,
            number_of_expirations,
            rounding,
            with_ticker=True,
        )

    @handle_errors
    def get_volatility_swap(
        self,
        expiration_dates: list[str] | None = None,
        number_of_expirations: int = 4,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the fair strike of a volatility swap up to every expiry from the option
        chain: the volatility the options expect the stock to realize, with the method of
        Carr and Lee (2009), next to the strike of a variance swap.

        A volatility swap pays the volatility the stock realizes up to maturity minus the strike agreed at the start. A
        variance swap pays the square of that volatility, so it gains more from a rise in volatility than it loses from
        an equal fall. The buyer pays for that with a higher strike, and the difference between the two strikes, the
        convexity adjustment, shows how uncertain the options are about the volatility itself.

        The formula for the volatility swap is as follows:

            - Volatility Swap Strike = E(f(S_T)) / sqrt(T)
            - f(S_T) = sqrt(pi / 2) * exp(x / 2) * abs(x * I_0(x / 2) - x * I_1(x / 2))
            - x = ln(S_T / F)
            - E(f(S_T)) = f(K_0) + exp(r * T) * (sum(p=1..n_p, w(K_p) * P(K_p)) + sum(c=1..n_c, w(K_c) * C(K_c)))
            - w(K_0) = (f(K_1) - f(K_0)) / abs(K_1 - K_0)
            - w(K_i) = (f(K_{i+1}) - f(K_i)) / abs(K_{i+1} - K_i) - sum(j=0..i-1, w(K_j))
            - Convexity Adjustment = Variance Swap Strike - Volatility Swap Strike

        Where F is the forward price from put-call parity, $$K_0$$ the highest strike at or below it, $$P(K_p)$$ the $$n_p$$
        puts at the strikes up to $$K_0$$, $$C(K_c)$$ the $$n_c$$ calls from $$K_0$$, $$w(K_i)$$ the number of options at each
        strike counted from $$K_0$$, r the continuously compounded risk free rate, T the time to expiration in years and
        $$I_0$$ and $$I_1$$ the modified Bessel functions of the first kind. The Variance Swap Strike is the square root of
        the Fair Variance of `get_variance_swap`.

        The payoff f looks like a straddle at the forward price with curved arms. Its value is the expected volatility
        when the volatility moves independently of the price, and it is built so that a correlation between the two has
        no first-order effect. A variance swap needs no such assumption. Both assume that the price does not jump.

        For more information, see the following papers:

        - Carr, P. and Lee, R. (2009). "Robust Replication of Volatility Derivatives." Working paper.
          https://www.ma.imperial.ac.uk/~ajacquie/IC_AMDP/IC_AMDP_Docs/Literature/Projects/CarrLee.pdf
        - Demeterfi, K., Derman, E., Kamal, M. and Zou, J. (1999). "More Than You Ever Wanted
          to Know About Volatility Swaps." Goldman Sachs Quantitative Strategies Research
          Notes.

        The Volatility Swap Strike is the number to compare with a forecast of the realized volatility. The strike of a
        variance swap is higher because of its convexity, even when the options expect the same volatility.

        Also known as: vol swap, fair volatility strike, realized volatility swap.

        Args:
            expiration_dates (list[str] | None, optional): The expiries to use, the maturities
                of the swaps. Defaults to None, the nearest `number_of_expirations` expiries.
            number_of_expirations (int, optional): The number of nearest expiries to use when
                no dates are given, at least 1. Defaults to 4.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per ticker and expiry the Days to Expiration, Forward Price, Volatility Swap
            Strike, Variance Swap Strike and Convexity Adjustment, the last three as annualized
            volatilities in decimals.

        Notes:
        - The strikes use the strip of the Cboe methodology: options with a bid, walking away from $$K_0$$ until two
          strikes in a row have none. Outside US market hours Yahoo Finance reports a bid of 0, and the strikes are NaN.
        - The options are taken at the quoted strikes, with the payoff linear in between. When the strikes are far apart
          for the time left, the results come out slightly too high: up to about 1.4% too high when the distance between
          the strikes is a third of $$F * sigma * sqrt(T)$$, and less when they are closer.
        - The options of single stocks are American and are used as if they were European, as in the other methods here.
        - A strong correlation between the price and the volatility still has a small effect on the strike: in the Heston
          model with a correlation of -0.7 and a volatility of variance of 0.6 it was 1.3% too low for a maturity of a
          year and 0.01% for three months. The Convexity Adjustment is small itself, so that error weighs more on it:
          for that year it was about a quarter too high. When every strike has nearly the same implied volatility it
          is close to zero, and the distance between the strikes can then make it slightly negative.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(["AAPL", "^SPX"], api_key="FINANCIAL_MODELING_PREP_KEY")

        toolkit.options.get_volatility_swap(expiration_dates=["2027-01-15", "2027-03-19"])
        ```

        Which returns:

        |      |            |   Days to Expiration |   Forward Price |   Volatility Swap Strike |   Variance Swap Strike |   Convexity Adjustment |
        |:-----|:-----------|---------------------:|----------------:|-------------------------:|-----------------------:|-----------------------:|
        | AAPL | 2027-01-15 |                   18 |         344.699 |                   0.206  |                 0.2206 |                 0.0146 |
        | AAPL | 2027-03-19 |                   81 |         346.84  |                   0.2573 |                 0.2738 |                 0.0165 |
        | ^SPX | 2027-01-15 |                   18 |        7434.5   |                   0.1181 |                 0.1435 |                 0.0254 |
        | ^SPX | 2027-03-19 |                   81 |        7479.19  |                   0.1417 |                 0.1824 |                 0.0407 |
        """
        return self._per_expiry(
            lambda ticker, expiration_date, calls, puts, _, time, rate, __: (
                market_metrics_model.get_volatility_swap_terms(
                    calls, puts, time, rate, ticker, expiration_date
                )
            ),
            expiration_dates,
            number_of_expirations,
            rounding,
            with_ticker=True,
        )

    @handle_errors
    def get_weighted_variance_swap(
        self,
        expiration_dates: list[str] | None = None,
        number_of_expirations: int = 4,
        lower_barrier: float | None = None,
        upper_barrier: float | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the fair strikes of a gamma swap and of corridor variance swaps up to every
        expiry from the option chain: how the variance the options expect is divided between
        low and high stock prices.

        A variance swap counts the variance of every day equally. A gamma swap weighs it with the price of the stock on
        that day, so the variance after a fall counts for less, and a corridor variance swap only counts the days on
        which the price is between two barriers. All of them can be replicated with the options of the expiry, whatever
        the volatility does as long as the price does not jump, so together they show where the options place the
        variance: a down variance well above the up variance means that they expect a more volatile stock after a fall.

        The formula for the weighted variance swaps is as follows:

            - Fair Variance = E(f(S_T)) - f(F)
            - f_Corridor(S_T) = 2 / T * (S_T * (1 / s - 1 / m) - ln(m / s))
            - f_Gamma(S_T) = 2 / (T * F) * (S_T * ln(S_T / K_0) - S_T + K_0)
            - m = min(max(S_T, L), U)
            - s = min(max(K_0, L), U)
            - E(f(S_T)) = f(K_0) + exp(r * T) * (sum(p=1..n_p, w(K_p) * P(K_p)) + sum(c=1..n_c, w(K_c) * C(K_c)))
            - w(K_0) = (f(K_1) - f(K_0)) / abs(K_1 - K_0)
            - w(K_i) = (f(K_{i+1}) - f(K_i)) / abs(K_{i+1} - K_i) - sum(j=0..i-1, w(K_j))
            - Downside Share = Down Variance / Fair Variance

        Where F is the forward price from put-call parity, $$K_0$$ the highest strike at or below it, $$P(K_p)$$ the $$n_p$$
        puts at the strikes up to $$K_0$$, $$C(K_c)$$ the $$n_c$$ calls from $$K_0$$, $$w(K_i)$$ the number of options at each
        strike counted from $$K_0$$, r the continuously compounded risk free rate, T the time to expiration in years and L
        and U the barriers of the corridor. The payoff f is $$f_Gamma$$ for the Gamma Variance and $$f_Corridor$$ for the others.
        Without barriers (L is 0, U infinite) $$f_Corridor$$ is the payoff of the variance swap. The Down
        Variance has $$U = F$$ and no lower barrier, the Up Variance $$L = F$$ and no upper barrier, so the two add up to the
        Fair Variance. The Corridor Variance uses the given barriers times F.

        For more information, see the following papers:

        - Carr, P. and Madan, D. (1998). "Towards a Theory of Volatility Trading." In Volatility:
          New Estimation Techniques for Pricing Derivatives, Risk Books, 417-427.
        - Lee, R. (2008). "Gamma Swap." University of Chicago.
          https://math.uchicago.edu/~rl/EQF_gammaswap.pdf

        When the implied volatility falls with the strike, as for most stock indices, the Gamma Variance is below the
        Fair Variance. Going long a gamma swap and short a variance swap is a position against a steep skew (Lee, 2008).

        Also known as: gamma swap, corridor variance swap, up variance, down variance, semivariance swap.

        Args:
            expiration_dates (list[str] | None, optional): The expiries to use, the maturities
                of the swaps. Defaults to None, the nearest `number_of_expirations` expiries.
            number_of_expirations (int, optional): The number of nearest expiries to use when
                no dates are given, at least 1. Defaults to 4.
            lower_barrier (float | None, optional): The lower barrier of a corridor as a fraction of
                the forward price, 0.9 for 90%. Defaults to None, no lower barrier.
            upper_barrier (float | None, optional): The upper barrier of a corridor as a fraction of
                the forward price, 1.1 for 110%. Defaults to None, no upper barrier.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per ticker and expiry the Days to Expiration, Forward Price, Fair Variance, Gamma
            Variance, Down Variance, Up Variance (annualized, as decimals) and Downside Share, and with
            a barrier the Corridor Variance.

        Raises:
            InvalidArgumentError: If a barrier is not a number above 0 or the lower barrier is not below
                the upper one.

        Notes:
        - With the same volatility at every strike the Downside Share is slightly above one half, as a stock that grows at
          the forward rate is more often a little below its forward price than above it.
        - The variance outside a corridor counts as zero, and the average is taken over all days up to the expiry, not
          only over those within the corridor. The Down and Up Variance are therefore parts of the Fair Variance.
        - The weights follow the forward price for the expiry, relative to its level today. A contract that uses the
          stock price itself differs a little when the interest rate and the dividend yield are far apart or the expiry
          is long, as the stock price then moves away from the forward price for a known reason.
        - The strikes use the strip of the Cboe methodology: options with a bid, walking away from $$K_0$$ until two
          strikes in a row have none. Outside US market hours Yahoo Finance reports a bid of 0, and the strikes are NaN.
        - The options are taken at the quoted strikes, with the payoff linear in between. When the strikes are far apart
          for the time left, the results come out slightly too high: about 2% too high when the distance between
          the strikes is a third of $$F * sigma * sqrt(T)$$, and less when they are closer.
        - The options of single stocks are American and are used as if they were European, as in the other methods here.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(["AAPL", "^SPX"], api_key="FINANCIAL_MODELING_PREP_KEY")

        toolkit.options.get_weighted_variance_swap(
            expiration_dates=["2027-01-15", "2027-03-19"],
            lower_barrier=0.9,
            upper_barrier=1.1,
        )
        ```

        Which returns:

        |      |            |   Days to Expiration |   Forward Price |   Fair Variance |   Gamma Variance |   Down Variance |   Up Variance |   Downside Share |   Corridor Variance |
        |:-----|:-----------|---------------------:|----------------:|----------------:|-----------------:|----------------:|--------------:|-----------------:|--------------------:|
        | AAPL | 2027-01-15 |                   18 |         344.699 |          0.0487 |           0.0475 |          0.03   |        0.0187 |           0.6157 |              0.0442 |
        | AAPL | 2027-03-19 |                   81 |         346.84  |          0.075  |           0.0714 |          0.048  |        0.0269 |           0.6406 |              0.0517 |
        | ^SPX | 2027-01-15 |                   18 |        7434.5   |          0.0206 |           0.0197 |          0.015  |        0.0056 |           0.729  |              0.0176 |
        | ^SPX | 2027-03-19 |                   81 |        7479.19  |          0.0333 |           0.0294 |          0.0261 |        0.0072 |           0.7848 |              0.0208 |
        """
        for name, barrier in (
            ("lower_barrier", lower_barrier),
            ("upper_barrier", upper_barrier),
        ):
            if barrier is not None and not 0 < barrier < np.inf:
                raise InvalidArgumentError(
                    f"{name} is a fraction of the forward price above 0, or None, not {barrier!r}."
                )
        if (
            lower_barrier is not None
            and upper_barrier is not None
            and lower_barrier >= upper_barrier
        ):
            raise InvalidArgumentError(
                f"The lower_barrier ({lower_barrier}) must be below the upper_barrier ({upper_barrier})."
            )

        return self._per_expiry(
            lambda ticker, expiration_date, calls, puts, _, time, rate, __: (
                market_metrics_model.get_weighted_variance_swap_terms(
                    calls,
                    puts,
                    time,
                    rate,
                    ticker,
                    expiration_date,
                    lower_barrier,
                    upper_barrier,
                )
            ),
            expiration_dates,
            number_of_expirations,
            rounding,
            with_ticker=True,
        )

    def _index_option_rate(
        self, rate_ticker: str, expiration_date: str, rates: dict[str, float]
    ) -> float:
        """
        The interest rate that the European options of an index imply for the expiry nearest to a
        date and at least a week away, NaN without quotes. `rates` keeps the rates of the expiries
        already read. The options of a day or two are left out as their prices say little about
        a rate per year.
        """
        now = self._current_time()
        dates = [
            date
            for date in options_model.get_option_expiry_dates(rate_ticker)
            if get_days_to_expiration(date, now) >= market_metrics_model.MINIMUM_DAYS
        ]
        if not dates:
            return np.nan
        target = pd.Timestamp(expiration_date)
        nearest = min(dates, key=lambda date: abs(pd.Timestamp(date) - target))
        if nearest not in rates:
            calls = options_model.get_option_chains([rate_ticker], nearest, False)
            puts = options_model.get_option_chains([rate_ticker], nearest, True)
            if calls.empty or puts.empty:
                rates[nearest] = np.nan
            else:
                quotes = implied_dividend_model.get_paired_quotes(
                    calls.loc[rate_ticker], puts.loc[rate_ticker]
                )
                discount, _, _ = implied_dividend_model.get_implied_discount_factor(
                    quotes.index.to_numpy(dtype=float),
                    quotes["Call Price"].to_numpy(),
                    quotes["Put Price"].to_numpy(),
                    quotes["Quote Uncertainty"].to_numpy(),
                )
                rates[nearest] = float(
                    -np.log(discount) / get_time_to_expiration(nearest, now)
                )
        return rates[nearest]

    def _dividends_until(
        self, ticker: str, expiration_date: str
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        The times in years and the amounts of the dividends a ticker is projected to pay up to an
        expiry, none for an index.
        """
        if ticker.startswith("^"):
            return np.array([]), np.array([])
        projected = self._projected_dividends(
            ticker,
            pd.Period(self._current_time().date(), freq="D"),
            get_days_to_expiration(expiration_date, self._current_time()),
        )
        return (
            projected.index.to_numpy(dtype=float) / 365,
            projected.to_numpy(dtype=float),
        )

    @handle_errors
    def get_implied_dividends(
        self,
        expiration_dates: list[str] | None = None,
        number_of_expirations: int = 6,
        american_option: bool | None = None,
        risk_free_rate: float | None = None,
        rate_ticker: str | None = "^SPX",
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the dividends that the option chain expects a stock to pay up to every
        expiry, with the forward price and the interest rate that belong to them, next to the
        dividends the stock would pay if it kept paying as it did.

        A call and a put with the same strike together give the same exposure as the stock, except that the holder of
        the options does not receive the dividends and pays the strike later. The difference between the two option
        prices therefore tells which dividends the market expects. An implied dividend below the expected one can point
        to a dividend cut, and one above it to an increase, or to a stock that is expensive to borrow.

        The formula for the implied dividends is as follows:

            - Implied Dividend Yield = -ln(1 - Implied Dividends / S) / T
            - Forward Price = (S - Implied Dividends) * exp(r * T)
            - Expected Dividends = sum(i=1..n, D_i * exp(-r * t_i))

        For European options, such as those on an index, both follow from put-call parity:

            - Implied Dividends = S - A
            - r = -ln(D) / T
            - B_ij = (P(K_j) - C(K_j) - P(K_i) + C(K_i)) / (K_j - K_i)
            - A_i = C(K_i) - P(K_i) + D * K_i

        Where S is the stock price, $$C(K)$$ and $$P(K)$$ the mid price of the call and the put with strike K, T the time to
        expiration in years, r the continuously compounded Interest Rate, D the discount factor, the median of $$B_ij$$
        over every pair of strikes whose quotes agree, A the present value of the forward price, the median of $$A_i$$
        over those strikes, and $$D_i$$ the n projected dividends with their ex-dividend dates $$t_i$$ years from now.

        The options on single stocks are American, for which put-call parity does not hold. For those the method finds
        the dividends and the volatility at which the American call and put of a strike are both worth their mid price,
        and takes the median over the five strikes nearest to the stock price. It uses the projected ex-dividend dates,
        as a dividend just before or just after the expiry changes when it pays to exercise. A stock without
        projected dividends before the expiry gets a continuous yield instead.

        For more information, see the following papers:

        - van Binsbergen, J., Brandt, M. and Koijen, R. (2012). "On the Timing and Pricing of Dividends." American
          Economic Review, 102(4), 1596-1618.
        - van Binsbergen, J.H., Diamond, W.F. and Grotteria, M. (2022). "Risk-Free Interest Rates." Journal of
          Financial Economics, 143(1), 1-29.
        - Haug, E.G., Haug, J. and Lewis, A. (2003). "Back to Basics: a New Approach to the Discrete Dividend Problem."
          Wilmott Magazine, September, 37-47.

        Compare the difference between the implied and the expected dividends with the Quote Uncertainty before drawing a
        conclusion: a smaller difference lies within the bid-ask spreads. The implied dividends are the price of the
        dividends today, which includes a discount for their risk, so they are not a pure forecast.

        Also known as: option-implied dividend, dividend strip price, implied forward, box spread rate, implied borrow
        cost, implied repo rate.

        Args:
            expiration_dates (list[str] | None, optional): The expiries to use. Defaults to None,
                the nearest `number_of_expirations` expiries.
            number_of_expirations (int, optional): The number of nearest expiries to use when
                no dates are given, at least 1. Defaults to 6.
            american_option (bool | None, optional): Whether the options can be exercised early.
                Defaults to None, which is False for an index (a ticker that starts with ^, other
                than ^OEX) and True for the others.
            risk_free_rate (float | None, optional): The continuously compounded interest rate for
                American options. Defaults to None, which uses that of `rate_ticker`.
            rate_ticker (str | None, optional): The index whose European options give the interest
                rate for American options, from the expiry nearest to that of the stock. Defaults to
                "^SPX". None uses the Toolkit's risk-free rate, as does an index without quotes.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per ticker and expiry the Days to Expiration, Stock Price, Forward Price, Interest
            Rate, Implied Dividends and Expected Dividends (present values per share up to the expiry),
            Implied Dividend Yield (per year), Quote Uncertainty (per share, of the best quoted strike) and the
            number of Strikes used.

        Raises:
            InvalidArgumentError: If the risk_free_rate is not a number.

        Notes:
        - The implied dividends include every other cost or income of holding the stock. A stock that is hard to borrow
          has higher implied dividends, also when it pays none.
        - An error in the interest rate of 0.1% per year changes the implied dividend yield by about as much, as the
          options only show the difference between the two. The Treasury yield is usually below the rate that options
          imply (van Binsbergen, Diamond and Grotteria, 2022), which is why the rate comes from index options.
        - Only strikes with a bid and an ask for both options count. Outside US market hours Yahoo Finance can report
          a bid and ask of 0, or one from months ago. European options need at least ten strikes of which half or
          more agree with put-call parity within their bid-ask spreads, and give NaN otherwise. The quotes of an index can also be from the night session,
          while the index itself is from the last close: the implied dividends are then off by the move in between.
        - For an expiry within a few weeks the yield per year is a small amount divided by a short time, so it moves a
          lot with the quotes. Look at the Implied Dividends themselves there.
        - The Expected Dividends repeat the latest dividend at its usual interval (see `get_projected_dividends`), so
          they do not know of a dividend that has been announced since. They are NaN for an index, which has no
          dividends of its own in the data.
        - Options on ^VIX follow the futures rather than the index, so their implied dividends have no meaning.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(["KO", "AAPL", "^NDX"], api_key="FINANCIAL_MODELING_PREP_KEY")

        toolkit.options.get_implied_dividends(
            expiration_dates=["2027-03-19", "2027-06-17"], rate_ticker="^NDX"
        )
        ```

        Which returns:

        |                        |   Days to Expiration |   Stock Price |   Forward Price |   Interest Rate |   Implied Dividends |   Expected Dividends |   Implied Dividend Yield |   Quote Uncertainty |   Strikes |
        |:-----------------------|---------------------:|--------------:|----------------:|----------------:|--------------------:|---------------------:|-------------------------:|--------------------:|----------:|
        | ('KO', '2027-03-19')   |                   80 |          94.7 |         95.2559 |          0.0479 |              0.4391 |               0.5255 |                   0.0212 |               0.175 |         5 |
        | ('KO', '2027-06-17')   |                  170 |          94.7 |         95.8608 |          0.0501 |              1.0474 |               1.0439 |                   0.0239 |               0.175 |         5 |
        | ('AAPL', '2027-03-19') |                   80 |         343.4 |        346.837  |          0.0479 |              0.1856 |               0.2684 |                   0.0025 |               0.35  |         5 |
        | ('AAPL', '2027-06-17') |                  170 |         343.4 |        350.835  |          0.0501 |              0.6468 |               0.5334 |                   0.004  |               0.35  |         5 |
        | ('^NDX', '2027-03-19') |                   80 |       27755.8 |      28006.5    |          0.0479 |             41.7884 |             nan      |                   0.0069 |              53.7   |        73 |
        | ('^NDX', '2027-06-17') |                  170 |       27755.8 |      28328.8    |          0.0501 |             79.5964 |             nan      |                   0.0062 |              90.75  |        37 |
        """
        if risk_free_rate is not None and not np.isfinite(risk_free_rate):
            raise InvalidArgumentError(
                f"The risk_free_rate must be a number, 0.04 for 4%, not {risk_free_rate!r}."
            )
        rates: dict[str, float] = {}
        without_rate: dict[str, list[str]] = {}

        def terms(
            ticker, expiration_date, calls, puts, stock_price, time, toolkit_rate, _
        ) -> pd.Series:
            american = _is_american(ticker, american_option)
            rate = toolkit_rate if risk_free_rate is None else risk_free_rate
            if american and risk_free_rate is None and rate_ticker is not None:
                implied = self._index_option_rate(rate_ticker, expiration_date, rates)
                if np.isfinite(implied):
                    rate = implied
                else:
                    without_rate.setdefault(ticker, []).append(expiration_date)
            times, amounts = self._dividends_until(ticker, expiration_date)
            result = implied_dividend_model.get_implied_dividend_terms(
                calls,
                puts,
                stock_price,
                time,
                float(rate),
                american,
                times,
                amounts,
            )
            if np.isnan(result["Implied Dividends"]):
                logger.warning(
                    "%s has too few strikes with a usable bid and ask for its %s options, so its "
                    "implied dividends are empty. Outside US market hours Yahoo Finance can "
                    "report a bid and ask of 0 or an old one; try again during market hours.",
                    ticker,
                    expiration_date,
                    extra=logger_model.QUALIFIES_ANSWER,
                )
            expected = (
                np.nan
                if ticker.startswith("^")
                else float(amounts @ np.exp(-result["Interest Rate"] * times))
            )
            result = result.to_dict()
            return pd.Series(
                {
                    name: result.get(name, expected)
                    for name in (
                        "Stock Price",
                        "Forward Price",
                        "Interest Rate",
                        "Implied Dividends",
                        "Expected Dividends",
                        "Implied Dividend Yield",
                        "Quote Uncertainty",
                        "Strikes",
                    )
                }
            )

        table = self._per_expiry(
            terms,
            expiration_dates,
            number_of_expirations,
            rounding,
            with_ticker=True,
        )
        if without_rate:
            logger.warning(
                "The options of %s have too few strikes with a usable bid and ask to take the "
                "interest rate from, so the implied dividends of %s use the Toolkit's risk-free "
                "rate.",
                rate_ticker,
                "; ".join(
                    f"{ticker} ({', '.join(dates)})"
                    for ticker, dates in without_rate.items()
                ),
                extra=logger_model.QUALIFIES_ANSWER,
            )
        return table

    def _forward_and_volatility(
        self,
        ticker: str,
        expiration_date: str,
        calls: pd.DataFrame,
        puts: pd.DataFrame,
        stock_price: float,
        time_to_expiration: float,
        risk_free_rate: float,
        american_option: bool,
    ) -> tuple[float, pd.Series]:
        """
        The forward price of one expiry and the volatility by strike of its out-of-the-money
        options, an empty Series without options with a bid.
        """
        strip, forward = market_metrics_model.get_model_free_strip(
            calls, puts, time_to_expiration, risk_free_rate
        )
        if strip.empty:
            return forward, pd.Series(dtype=float)
        if american_option:
            implied = implied_dividend_model.get_implied_dividend_terms(
                calls,
                puts,
                stock_price,
                time_to_expiration,
                risk_free_rate,
                True,
                *self._dividends_until(ticker, expiration_date),
            )["Forward Price"]
            forward = implied if np.isfinite(implied) else forward

        return forward, option_implied_return_model.get_out_of_the_money_volatility(
            strip,
            stock_price,
            forward,
            risk_free_rate,
            time_to_expiration,
            american_option,
        )

    @handle_errors
    def get_option_implied_returns(
        self,
        expiration_dates: list[str] | None = None,
        number_of_expirations: int = 6,
        risk_aversion: float = 1.0,
        price_change: float = 0.1,
        american_option: bool | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the return above the interest rate that investors expect according to the
        option prices, with the volatility and the probability of a large fall or rise they
        expect, for every expiry.

        Expected returns are usually estimated from decades of past returns, so they hardly move. Option prices show how
        much risk investors see today, and Martin (2017) derives from them how much extra return investors at least
        require for that risk. The estimate reacts at once: it rises when options become expensive, such as in a crisis.

        The formula for the expected excess return is as follows:

            - SVIX = sqrt((E((S_T / F)^2) - 1) / T)
            - Expected Excess Return = exp(r * T) * (m_1 - 1) / T
            - Expected Volatility = exp(r * T) * sqrt((m_2 - m_1^2) / T)
            - m_n = E((S_T / F)^(g + n)) / E((S_T / F)^g)

        Where $$S_T$$ is the stock price at expiration, F the forward price, T the time to expiration in years, r the
        continuously compounded risk-free rate, g the risk aversion, E the expectation according to the prices of all
        out-of-the-money options of the expiry and $$m_n$$ the moments that the investor expects. All are per year.

        With a risk aversion of 1 the Expected Excess Return equals $$exp(r * T) * SVIX^2$$. Martin (2017) shows that this
        is a lower bound for the expected excess return of the market under a mild condition, and finds that it is
        close to the return itself. The options show the probabilities of an investor without risk aversion. An
        investor who holds only the market and requires a reward for risk must find a rise more likely, and a fall less
        likely, to pay those prices. The Probability of Fall and Probability of Rise are what such an investor
        believes, and the Risk-Neutral ones what the option prices say without that correction.

        For more information, see the following papers:

        - Martin, I. (2017). "What is the Expected Return on the Market?" The Quarterly Journal of Economics, 132(1),
          367-433.
        - Kadan, O. and Tang, X. (2020). "A Bound on Expected Stock Returns." The Review of Financial Studies, 33(4),
          1565-1617.
        - Martin, I. and Wagner, C. (2019). "What Is the Expected Return on a Stock?" The Journal of Finance, 74(4),
          1887-1929.
        - Bliss, R.R. and Panigirtzoglou, N. (2004). "Option-Implied Risk Aversion Estimates." The Journal of Finance,
          59(1), 407-446.

        The method is made for the market, such as ^SPX or SPY. For a single stock the Expected Excess Return with a
        risk aversion of 1 is a lower bound under a stricter condition (Kadan and Tang, 2020), which can fail for a
        stock whose risk is mostly its own: a high SVIX of such a stock is no promise of a high return. Martin and Wagner
        (2019) expect the returns of two stocks to differ by about half the difference between their $$SVIX^2$$.

        Also known as: SVIX, option-implied equity risk premium, Martin bound, crash probability index.

        Args:
            expiration_dates (list[str] | None, optional): The expiries to use. Defaults to None,
                the nearest `number_of_expirations` expiries.
            number_of_expirations (int, optional): The number of nearest expiries to use when
                no dates are given, at least 1. Defaults to 6.
            risk_aversion (float, optional): The relative risk aversion of the investor, from 0 to 10.
                Defaults to 1, which gives the lower bound of Martin (2017). 0 gives an expected
                excess return of 0.
            price_change (float, optional): The fall and the rise in the stock price to give the
                probability of, between 0 and 1. Defaults to 0.1, for 10%.
            american_option (bool | None, optional): Whether the options can be exercised early.
                Defaults to None, which is False for an index (a ticker that starts with ^, other
                than ^OEX) and True for the others.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per ticker and expiry the Days to Expiration, Stock Price, Forward Price, SVIX, Expected
            Excess Return and Expected Volatility (per year), the Probability of Fall and Probability of Rise up
            to the expiry, the same two Risk-Neutral, and the number of Strikes used.

        Raises:
            InvalidArgumentError: If the risk_aversion or the price_change is out of range.

        Notes:
        - The returns include dividends. The probabilities are of the stock price at the expiry compared to today's,
          so without dividends and without a fall that recovers before it.
        - An excess return per year is the one up to the expiry divided by the time in years, not compounded. For an
          expiry within days it moves a lot with the quotes.
        - Options on single stocks are American. The volatility of each option is solved with the right to exercise
          early, and the European price at that volatility is used. The forward price of these comes from
          `get_implied_dividends` with the Toolkit's risk-free rate.
        - Only out-of-the-money options with a bid count, without the ones whose volatility lies far from a smooth smile.
          Nothing is added for prices beyond the lowest and the highest strike, so the SVIX and the Expected Excess
          Return are somewhat low when few strikes are quoted. A probability there is NaN.
        - Outside US market hours Yahoo Finance can report a bid and ask of 0, and the values are NaN.
        - The higher the risk aversion, the more the result depends on the prices of the highest strikes.
        - Related measures: `get_model_free_implied_volatility`, `get_risk_neutral_moments`, `get_implied_dividends`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(["^SPX"], api_key="FINANCIAL_MODELING_PREP_KEY")

        toolkit.options.get_option_implied_returns(
            expiration_dates=["2027-01-29", "2027-03-19", "2027-06-17"]
        )
        ```

        Which returns:

        | Ticker   | Expiration   |   Days to Expiration |   Stock Price |   Forward Price |   SVIX |   Expected Excess Return |   Expected Volatility |   Probability of Fall |   Probability of Rise |   Risk-Neutral Probability of Fall |   Risk-Neutral Probability of Rise |   Strikes |
        |:---------|:-------------|---------------------:|--------------:|----------------:|-------:|-------------------------:|----------------------:|----------------------:|----------------------:|-----------------------------------:|-----------------------------------:|----------:|
        | ^SPX     | 2027-01-29   |                   29 |       7288.85 |         7309.9  | 0.1681 |                   0.0284 |                0.157  |                0.0258 |                0.0024 |                             0.0304 |                             0.0021 |       529 |
        | ^SPX     | 2027-03-19   |                   78 |       7288.47 |         7343.23 | 0.1771 |                   0.0317 |                0.1598 |                0.0678 |                0.0564 |                             0.0833 |                             0.0507 |       468 |
        | ^SPX     | 2027-06-17   |                  168 |       7301.38 |         7427.61 | 0.1836 |                   0.0345 |                0.162  |                0.1037 |                0.2599 |                             0.1343 |                             0.2319 |       232 |
        """
        validate_risk_aversion(risk_aversion)
        validate_price_change(price_change)

        def terms(
            ticker, expiration_date, calls, puts, stock_price, time, rate, _
        ) -> pd.Series:
            forward, volatility = self._forward_and_volatility(
                ticker,
                expiration_date,
                calls,
                puts,
                stock_price,
                time,
                rate,
                _is_american(ticker, american_option),
            )
            result = option_implied_return_model.get_option_implied_return_terms(
                volatility,
                stock_price,
                forward if np.isfinite(forward) else stock_price,
                rate,
                time,
                risk_aversion,
                price_change,
            )
            if np.isnan(result["SVIX"]):
                logger.warning(
                    "%s has too few options with a bid for its %s expiry, so its implied "
                    "returns are empty. Outside US market hours Yahoo Finance can report a bid "
                    "and ask of 0; try again during market hours.",
                    ticker,
                    expiration_date,
                    extra=logger_model.QUALIFIES_ANSWER,
                )
            return pd.concat(
                [
                    pd.Series({"Stock Price": stock_price, "Forward Price": forward}),
                    result,
                ]
            )

        return self._per_expiry(
            terms,
            expiration_dates,
            number_of_expirations,
            rounding,
            with_ticker=True,
        )

    def _hedge_inputs(
        self, ticker: str, date: pd.Period, volatility: float | None
    ) -> tuple[float, float, float]:
        """The volatility, risk free rate and dividend yield of a ticker on a date."""
        if volatility is None:
            volatility = float(
                self._trailing_volatility[ticker].loc[:date].dropna().iloc[-1]
            )
        risk_free_rate = float(self._risk_free_rate.loc[:date].dropna().iloc[-1])
        dividend_yield = self._dividend_yield_on(ticker, date)
        return (
            volatility,
            risk_free_rate,
            0.0 if np.isnan(dividend_yield) else dividend_yield,
        )

    @handle_errors
    def get_delta_hedging_backtest(
        self,
        days: int = 63,
        sale_date: str | None = None,
        moneyness: float = 1.0,
        volatility: float | None = None,
        put_option: bool = False,
        transaction_cost: float = 0.0,
        rebalancing_days: int = 1,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the realized profit and loss of selling a European option on each
        ticker and delta hedging it on the ticker's own prices until it expires a chosen
        number of trading days later: how much the hedged seller gained or lost when the
        volatility the stock realized differed from the one the option was sold at
        (Hull, 2022, chapter 19).

        Delta hedging is how an option seller removes the exposure to the direction of the stock: it holds the
        option's delta in shares and adjusts that holding as the price moves. What remains is a position on
        volatility, and its profit and loss shows what the volatility the option was sold at earned against the
        volatility the stock then realized.

        The formula for the hedged profit and loss is as follows:

            - Cash_0 = V_0 - Delta_0 * S_0 - k * abs(Delta_0) * S_0
            - Cash_{i+1} = Cash_i * exp(r * Delta t) + Delta_i * D_{i+1} - (Delta_{i+1} - Delta_i) * S_{i+1} -
              k * abs(Delta_{i+1} - Delta_i) * S_{i+1}
            - Profit and Loss = exp(-r * T) * (Cash_T + Delta_T * S_T - Payoff(S_T))

        Where $$V_0$$ is the Black-Scholes value of the option at the volatility $$sigma$$ on the sale date, $$Delta_i$$
        the delta held in shares, $$S_i$$ the stock price, k the proportional cost paid on every trade, $$D_i$$ the
        dividends received on the shares held, $$Cash_i$$ the rest kept in cash at the continuously compounded risk free
        rate r, $$Delta t$$ the time step, T the time to expiration and $$Payoff(S_T)$$ what the option pays at
        expiration.

        The seller gains about ½ Γ S² (σ² - σ²_realized) per unit of time (Wilmott, 2006), so a positive result
        means the stock moved less than the option priced, less the costs of hedging (Leland, 1985).

        For more information, see the following sources:

        - Hull, J. C. (2022). "Options, Futures, and Other Derivatives." 11th edition, chapter 19.
        - Leland, H. E. (1985). "Option Pricing and Replication with Transactions Costs." The
          Journal of Finance, 40(5), 1283-1301.
        - Wilmott, P. (2006). "Paul Wilmott on Quantitative Finance." 2nd edition, chapter 12.

        Also known as: delta hedging P&L, hedged option P&L.

        Args:
            days (int, optional): The trading days from the sale to expiration, at least 1. Defaults to 63,
                about three months.
            sale_date (str | None, optional): The date the option is sold, or the last
                trading day before it. Defaults to None, `days` trading days before the end
                of the historical data, so the option expires on its last date.
            moneyness (float, optional): The strike as a fraction of the stock price on the
                sale date. Defaults to 1.0, at the money.
            volatility (float | None, optional): The volatility the option is sold and hedged
                at, such as an implied volatility, for every ticker, 0 or above (at 0 the option
                is sold at its discounted intrinsic value and the delta is 0 or 1). Defaults to
                None, the volatility of the year of daily returns up to the sale date, which is
                known on that date.
            put_option (bool, optional): Whether the option is a put. Defaults to False.
            transaction_cost (float, optional): The cost of a trade as a fraction of its value
                (0.001 is 10 basis points), 0 or above. Defaults to 0.0.
            rebalancing_days (int, optional): The trading days between rebalances. Defaults to
                1, daily.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per ticker the Start Date, Expiration Date, Stock Price, Strike Price,
            Volatility, Realized Volatility, Option Value, Payoff, Transaction Costs and Profit
            and Loss. The costs and the profit and loss are discounted to the sale date.

        Raises:
            InvalidArgumentError: When the days or rebalancing days are below 1, the moneyness
                is not positive, or the volatility or transaction cost is negative.

        Notes:
        - Time runs on each ticker's own trading days, 252 to a year, the same clock as the
          volatility, so the option's time value and the variance the stock realizes count
          the same days.
        - The stock follows the traded Close and the hedge receives the cash dividends on
          their ex-dates; the option is valued with the trailing dividend yield and the risk
          free rate on the sale date, both continuously compounded.
        - At expiration the hedge moves to the position the option settles with (one share
          for a call in the money, none out of the money), and that trade pays the cost as
          well, as for physical settlement.
        - The Realized Volatility is the square root of the mean squared daily log return of
          the Adjusted Close over the option's life, annualized, as a variance swap settles.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT"], api_key="FINANCIAL_MODELING_PREP_KEY", start_date="2023-01-01", end_date="2025-12-31"
        )

        toolkit.options.get_delta_hedging_backtest(
            sale_date="2025-06-02",
            transaction_cost=0.0005,
            show_columns=["Volatility", "Realized Volatility", "Option Value", "Payoff", "Transaction Costs", "Profit and Loss"],
        )
        ```

        Which returns:

        |      |   Volatility |   Realized Volatility |   Option Value |   Payoff |   Transaction Costs |   Profit and Loss |
        |:-----|-------------:|----------------------:|---------------:|---------:|--------------------:|------------------:|
        | AAPL |       0.3304 |                0.2141 |        14.2012 |    28.02 |              0.2146 |            2.9596 |
        | MSFT |       0.2574 |                0.1516 |        25.7479 |    43.15 |              0.3291 |            5.2927 |
        """
        if days < 1 or rebalancing_days < 1:
            raise InvalidArgumentError(
                "The days and rebalancing days must be at least 1."
            )
        if moneyness <= 0:
            raise InvalidArgumentError("The moneyness must be positive.")
        # Checked once for every ticker. A volatility of zero is valid: the option is then worth
        # its discounted intrinsic value and the delta steps from 0 to 1 at the forward price.
        try:
            validate_positive_inputs(
                allow_zero=True,
                volatility=volatility,
                transaction_cost=transaction_cost,
            )
        except ValueError as error:
            raise InvalidArgumentError(str(error)) from None

        dividends = (
            self._daily_historical["Dividends"]
            if "Dividends" in self._daily_historical.columns.get_level_values(0)
            else None
        )
        # The days of the option's life are the days the ticker traded.
        traded_prices = mask_non_trading_days(
            self._daily_historical, self._prices_column
        )
        rows = {}
        for ticker in self._tickers:
            history = traded_prices[ticker].dropna()
            if sale_date is None:
                start = len(history) - 1 - days
            else:
                start = (
                    history.index.searchsorted(
                        pd.Period(sale_date, freq="D"), side="right"
                    )
                    - 1
                )
            if start < 0 or start + days >= len(history):
                logger.warning(
                    "The historical data of %s does not cover %d trading days after the sale "
                    "date, so it is left out.",
                    ticker,
                    days,
                )
                continue

            path = history.iloc[start : start + days + 1]
            date = path.index[0]
            try:
                sigma, rate, dividend_yield = self._hedge_inputs(
                    ticker, date, volatility
                )
            except IndexError:
                # Too few prices before the sale date for a volatility leaves this ticker out only.  # noqa: E501
                logger.warning(
                    "No delta hedging backtest for %s: it has too few prices for a "
                    "volatility on the sale date.",
                    ticker,
                )
                continue
            paid = None
            if dividends is not None:
                paid = (
                    dividends[ticker].reindex(path.index).fillna(0).to_numpy(copy=True)
                )
                # A dividend going ex on the sale date belongs to the seller of the shares.
                paid[0] = 0.0
            result = hedging_model.get_delta_hedging_profit_and_loss(
                stock_prices=path.to_numpy(),
                strike_price=moneyness * float(path.iloc[0]),
                time_to_expiration=days / 252,
                risk_free_rate=rate,
                volatility=sigma,
                dividend_yield=dividend_yield,
                put_option=put_option,
                transaction_cost=transaction_cost,
                rebalancing_interval=rebalancing_days,
                dividends=paid,
            ).iloc[0]
            adjusted = self._daily_historical["Adj Close"][ticker].loc[path.index]
            rows[ticker] = {
                "Start Date": str(date),
                "Expiration Date": str(path.index[-1]),
                "Stock Price": float(path.iloc[0]),
                "Strike Price": moneyness * float(path.iloc[0]),
                "Volatility": sigma,
                "Realized Volatility": float(
                    np.sqrt(
                        market_metrics_model.get_realized_variance(adjusted.dropna())
                    )
                ),
                **result.to_dict(),
            }

        if not rows:
            raise ValueError(
                f"No ticker has {days} trading days of prices after the sale date."
            )

        table = pd.DataFrame(rows).T
        numeric = table.columns.drop(["Start Date", "Expiration Date"])
        table[numeric] = apply_rounding(
            table[numeric].astype(float),
            rounding if rounding is not None else self._rounding,
        )
        return table

    @handle_errors
    def get_delta_hedging_simulation(
        self,
        days: int = 63,
        start_date: str | None = None,
        moneyness: float = 1.0,
        volatility: float | None = None,
        implied_volatility: float | None = None,
        put_option: bool = False,
        transaction_cost: float = 0.0,
        rebalancing_days: int = 1,
        simulations: int = 10_000,
        seed: int | None = 0,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the distribution of the hedging error of selling a European option and
        delta hedging it: how much the hedged seller can gain or lose across simulated
        Geometric Brownian Motion paths of the stock from its price on the start date.

        A delta hedge that is rebalanced only at discrete times does not remove all risk: between the rebalances
        the hedge drifts away from the option, which leaves a hedging error. Simulating many paths of the stock
        shows the distribution of that error. Each path is hedged as in the delta hedging backtest: the option is
        sold at its Black-Scholes value at the implied volatility and the hedge holds its delta, rebalanced at a
        fixed number of trading days at a proportional cost, while the stock moves with its own volatility.

        The formula for the simulation is as follows:

            - S(t+Delta t) = S(t) * exp((r - q - sigma^2 / 2) * Delta t + sigma * sqrt(Delta t) * Z)
            - Profit and Loss = exp(-r * T) * (Cash_T + Delta_T * S_T - Payoff(S_T))
            - Approximate Standard Deviation = sqrt(pi / 4) * Vega * sigma / sqrt(N)

        Where $$S(t)$$ is the stock price, r the continuously compounded risk free rate, q the continuously compounded
        dividend yield, $$sigma$$ the volatility, $$Delta t = 1 / 252$$ the time step, Z a standard normal draw,
        $$Cash_T$$ and $$Delta_T$$ the cash and shares of the hedge at expiration, $$Payoff(S_T)$$ what the option pays,
        Vega the option's vega and N the number of rebalances. The profit and loss is that of each path.

        Hedging at discrete times leaves an error whose mean is near zero and whose standard deviation falls with
        the square root of the number of rebalances N, as Boyle and Emanuel (1980) and Derman and Kamal (1999)
        derive for an at-the-money option; the Approximate Standard Deviation is their approximation. An implied
        volatility above the volatility gives the seller a profit on average, transaction costs a loss that grows
        as the hedge is rebalanced more often (Leland, 1985).

        For more information, see the following papers:

        - Boyle, P. P. and Emanuel, D. (1980). "Discretely Adjusted Option Hedges." Journal of
          Financial Economics, 8(3), 259-282.
        - Derman, E. and Kamal, M. (1999). "When You Cannot Hedge Continuously: The
          Corrections of Black-Scholes." Risk, 12(1), 82-85.
        - Leland, H. E. (1985). "Option Pricing and Replication with Transactions Costs." The
          Journal of Finance, 40(5), 1283-1301.

        Also known as: discrete delta hedging simulation, delta hedging Monte Carlo.

        Referenced against:
        - FinancePy, simulate_hedge_paths: https://github.com/domokane/FinancePy/blob/V1.1.2/financepy/models/black_scholes_hedging_sim.py#L592

        Args:
            days (int, optional): The trading days to expiration, at least 1. Defaults to 63, about three
                months.
            start_date (str | None, optional): The date of the stock price, volatility, risk
                free rate and dividend yield, or the last trading day before it. Defaults to
                None, the last date of the historical data.
            moneyness (float, optional): The strike as a fraction of the stock price. Defaults
                to 1.0, at the money.
            volatility (float | None, optional): The volatility the stock moves with, for every
                ticker, 0 or above (at 0 every path grows at the risk free rate less the
                dividend yield). Defaults to None, the volatility of the year of daily returns
                up to the start date.
            implied_volatility (float | None, optional): The volatility the option is sold and
                hedged at, 0 or above (at 0 the option is sold at its discounted intrinsic value
                and the delta is 0 or 1). Defaults to None, the volatility the stock moves with.
            put_option (bool, optional): Whether the option is a put. Defaults to False.
            transaction_cost (float, optional): The cost of a trade as a fraction of its value
                (0.001 is 10 basis points), 0 or above. Defaults to 0.0.
            rebalancing_days (int, optional): The trading days between rebalances. Defaults to
                1, daily.
            simulations (int, optional): The number of simulated paths, at least 1. Defaults to 10,000.
            seed (int | None, optional): The seed of the random numbers, None for a different
                draw on every call. Defaults to 0.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per ticker the Stock Price, Strike Price, Volatility, Implied
            Volatility, Option Value, the Mean, Standard Deviation and 5% and 95% Quantiles of
            the Profit and Loss, the Mean Transaction Costs (both discounted to the start date)
            and the Approximate Standard Deviation.

        Raises:
            InvalidArgumentError: When the days or rebalancing days are below 1, the moneyness
                is not positive, the simulations are not a whole number of at least 1, or the
                volatility, implied volatility or transaction cost is negative.

        Notes:
        - The paths drift at the risk free rate. The real-world drift barely moves the hedging
          error, since the hedge removes the exposure to the direction of the stock.
        - The dividend yield is the trailing yield on the start date, continuously
          compounded, paid on the shares held; the risk free rate is continuously compounded.
        - The approximate standard deviation holds near the money without costs; the
          simulated one also covers other strikes and costs.
        - FinancePy's `simulate_hedge_paths` reports the profit and loss at expiration rather than discounted and
          closes the hedge in cash at expiration.
        - Related measures: `get_delta_hedging_backtest`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT"], api_key="FINANCIAL_MODELING_PREP_KEY", start_date="2024-01-01", end_date="2025-12-31"
        )

        toolkit.options.get_delta_hedging_simulation(
            start_date="2025-12-31",
            rebalancing_days=5,
            transaction_cost=0.0005,
            show_columns=["Option Value", "Mean Profit and Loss", "Standard Deviation", "Approximate Standard Deviation"],
        )
        ```

        Which returns:

        |      |   Option Value |   Mean Profit and Loss |   Standard Deviation |   Approximate Standard Deviation |
        |:-----|---------------:|-----------------------:|---------------------:|---------------------------------:|
        | AAPL |        18.7557 |                -0.2161 |               4.1012 |                           4.2758 |
        | MSFT |        25.3213 |                -0.3942 |               5.4501 |                           5.6839 |
        """
        if days < 1 or rebalancing_days < 1:
            raise InvalidArgumentError(
                "The days and rebalancing days must be at least 1."
            )
        if moneyness <= 0:
            raise InvalidArgumentError("The moneyness must be positive.")
        validate_window("simulations", simulations)
        # Checked once for every ticker rather than reported per ticker. A volatility of zero
        # is valid: the stock then grows at the risk free rate less the dividend yield, and an
        # option sold at zero volatility is worth its discounted intrinsic value.
        try:
            validate_positive_inputs(
                allow_zero=True,
                volatility=volatility,
                implied_volatility=implied_volatility,
                transaction_cost=transaction_cost,
            )
        except ValueError as error:
            raise InvalidArgumentError(str(error)) from None

        rows = {}
        for ticker in self._tickers:
            try:
                history = self._prices[ticker].dropna()
                if start_date is None:
                    date = history.index[-1]
                else:
                    position = (
                        history.index.searchsorted(
                            pd.Period(start_date, freq="D"), side="right"
                        )
                        - 1
                    )
                    if position < 0:
                        logger.warning(
                            "%s has no price on or before %s, so it is left out.",
                            ticker,
                            start_date,
                        )
                        continue
                    date = history.index[position]
                stock_price = float(history.loc[date])
                sigma, rate, dividend_yield = self._hedge_inputs(
                    ticker, date, volatility
                )
                implied = sigma if implied_volatility is None else implied_volatility
                strike_price = moneyness * stock_price
                simulation = hedging_model.get_delta_hedging_simulation(
                    stock_price=stock_price,
                    strike_price=strike_price,
                    time_to_expiration=days / 252,
                    risk_free_rate=rate,
                    volatility=sigma,
                    implied_volatility=implied,
                    dividend_yield=dividend_yield,
                    put_option=put_option,
                    transaction_cost=transaction_cost,
                    steps=days,
                    rebalancing_interval=rebalancing_days,
                    simulations=simulations,
                    seed=seed,
                )
                profit = simulation["Profit and Loss"]
                rows[ticker] = {
                    "Stock Price": stock_price,
                    "Strike Price": strike_price,
                    "Volatility": sigma,
                    "Implied Volatility": implied,
                    "Option Value": float(simulation["Option Value"].iloc[0]),
                    "Mean Profit and Loss": float(profit.mean()),
                    "Standard Deviation": float(profit.std()),
                    "5% Quantile": float(profit.quantile(0.05)),
                    "95% Quantile": float(profit.quantile(0.95)),
                    "Mean Transaction Costs": float(
                        simulation["Transaction Costs"].mean()
                    ),
                    "Approximate Standard Deviation": hedging_model.get_hedging_error_approximation(
                        stock_price=stock_price,
                        strike_price=strike_price,
                        time_to_expiration=days / 252,
                        risk_free_rate=rate,
                        volatility=sigma,
                        rebalances=int(np.ceil(days / rebalancing_days)),
                        dividend_yield=dividend_yield,
                    ),
                }
            except InvalidArgumentError:
                raise
            except ValueError as error:
                # One ticker the formula cannot value (such as a volatility of zero from constant
                # prices) is left out rather than emptying the result of every ticker.
                logger.warning("No delta hedging simulation for %s: %s", ticker, error)
            except (IndexError, KeyError):
                # Too few prices for a volatility (or none at all) leaves this ticker out only.
                logger.warning(
                    "No delta hedging simulation for %s: it has too few prices for a "
                    "volatility on the start date.",
                    ticker,
                )

        if not rows:
            raise ValueError(
                "No ticker has a price and volatility to simulate the hedge from."
            )

        return apply_rounding(
            pd.DataFrame(rows).T, rounding if rounding is not None else self._rounding
        )
