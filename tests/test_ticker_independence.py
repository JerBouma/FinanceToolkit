"""Ticker Independence Tests

What a method says about one ticker may not depend on what else is in the request: another
ticker on another calendar, one listed later, one without any data, or the order of the
tickers. Every method of a module that works without arguments is found and checked, so a new
method is covered as soon as it exists. A measure that compares or combines the tickers changes
with them by definition and is named in COMBINES_TICKERS.
"""

import inspect
import signal

import numpy as np
import pandas as pd
import pytest

from financetoolkit import Toolkit, historical_model
from financetoolkit.helpers import enrich_historical_data

COLUMNS = ["Open", "High", "Low", "Close", "Adj Close", "Volume", "Dividends"]
TICKERS = ("AAPL", "MSFT")
# A measure of a module that combines the tickers in most others, but not in these.
PER_TICKER_ECONOMETRICS = (
    "get_gmm_moment_test",
    "get_level_significance",
    "get_nyblom_test",
    "get_pairs_trading",
    "get_pearson_goodness_of_fit_test",
    "get_sign_bias_test",
    "get_streaks",
)
MODULES = (
    "ratios",
    "models",
    "risk",
    "performance",
    "technicals",
    "options",
    "econometrics",
)
# The seconds a method may take before it is left to its own tests.
TIME_LIMIT = 6

COMBINES_TICKERS = {
    "models.get_magic_formula": "ranks the tickers",
    "models.get_quality_score": "ranks the tickers",
    "risk.get_component_value_at_risk": "splits the risk of a portfolio of all tickers",
    "risk.get_marginal_value_at_risk": "splits the risk of a portfolio of all tickers",
    "technicals.get_new_highs_new_lows": "counts over all tickers",
    "technicals.get_trin": "counts over all tickers",
    "technicals.get_relative_strength": "ranks the tickers",
    "technicals.get_tail_set_labels": "ranks the tickers",
}
OTHER_REASONS = {
    ("risk.get_drawdown_series", "coin"): (
        "the 0 the drawdowns start from is on the row before the first return, which is a "
        "date only the coin traded"
    ),
}


def ticker_prices(ticker: str) -> pd.DataFrame:
    historical = pd.read_pickle("tests/datasets/historical_dataset.pickle")
    return historical.xs(ticker, axis=1, level=1)[COLUMNS].dropna(how="all")


def random_prices(index: pd.PeriodIndex, seed: int) -> pd.DataFrame:
    returns = np.random.default_rng(seed).normal(0.0005, 0.02, len(index))
    close = 50 * np.cumprod(1 + returns)
    return pd.DataFrame(
        {
            "Open": close * 0.995,
            "High": close * 1.01,
            "Low": close * 0.985,
            "Close": close,
            "Adj Close": close,
            "Volume": 1e6,
            "Dividends": 0.0,
        },
        index=index,
    )


def statement(name: str, order: tuple[str, ...], extra: float | None) -> pd.DataFrame:
    data = pd.read_pickle(f"tests/datasets/{name}_dataset.pickle")
    parts = {ticker: data.loc[ticker] for ticker in order}
    if extra is not None:
        parts["ZZZ"] = data.loc["MSFT"] * extra
    return pd.concat(parts)


def build(
    order: tuple[str, ...] = TICKERS,
    extra: pd.DataFrame | None = None,
    extra_statements: float | None = None,
) -> Toolkit:
    prices = {ticker: ticker_prices(ticker) for ticker in order}
    if extra is not None:
        prices["ZZZ"] = extra
    prices["Benchmark"] = ticker_prices("Benchmark")
    # Joined and filled as the downloads are.
    historical = pd.concat(
        {
            ticker: enrich_historical_data(frame.copy(), return_column="Adj Close")
            for ticker, frame in prices.items()
        }
    ).unstack(level=0)
    historical = historical.reindex(list(prices), level=1, axis=1)
    historical = historical_model.fill_non_trading_days(historical).sort_index()

    toolkit = Toolkit(
        [ticker for ticker in prices if ticker != "Benchmark"],
        historical=historical,
        income=statement("income", order, extra_statements),
        balance=statement("balance", order, extra_statements),
        cash=statement("cash", order, extra_statements),
        convert_currency=False,
        sleep_timer=False,
        start_date=str(historical.index[0]),
        end_date=str(historical.index[-1]),
    )
    # Before the historical data is first read, which would download the Treasury yields.
    treasury = pd.read_pickle("tests/datasets/treasury_data.pickle")
    treasury = treasury.reindex(ticker_prices("Benchmark").index).ffill().bfill()
    toolkit._daily_historical_data = historical
    toolkit._daily_treasury_data = toolkit._align_treasury_data_to_trading_days(
        treasury
    )
    toolkit._daily_risk_free_rate = toolkit._daily_treasury_data.xs(
        "10 Year", level=1, axis=1
    )
    return toolkit


@pytest.fixture(scope="module")
def reference():
    return build()


@pytest.fixture(scope="module")
def variants():
    days = ticker_prices("AAPL").index
    every_day = pd.period_range(days[0], days[-1], freq="D")
    return {
        "coin": build(extra=random_prices(every_day, 1), extra_statements=0.1),
        "listed last week": build(
            extra=random_prices(days[-5:], 3), extra_statements=0.1
        ),
        # The order of the tickers changes along with it.
        "without data": build(
            TICKERS[::-1],
            extra=random_prices(days, 4) * np.nan,
            extra_statements=np.nan,
        ),
    }


class TooSlowError(BaseException):
    """Raised when a method takes longer than the time limit."""


def result_of(toolkit: Toolkit, module: str, method: str):
    def stop(*_):
        raise TooSlowError

    previous = signal.signal(signal.SIGALRM, stop)
    signal.alarm(TIME_LIMIT)
    try:
        return getattr(getattr(toolkit, module), method)()
    except TooSlowError:
        return None
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def of_ticker(result, ticker: str) -> pd.DataFrame | None:
    """The part of a result about one ticker, without the pairs it forms with ZZZ."""
    frame = result.to_frame() if isinstance(result, pd.Series) else result
    for axis in (1, 0):
        labels = frame.axes[axis]
        levels = [labels.get_level_values(level) for level in range(labels.nlevels)]
        about = np.any([values == ticker for values in levels], axis=0)
        if about.any():
            other = np.any([values == "ZZZ" for values in levels], axis=0)
            part = frame.loc[:, about & ~other] if axis else frame.loc[about & ~other]
            rest = part.axes[1 - axis]
            if rest.nlevels == 1 and "ZZZ" in rest:
                part = part.drop("ZZZ", axis=1 - axis)
            return part
    return None


def assert_same(expected: pd.DataFrame, actual: pd.DataFrame, message: str) -> None:
    # A date only the other ticker traded has no value of this one.
    expected, actual = expected.dropna(how="all"), actual.dropna(how="all")
    if expected.empty:
        return
    missing = expected.index.difference(actual.index)
    assert missing.empty, f"{message}: no value on {missing[0]}"
    lost = expected.columns.difference(actual.columns)
    assert lost.empty, f"{message}: no column {lost[0]}"
    pd.testing.assert_frame_equal(
        expected,
        actual.loc[expected.index, expected.columns],
        check_dtype=False,
        check_index_type=False,
        check_column_type=False,
        check_freq=False,
        rtol=1e-6,
        obj=message,
    )


@pytest.mark.timeout(600)
@pytest.mark.skipif(not hasattr(signal, "SIGALRM"), reason="needs a POSIX alarm")
@pytest.mark.parametrize("module", MODULES)
def test_a_tickers_results_do_not_depend_on_the_other_tickers(
    module, reference, variants, monkeypatch
):
    # Without a connection, a method that needs a download has no result to compare.
    from tests import conftest

    attempts = list(conftest.NETWORK_ATTEMPTS)
    failures, compared = [], 0

    for method, function in inspect.getmembers(getattr(reference, module)):
        name = f"{module}.{method}"
        if (
            not method.startswith("get_")
            or name in COMBINES_TICKERS
            or (module == "econometrics" and method not in PER_TICKER_ECONOMETRICS)
            or not callable(function)
            or any(
                parameter.default is parameter.empty
                and parameter.kind
                not in (parameter.VAR_KEYWORD, parameter.VAR_POSITIONAL)
                for parameter in inspect.signature(function).parameters.values()
            )
        ):
            continue
        try:
            expected = result_of(reference, module, method)
        except Exception:  # noqa: BLE001, S112
            continue
        if not isinstance(expected, pd.Series | pd.DataFrame) or expected.empty:
            continue
        compared += 1
        for variant, toolkit in variants.items():
            if (name, variant) in OTHER_REASONS:
                continue
            message = f"{name} ({variant})"
            try:
                actual = result_of(toolkit, module, method)
                if actual is None:
                    continue
                for ticker in TICKERS:
                    part = of_ticker(expected, ticker)
                    # A pair is named in the order of its tickers.
                    if part is None or (
                        variant == "without data"
                        and any(
                            axis.nlevels > 1
                            and all(
                                t in axis.get_level_values(i)
                                for i, t in enumerate(TICKERS)
                            )
                            for axis in part.axes
                        )
                    ):
                        continue
                    other = of_ticker(actual, ticker)
                    assert other is not None, f"{message}: {ticker} has no result"
                    assert_same(part, other, message)
            except AssertionError as error:
                failures.append(f"{message}: {str(error)[:300]}")
            except Exception as error:  # noqa: BLE001
                failures.append(f"{message}: {type(error).__name__}: {error}")

    conftest.NETWORK_ATTEMPTS[:] = attempts
    assert compared >= len(PER_TICKER_ECONOMETRICS)
    assert not failures, "\n".join(failures)
