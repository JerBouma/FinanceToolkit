"""Style Analysis and Regional Factor Tests"""

import copy
import io
import itertools
import zipfile

import numpy as np
import pandas as pd
import pytest

from financetoolkit.performance import performance_controller, performance_model
from financetoolkit.utilities.error_model import InvalidArgumentError


def zipped(text: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("factors.csv", text)
    return buffer.getvalue()


def test_regional_factor_files_are_read():
    text = (
        "This file was created using the 202608 Bloomberg database.\n\n"
        "Missing data are indicated by -99.99.\n\n\n\n"
        ",Mkt-RF,SMB,HML,RMW,CMA,RF\n"
        "19900702    ,0.69   ,-0.08   ,-0.33    ,0.21    ,0.00    ,0.03\n"
        "19900703    ,-99.99   ,0.10   ,0.20    ,0.30    ,0.40    ,0.03\n"
    )

    factors = performance_model.read_factor_file(zipped(text))

    assert list(factors.columns) == ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"]
    assert factors.loc[pd.Period("1990-07-02", "D"), "Mkt-RF"] == pytest.approx(0.0069)
    assert np.isnan(factors.loc[pd.Period("1990-07-03", "D"), "Mkt-RF"])


def test_united_states_factor_files_are_read():
    text = (
        "This file was created by using the 202608 CRSP database.\n"
        "The Tbill return is the simple daily rate.\n\n"
        ",Mkt-RF,SMB,HML,RF\n"
        "19630701,   -0.67,    0.00,   -0.33,    0.01\n\n"
        "Copyright 2026 Eugene F. Fama and Kenneth R. French\n"
    )

    factors = performance_model.read_factor_file(zipped(text))

    assert len(factors) == 1
    assert factors.iloc[0]["Mkt-RF"] == pytest.approx(-0.0067)


def test_factor_urls_per_region():
    assert performance_model.factor_url().endswith(
        "F-F_Research_Data_5_Factors_2x3_daily_CSV.zip"
    )
    assert performance_model.factor_url("Europe", "momentum").endswith(
        "Europe_Mom_Factor_Daily_CSV.zip"
    )
    with pytest.raises(ValueError, match="region must be one of 'United States'"):
        performance_model.factor_url("Mars")


def test_style_analysis_recovers_the_mix():
    rng = np.random.default_rng(0)
    styles = pd.DataFrame(
        rng.normal(0.006, 0.04, (120, 4)), columns=["Growth", "Value", "Small", "Bonds"]
    )
    fund = 0.5 * styles["Growth"] + 0.3 * styles["Value"] + 0.2 * styles["Bonds"]
    fund = fund + rng.normal(0.001, 0.003, 120)

    result = performance_model.get_style_analysis(fund, styles)

    assert result[["Growth", "Value", "Small", "Bonds"]].to_numpy() == pytest.approx(
        [0.5, 0.3, 0.0, 0.2], abs=0.03
    )
    assert result[["Growth", "Value", "Small", "Bonds"]].sum() == pytest.approx(1)
    assert result["R Squared"] > 0.95  # noqa: PLR2004
    assert result["Selection Return"] == pytest.approx(0.012, abs=0.006)


def test_style_weights_are_exact_for_a_noise_free_mix():
    # Sharpe (1992) minimises the variance of the tracking difference, which is zero at the
    # weights the fund was built from, so the weights come back exactly (up to the optimiser).
    rng = np.random.default_rng(7)
    styles = pd.DataFrame(
        rng.normal(0.006, 0.04, (120, 3)), columns=["Growth", "Value", "Bonds"]
    )
    fund = 0.55 * styles["Growth"] + 0.45 * styles["Bonds"]

    weights = performance_model.get_style_weights(fund, styles)

    assert weights.to_numpy() == pytest.approx([0.55, 0.0, 0.45], abs=1e-7)


def test_style_analysis_on_the_toolkit(performance_module):
    result = performance_module.get_style_analysis("MSFT, Benchmark", period="weekly")

    assert list(result.index) == ["AAPL"]
    assert result.loc["AAPL", ["MSFT", "Benchmark"]].sum() == pytest.approx(1, abs=1e-3)

    rolling = performance_module.get_style_analysis(
        ["MSFT", "Benchmark"], period="weekly", rolling=52
    )
    assert ("AAPL", "R Squared") in rolling.columns


def test_factor_urls_use_the_published_spelling():
    # Only Asia Pacific ex Japan publishes its momentum file as "MOM".
    assert performance_model.factor_url("Asia Pacific ex Japan", "momentum").endswith(
        "/Asia_Pacific_ex_Japan_MOM_Factor_Daily_CSV.zip"
    )
    assert performance_model.factor_url("Japan", "three").endswith(
        "/Japan_3_Factors_Daily_CSV.zip"
    )
    assert performance_model.factor_url("United States", "momentum").endswith(
        "/F-F_Momentum_Factor_daily_CSV.zip"
    )


def exact_style_weights(fund: np.ndarray, styles: np.ndarray) -> np.ndarray:
    """The exact style weights: the best of the equality-constrained solutions on every
    set of styles with a positive weight (the problem is a convex quadratic programme, so the
    best feasible candidate is the optimum)."""
    covariance = np.cov(np.column_stack([fund, styles]), rowvar=False, ddof=1)
    style_covariance, fund_covariance = covariance[1:, 1:], covariance[1:, 0]
    count = styles.shape[1]
    best_objective, best_weights = np.inf, None

    for size in range(1, count + 1):
        for subset in itertools.combinations(range(count), size):
            chosen = list(subset)
            system = np.zeros((size + 1, size + 1))
            system[:size, :size] = 2 * style_covariance[np.ix_(chosen, chosen)]
            system[:size, size] = system[size, :size] = 1
            solution = np.linalg.solve(
                system, np.append(2 * fund_covariance[chosen], 1)
            )
            weights = np.zeros(count)
            weights[chosen] = solution[:size]
            if (weights < 0).any():
                continue
            objective = (
                weights @ style_covariance @ weights - 2 * weights @ fund_covariance
            )
            if objective < best_objective:
                best_objective, best_weights = objective, weights

    return best_weights


@pytest.mark.parametrize(
    "true_weights",
    [
        # Every weight positive: the bounds are inactive.
        [0.5, 0.3, 0.2],
        # A style the fund is short of: its weight sits at the lower bound of zero.
        [0.9, -0.2, 0.3],
    ],
)
def test_style_weights_match_the_exact_solution_on_daily_returns(true_weights):
    rng = np.random.default_rng(7)
    market = rng.normal(0.0004, 0.01, (504, 1))
    styles = pd.DataFrame(
        market + rng.normal(0, 0.005, (504, 3)), columns=["Growth", "Value", "Small"]
    )
    fund = styles @ np.array(true_weights) + rng.normal(0, 0.002, 504)

    result = performance_model.get_style_analysis(fund, styles, periods_per_year=252)

    assert result[["Growth", "Value", "Small"]].to_numpy() == pytest.approx(
        exact_style_weights(fund.to_numpy(), styles.to_numpy()), abs=1e-6
    )


def test_style_analysis_without_enough_observations_is_nan():
    rng = np.random.default_rng(1)
    styles = pd.DataFrame(rng.normal(0, 0.01, (3, 3)), columns=["A", "B", "C"])

    result = performance_model.get_style_analysis(styles["A"], styles)

    assert list(result.index) == [
        "A",
        "B",
        "C",
        "R Squared",
        "Selection Return",
        "Tracking Error",
    ]
    assert result.isna().all()


def test_rolling_style_analysis_measures_selection_out_of_sample():
    rng = np.random.default_rng(3)
    index = pd.period_range("2010-01", periods=90, freq="M")
    styles = pd.DataFrame(
        rng.normal(0.006, 0.04, (90, 3)), index=index, columns=["A", "B", "C"]
    )
    fund = 0.7 * styles["A"] + 0.3 * styles["C"] + rng.normal(0.001, 0.005, 90)
    # The fund lists late: its first windows have too few returns to estimate.
    fund.iloc[:40] = np.nan

    rolling = performance_model.get_style_analysis(fund, styles, window=36)

    assert list(rolling.index) == list(index[35:])
    # A window with no more returns than styles is NaN, the next one is estimated.
    assert rolling.loc[index[42]].isna().all()
    assert rolling.loc[index[43], ["A", "B", "C"]].notna().all()
    # The weights of a window are those of its own 36 months.
    window = slice(index[89 - 35], index[89])
    assert rolling.loc[index[89]].iloc[:6].to_numpy() == pytest.approx(
        performance_model.get_style_analysis(
            fund.loc[window], styles.loc[window]
        ).to_numpy()
    )
    # The out-of-sample selection return of a month uses the weights of the window that
    # ends a month earlier, and the first estimate has no earlier one.
    previous_weights = rolling.loc[index[59], ["A", "B", "C"]].to_numpy()
    assert rolling.loc[index[60], "Out-of-Sample Selection Return"] == pytest.approx(
        fund.loc[index[60]] - styles.loc[index[60]].to_numpy() @ previous_weights
    )
    assert np.isnan(rolling.loc[index[43], "Out-of-Sample Selection Return"])
    assert rolling.loc[index[44] :, "Out-of-Sample Selection Return"].notna().all()


def test_style_analysis_keeps_the_funds_with_enough_data(performance_module):
    module = copy.copy(performance_module)
    weekly = module._historical_data["weekly"].copy()
    # MSFT lists a week before the end: one return is too few for even one style.
    weekly.loc[weekly.index[:-1], ("Return", "MSFT")] = np.nan
    # A copy of the lazily loaded periods, so the daily data still loads when no test read it yet.
    historical_data = copy.copy(module._historical_data)
    historical_data["weekly"] = weekly
    module._historical_data = historical_data

    result = module.get_style_analysis("Benchmark", period="weekly")

    assert result.loc["MSFT"].isna().all()
    assert result.loc["AAPL", "Benchmark"] == pytest.approx(1)

    rolling = module.get_style_analysis("Benchmark", period="weekly", rolling=10)
    assert rolling["MSFT"].isna().all().all()
    assert rolling[("AAPL", "R Squared")].notna().all()


def test_rolling_style_analysis_on_the_toolkit_starts_with_a_full_window(
    performance_module,
):
    returns = performance_module._historical_data["weekly"]["Return"].loc[
        "2019-12-31":"2023-01-01"
    ]

    rolling = performance_module.get_style_analysis(
        ["MSFT", "Benchmark"], period="weekly", rolling=52
    )

    # The first week has no return, so the first full window ends a week later.
    assert returns.iloc[0].isna().all()
    assert rolling.index[0] == returns.index[52]
    assert ("AAPL", "Out-of-Sample Selection Return") in rolling.columns
    assert np.isnan(rolling[("AAPL", "Out-of-Sample Selection Return")].iloc[0])
    assert rolling[("AAPL", "Out-of-Sample Selection Return")].iloc[1:].notna().all()


def test_a_constant_fund_has_no_r_squared():
    from financetoolkit.performance import performance_model

    rng = np.random.default_rng(3)
    styles = pd.DataFrame(rng.normal(0, 0.01, (252, 2)), columns=["A", "B"])

    # A constant series has a variance of about 1e-36 in floating point, not exactly zero.
    for value in (0.01, 0.013, 0.0004):
        result = performance_model.get_style_analysis(
            pd.Series(value, index=styles.index), styles
        )
        assert np.isnan(result["R Squared"])


def test_style_analysis_retrieves_styles_outside_the_toolkit(performance_module):
    module = copy.copy(performance_module)
    weekly = module._historical_data["weekly"]["Return"]
    requested = []

    def returns_function(tickers, period):
        requested.append((tickers, period))
        # Stand-ins for the style indices: the benchmark's returns under their names.
        return pd.DataFrame(dict.fromkeys(tickers, weekly["Benchmark"]))

    module._returns_function = returns_function
    result = module.get_style_analysis(period="weekly")

    assert requested == [(performance_controller.STYLE_TICKERS, "weekly")]
    assert list(result.columns[:6]) == performance_controller.STYLE_TICKERS
    assert {"AAPL", "MSFT"} <= set(result.index)
    assert result.loc[
        "AAPL", performance_controller.STYLE_TICKERS
    ].sum() == pytest.approx(1, abs=1e-3)

    # Without a way to retrieve them, styles outside the Toolkit are refused.
    module._returns_function = None
    with pytest.raises(InvalidArgumentError, match="are not part of the Toolkit"):
        module.get_style_analysis(period="weekly")


def test_style_returns_on_dates_the_toolkit_lacks_stay_in_date_order(
    performance_module,
):
    module = copy.copy(performance_module)
    daily = module._historical_data["daily"]["Return"]
    # A Saturday inside the range that only the style indices have, as a holiday of the funds' exchange would give.  # noqa: E501
    extra_day = pd.Period("2021-06-12", freq="D")
    assert extra_day not in daily.index

    def returns_function(tickers, period):  # noqa: ARG001
        styles = pd.DataFrame(dict.fromkeys(tickers, daily["Benchmark"]))
        return pd.concat(
            [styles, pd.DataFrame(0.0, index=[extra_day], columns=tickers)]
        )

    module._returns_function = returns_function
    rolling = module.get_style_analysis(period="daily", rolling=252)

    assert rolling.index.is_monotonic_increasing
    assert extra_day in rolling.index


def test_a_style_analysis_beyond_the_history_is_explained(caplog):
    from financetoolkit import Toolkit

    # Two yearly returns (2022 and the first day of 2023), too few for the weights of two styles.
    toolkit = Toolkit(
        tickers=["AAPL", "MSFT"],
        historical=pd.read_pickle("tests/datasets/historical_dataset.pickle"),
        convert_currency=False,
        start_date="2021-06-01",
        end_date="2023-01-01",
        sleep_timer=False,
    )
    toolkit._daily_risk_free_rate = pd.read_pickle(
        "tests/datasets/risk_free_rate.pickle"
    )
    toolkit._daily_treasury_data = pd.read_pickle("tests/datasets/treasury_data.pickle")

    with caplog.at_level("WARNING", logger="financetoolkit"):
        result = toolkit.performance.get_style_analysis(
            "MSFT, Benchmark", period="yearly"
        )

    assert result.isna().all().all()
    assert (
        "No style analysis data is available for AAPL: the weights of 2 styles need 3 yearly "
        "returns on dates the fund and every style have one. There are 2."
    ) in caplog.text


# The layout of Ken French's daily portfolio files: description lines, a value-weighted block and
# an equal-weighted block (each a title, a header starting with a comma and 8-digit dates), the
# missing markers -99.99 and -999 and the copyright line.
PORTFOLIO_FILE = (
    "This file was created using the 202610 CRSP database.\n"
    "It contains value- and equal-weighted returns for 49 industry portfolios.\n\n"
    "Missing data are indicated by -99.99 or -999.\n\n\n"
    "  Average Value Weighted Returns -- Daily\n"
    ",Agric,Food,Soda\n"
    "19260701,   0.56,  -0.07, -99.99\n"
    "19260702,   0.29,   0.06,  -999\n"
    "19260706,  -0.33,   0.18,   1.25\n\n\n"
    "  Average Equal Weighted Returns -- Daily\n"
    ",Agric,Food,Soda\n"
    "19260701,   1.10,  -0.20, -99.99\n"
    "19260702,  -0.40,   0.30,  -999\n"
    "19260706,   0.05,   0.10,   2.00\n\n"
    "Copyright 2026 Eugene F. Fama and Kenneth R. French\n"
)


def test_portfolio_files_are_read_per_weighting():
    value = performance_model.read_factor_file(
        zipped(PORTFOLIO_FILE), "Average Value Weighted Returns"
    )
    equal = performance_model.read_factor_file(
        zipped(PORTFOLIO_FILE), "Average Equal Weighted Returns"
    )

    # Each block on its own: three unique days, never the dates of the other block again.
    for returns in (value, equal):
        assert list(returns.columns) == ["Agric", "Food", "Soda"]
        assert returns.index.is_unique and len(returns) == 3
        assert str(returns.index[0]) == "1926-07-01"
        # Both missing markers are NaN, never a return of -99.99%.
        assert returns["Soda"].iloc[:2].isna().all()

    assert value.loc[pd.Period("1926-07-01", "D"), "Agric"] == pytest.approx(0.0056)
    assert equal.loc[pd.Period("1926-07-01", "D"), "Agric"] == pytest.approx(0.011)
    assert equal.loc[pd.Period("1926-07-06", "D"), "Soda"] == pytest.approx(0.02)

    # Without a block the first one is read, as for the factor files.
    pd.testing.assert_frame_equal(
        performance_model.read_factor_file(zipped(PORTFOLIO_FILE)), value
    )


def test_portfolio_sets_are_downloaded_per_weighting(monkeypatch):
    requested = []

    class Response:
        content = zipped(PORTFOLIO_FILE)

    def fake_get_request(url, **kwargs):  # noqa: ARG001
        requested.append(url)
        return Response()

    monkeypatch.setattr(performance_model, "get_request", fake_get_request)
    monkeypatch.setattr(performance_model, "_factor_files", {})
    monkeypatch.setattr(performance_model, "get_active_cache", lambda: None)

    value = performance_model.obtain_fama_and_french_portfolios()
    equal = performance_model.obtain_fama_and_french_portfolios(weighting="equal")

    # One file holds both weightings, so it is downloaded once.
    assert requested == [
        performance_model.KEN_FRENCH_URL + "49_Industry_Portfolios_daily_CSV.zip"
    ]
    assert value.iloc[0]["Agric"] == pytest.approx(0.0056)
    assert equal.iloc[0]["Agric"] == pytest.approx(0.011)

    with pytest.raises(InvalidArgumentError, match="portfolios must be one of"):
        performance_model.obtain_fama_and_french_portfolios("industries_10")
    with pytest.raises(InvalidArgumentError, match="weighting must be one of"):
        performance_model.obtain_fama_and_french_portfolios(weighting="market")


# The operating profitability file holds quintiles, deciles and a 30/40/30 split in one file; the
# set keeps the five quintiles, as its name says.
OPERATING_PROFITABILITY_FILE = (
    "This file was created using the 202610 CRSP database.\n\n"
    "Missing data are indicated by -99.99 or -999.\n\n\n"
    "  Average Value Weighted Returns -- Daily\n"
    ",Lo 30,Lo 20,Qnt 2,Qnt 3,Qnt 4,Hi 20,Dec 2\n"
    "19630701,   0.10,   0.20,   0.30,   0.40,   0.50,   0.60,   0.70\n\n\n"
    "  Average Equal Weighted Returns -- Daily\n"
    ",Lo 30,Lo 20,Qnt 2,Qnt 3,Qnt 4,Hi 20,Dec 2\n"
    "19630701,   1.10,   1.20,   1.30,   1.40,   1.50,   1.60,   1.70\n\n"
    "Copyright 2026 Eugene F. Fama and Kenneth R. French\n"
)


def test_portfolio_sets_of_the_library_are_downloaded_with_their_own_files(monkeypatch):
    requested = []

    class Response:
        content = zipped(OPERATING_PROFITABILITY_FILE)

    def fake_get_request(url, **kwargs):  # noqa: ARG001
        requested.append(url)
        return Response()

    monkeypatch.setattr(performance_model, "get_request", fake_get_request)
    monkeypatch.setattr(performance_model, "_factor_files", {})
    monkeypatch.setattr(performance_model, "get_active_cache", lambda: None)

    industries = performance_model.obtain_fama_and_french_portfolios("industries_12")
    quintiles = performance_model.obtain_fama_and_french_portfolios(
        "operating_profitability_5"
    )
    equal = performance_model.obtain_fama_and_french_portfolios(
        "operating_profitability_5", weighting="equal"
    )
    performance_model.obtain_fama_and_french_portfolios(
        "book_to_market_operating_profitability_25"
    )

    assert requested == [
        performance_model.KEN_FRENCH_URL + "12_Industry_Portfolios_daily_CSV.zip",
        performance_model.KEN_FRENCH_URL + "Portfolios_Formed_on_OP_Daily_CSV.zip",
        performance_model.KEN_FRENCH_URL + "25_Portfolios_BEME_OP_5x5_daily_CSV.zip",
    ]
    assert list(quintiles.columns) == ["Lo 20", "Qnt 2", "Qnt 3", "Qnt 4", "Hi 20"]
    assert list(equal.columns) == list(quintiles.columns)
    assert quintiles.iloc[0]["Lo 20"] == pytest.approx(0.002)
    assert equal.iloc[0]["Hi 20"] == pytest.approx(0.016)
    assert "Dec 2" not in quintiles.columns
    assert not industries.empty


def test_factor_returns_join_every_factor_on_its_own_history(monkeypatch):
    early = pd.period_range("1926-07-01", periods=4, freq="D")
    late = early[2:]
    three = pd.DataFrame(
        {"Mkt-RF": [0.01, 0.02, 0.03, 0.04], "SMB": 9.0, "HML": 0.001, "RF": 0.0001},
        index=early,
    )
    five = pd.DataFrame(
        {
            "Mkt-RF": [0.03, 0.04],
            "SMB": [0.002, 0.003],
            "HML": 0.001,
            "RMW": 0.004,
            "CMA": 0.005,
            "RF": 0.0001,
        },
        index=late,
    )
    momentum = pd.DataFrame({"Mom": [0.006, 0.007, 0.008]}, index=early[1:])
    urls = []

    def read(dataset):
        def fake(url):
            urls.append(url.rsplit("/", 1)[-1])
            return dataset

        return fake

    monkeypatch.setattr(
        performance_model, "obtain_fama_and_french_three_factor_dataset", read(three)
    )
    monkeypatch.setattr(performance_model, "obtain_fama_and_french_dataset", read(five))
    monkeypatch.setattr(
        performance_model, "obtain_carhart_momentum_dataset", read(momentum)
    )

    factors = performance_model.obtain_factor_returns_dataset("Europe")
    performance_model.obtain_factor_returns_dataset("Europe", monthly=True)

    # The daily files, then the monthly ones, whose long-short returns are not the daily
    # ones compounded.
    assert urls == [
        "Europe_3_Factors_Daily_CSV.zip",
        "Europe_5_Factors_Daily_CSV.zip",
        "Europe_Mom_Factor_Daily_CSV.zip",
        "Europe_3_Factors_CSV.zip",
        "Europe_5_Factors_CSV.zip",
        "Europe_Mom_Factor_CSV.zip",
    ]

    assert list(factors.columns) == ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM", "RF"]
    # The market, value and risk-free rate reach back as far as the three factor file; SMB is
    # the five factor one, so it is empty (not the three factor SMB) before that file starts.
    assert factors["Mkt-RF"].tolist() == [0.01, 0.02, 0.03, 0.04]
    assert factors["SMB"].iloc[:2].isna().all()
    assert factors["SMB"].iloc[2:].tolist() == [0.002, 0.003]
    assert np.isnan(factors["MOM"].iloc[0]) and factors["MOM"].iloc[1] == 0.006

    with pytest.raises(ValueError, match="region must be one of"):
        performance_model.obtain_factor_returns_dataset("Mars")


MONTHLY_FACTOR_FILE = (
    "This file was created using the 202610 CRSP database.\n\n"
    ",Mkt-RF,SMB,HML,RF\n"
    "193207,  33.84,   3.92,  29.48,   0.03\n"
    "193208,  37.12,  -0.48,  34.20,   0.03\n\n"
    " Annual Factors: January-December \n"
    ",Mkt-RF,SMB,HML,RF\n"
    "  1932,  -1.28,   4.42,   7.17,   0.88\n\n"
    "Copyright 2026 Eugene F. Fama and Kenneth R. French\n"
)


def test_monthly_factor_files_are_read_without_their_annual_block():
    factors = performance_model.read_factor_file(zipped(MONTHLY_FACTOR_FILE))

    # The monthly block only: the annual one below it would add a year as a month.
    assert list(factors.index.astype(str)) == ["1932-07", "1932-08"]
    assert factors.index.freqstr == "M"
    assert factors.loc[pd.Period("1932-08", "M"), "HML"] == pytest.approx(0.342)


def test_every_region_has_monthly_factor_files():
    for region in performance_model.FACTOR_REGIONS:
        for kind in ("five", "three", "momentum"):
            daily = performance_model.factor_url(region, kind)
            monthly = performance_model.factor_url(region, f"{kind}_monthly")
            assert monthly.endswith("_CSV.zip") and "aily" not in monthly
            assert monthly != daily


def test_long_short_returns_follow_the_factor_definitions():
    returns = pd.DataFrame(
        {
            "SMALL LoBM": [0.01],
            "ME1 BM2": [0.5],
            "SMALL HiBM": [0.04],
            "BIG LoBM": [0.02],
            "ME2 BM2": [0.5],
            "BIG HiBM": [0.03],
        }
    )
    legs = performance_model.LONG_SHORT_PORTFOLIOS["size_book_to_market_6"]

    result = performance_model.get_long_short_returns(
        returns, legs["long"], legs["short"], legs["names"]
    )

    # The middle portfolios are in neither leg.
    assert result.iloc[0].to_dict() == pytest.approx(
        {
            "HML": 0.035 - 0.015,
            "HML Small": 0.03,
            "HML Big": 0.01,
            "Value": 0.035,
            "Growth": 0.015,
        }
    )
