"""Factor Data Model Tests"""

import re

import numpy as np
import pandas as pd
import pytest

from financetoolkit.performance import factor_data_model

Q_FACTOR_FILE = """date,R_F,R_MKT,R_ME,R_IA,R_ROE,R_EG
2025-12-30,0.0142,-0.2048,-0.5445,0.2290,-0.0780,0.0392
2025-12-31,0.0142,-0.7649,0.0247,0.1510,-0.1252,-0.1817
"""

LIQUIDITY_FILE = """% LIQUIDITY FACTORS OF PASTOR AND STAMBAUGH (JPE 2003) UPDATED THROUGH DEC 2025
% Column 1: Month
%
% Month\tAgg Liq.\tInnov Liq (eq8)\tTraded Liq (LIQ_V)
196712\t -0.01753789\t  0.00425841\t-99
196801\t -0.02152300\t  0.00277600\t -0.02725400\t
"""

BROKER_DEALER_FILE = (
    '"Series Description","Security brokers and dealers; total financial assets ",'
    '"Security brokers and dealers; total liabilities "\n'
    '"Unit:","Currency","Currency"\n'
    '"Multiplier:","1000000","1000000"\n'
    '"Currency:","USD","USD"\n'
    '"Unique Identifier: ","Z1/Z1/FL664090005.Q","Z1/Z1/FL664190005.Q"\n'
    '"Time Period","FL664090005.Q","FL664190005.Q"\n'
    "2026Q1,6689105,6277290\n"
    "2026Q2,7241760,6803297\n"
)


def test_read_q_factor_file_gives_decimals_per_day():
    factors = factor_data_model.read_q_factor_file(Q_FACTOR_FILE)

    assert list(factors.columns) == ["RF", "MKT", "ME", "IA", "ROE", "EG"]
    assert factors.index.freqstr == "D"
    assert np.isclose(factors.loc["2025-12-31", "MKT"], -0.007649)
    assert np.isclose(factors.loc["2025-12-30", "RF"], 0.000142)


def test_read_q_factor_file_rejects_another_layout():
    with pytest.raises(ValueError, match="R_ROE"):
        factor_data_model.read_q_factor_file("date,R_F,R_MKT\n2025-12-31,1,2\n")


def test_read_liquidity_factor_file_marks_missing_months():
    liquidity = factor_data_model.read_liquidity_factor_file(LIQUIDITY_FILE)

    assert list(liquidity.columns) == ["Level", "Innovation", "Traded"]
    assert np.isnan(liquidity.loc["1967-12", "Traded"])
    assert np.isclose(liquidity.loc["1968-01", "Innovation"], 0.002776)
    assert np.isclose(liquidity.loc["1968-01", "Traded"], -0.027254)

    with pytest.raises(ValueError, match="changed its layout"):
        factor_data_model.read_liquidity_factor_file("% notes only\n")


def test_read_broker_dealer_file_and_leverage():
    balance_sheet = factor_data_model.read_broker_dealer_file(BROKER_DEALER_FILE)

    assert balance_sheet.loc["2026Q2", "Total Financial Assets"] == 7241760
    leverage = factor_data_model.get_broker_dealer_leverage(
        balance_sheet["Total Financial Assets"], balance_sheet["Total Liabilities"]
    )
    assert np.isclose(leverage.loc["2026Q2"], 7241760 / (7241760 - 6803297))

    # Negative equity, as in the 1950s, has no leverage.
    assert np.isnan(
        factor_data_model.get_broker_dealer_leverage(
            pd.Series([10.0]), pd.Series([12.0])
        ).iloc[0]
    )


def test_leverage_factor_is_the_residual_of_expanding_seasonal_dummies():
    rng = np.random.default_rng(8)
    quarters = pd.period_range("1966Q1", periods=48, freq="Q")
    seasonal = np.tile([0.05, -0.02, 0.01, -0.04], 12)
    leverage = pd.Series(
        20 * np.exp(np.cumsum(seasonal + rng.normal(0, 0.03, 48))), index=quarters
    )

    factor = factor_data_model.get_leverage_factor(leverage)

    # An independent version: a regression on four quarterly dummies on the data up to each quarter.  # noqa: E501
    changes = np.log(leverage).diff().loc["1968Q1":]
    dummies = pd.get_dummies(changes.index.quarter).to_numpy(dtype=float)
    expected = {}
    for end in range(len(changes)):
        if dummies[: end + 1, changes.index[end].quarter - 1].sum() < 2:
            continue
        coefficients = np.linalg.lstsq(
            dummies[: end + 1], changes.to_numpy()[: end + 1], rcond=None
        )[0]
        expected[changes.index[end]] = changes.iloc[end] - dummies[end] @ coefficients

    expected = pd.Series(expected)
    pd.testing.assert_series_equal(
        factor.dropna(), expected, check_names=False, check_freq=False
    )
    assert factor.index[0] == pd.Period("1968Q1", "Q")
    assert factor.loc["1968Q1":"1968Q4"].isna().all()


def test_find_linked_file_takes_the_current_year(monkeypatch):
    class Response:
        text = '<a href="/uploads/1/q5_factors_daily_2025.csv">Daily</a>'

    monkeypatch.setattr(
        factor_data_model, "get_request", lambda *args, **kwargs: Response()
    )

    assert (
        factor_data_model.find_linked_file(
            "https://global-q.org/factors.html",
            factor_data_model.GLOBAL_Q_FILE_PATTERN,
        )
        == "https://global-q.org/uploads/1/q5_factors_daily_2025.csv"
    )

    Response.text = "<p>No files</p>"
    with pytest.raises(ValueError, match=re.escape("changed its layout")):
        factor_data_model.find_linked_file(
            "https://global-q.org/factors.html",
            factor_data_model.GLOBAL_Q_FILE_PATTERN,
        )


def test_an_empty_broker_dealer_file_is_not_taken_for_a_changed_layout():
    with pytest.raises(ValueError, match="empty file"):
        factor_data_model.read_broker_dealer_file("")
