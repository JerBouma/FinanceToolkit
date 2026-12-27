"""Traded Swap Rates Model Tests"""

import io
import zipfile
from datetime import date

import pandas as pd
import pytest
import requests

from financetoolkit.fixedincome.sources import dtcc_model
from financetoolkit.fixedincome.swaps import swap_trade_model
from financetoolkit.utilities.error_model import InvalidArgumentError


def trade(identifier, rate="0.04", **changes):
    """A new ten-year spot SOFR swap, with the fields a case changes."""
    row = {
        "Dissemination Identifier": identifier,
        "Original Dissemination Identifier": float("nan"),
        "Action type": "NEWT",
        "Event type": "TRAD",
        "UPI FISN": "NA/Swap OIS USD",
        "UPI Underlier Name": "USD-SOFR-OIS Compound",
        "Execution Timestamp": "2026-12-23T10:00:00Z",
        "Effective Date": "2026-12-28",
        "Expiration Date": "2036-12-28",
        "Fixed rate-Leg 1": rate,
        "Fixed rate-Leg 2": float("nan"),
        "Spread-Leg 1": float("nan"),
        "Spread-Leg 2": "0",
        "Notional amount-Leg 1": "10,000,000",
        "Package indicator": "FALSE",
        "Non-standardized term indicator": "FALSE",
        "Other payment type": float("nan"),
    }
    return {**row, **changes}


def rates(*rows):
    return swap_trade_model.get_traded_swap_rates(pd.DataFrame(list(rows)))


def test_the_median_rate_the_count_and_the_notional_of_a_maturity():
    result = rates(
        trade("1", "0.040"),
        trade("2", "0.042"),
        trade("3", "0.047", **{"Notional amount-Leg 1": "250,000,000+"}),
        # The fixed rate can be on the second leg.
        trade("4", float("nan"), **{"Fixed rate-Leg 2": "0.041"}),
    )

    assert result.index.tolist() == [10]
    assert result.loc[10, "Traded Rate"] == pytest.approx(0.0415)
    assert result.loc[10, "Trades"] == 4
    assert result.loc[10, "Notional"] == 280_000_000


@pytest.mark.parametrize(
    "changes",
    [
        {"Action type": "TERM"},
        {"Event type": "NOVA"},
        {"UPI Underlier Name": "USD-Federal Funds-OIS Compound"},
        {"UPI Underlier Name": "USD-SOFR CME Term"},
        {"UPI FISN": "NA/Swap Fxd Flt USD"},
        {"Effective Date": "2027-03-10", "Expiration Date": "2037-03-10"},
        {"Expiration Date": "2036-07-01"},
        {"Spread-Leg 2": "0.001"},
        {"Other payment type": "UFRO"},
        {"Package indicator": "TRUE"},
        {"Non-standardized term indicator": "TRUE"},
    ],
)
def test_a_trade_that_is_not_a_new_par_spot_swap_is_left_out(changes):
    assert rates(trade("1"), trade("2", "0.09", **changes)).loc[10, "Trades"] == 1


def test_a_correction_replaces_the_trade_and_an_error_removes_it():
    result = rates(
        trade("1", "0.040"),
        trade("2", "0.050"),
        trade(
            "3",
            "0.044",
            **{"Action type": "CORR", "Original Dissemination Identifier": "1"},
        ),
        trade(
            "4",
            "0.050",
            **{"Action type": "EROR", "Original Dissemination Identifier": "2"},
        ),
    )

    assert result.loc[10, "Traded Rate"] == pytest.approx(0.044)
    assert result.loc[10, "Trades"] == 1


def test_no_trades_and_an_unknown_currency():
    assert swap_trade_model.get_traded_swap_rates(pd.DataFrame()).empty
    with pytest.raises(InvalidArgumentError, match="USD"):
        swap_trade_model.get_traded_swap_rates(pd.DataFrame(), "XXX")


def test_the_trades_are_read_from_the_file_of_the_day(monkeypatch):
    archive = io.BytesIO()
    frame = pd.DataFrame(
        [trade("1"), trade("2", **{"UPI FISN": "NA/Swap Fxd Flt USD"})]
    ).assign(Unused="x")
    with zipfile.ZipFile(archive, "w") as file:
        file.writestr("trades.csv", frame.to_csv(index=False))

    class Response:
        content = archive.getvalue()

    monkeypatch.setattr(dtcc_model, "get_request", lambda *args, **kwargs: Response())

    trades = dtcc_model.get_swap_trades(date(2026, 12, 23))

    assert trades["Dissemination Identifier"].tolist() == ["1"]
    assert "Unused" not in trades.columns


def test_a_day_without_a_file_has_no_trades(monkeypatch):
    def missing(*args, **kwargs):
        response = requests.Response()
        response.status_code = 404
        raise requests.exceptions.HTTPError(response=response)

    monkeypatch.setattr(dtcc_model, "get_request", missing)

    assert dtcc_model.get_swap_trades(date(2026, 12, 25)).empty


def test_an_unreachable_day_is_not_taken_for_one_without_trades(monkeypatch):
    def unreachable(*args, **kwargs):
        raise requests.exceptions.ConnectionError("no route")

    monkeypatch.setattr(dtcc_model, "get_request", unreachable)

    with pytest.raises(ValueError, match="could not be reached"):
        dtcc_model.get_swap_trades(date(2026, 11, 3))
