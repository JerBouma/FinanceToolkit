"""Runway Model Tests""" ""

import pandas as pd
import pytest

from financetoolkit.models.distress import runway_model


def test_get_cash_runway_as_companies_report_it():
    # From item 8 of the Appendix 4C that companies file with the ASX, in thousands: Hazer Group
    # and CurveBeam AI (September 2024) and Oneview Healthcare (September 2026), none with
    # unused finance facilities. They publish 2.56, 2.13 and 0.5 quarters.
    cash = pd.Series([8373, 10132, 2436])
    used_in_quarter = pd.Series([3276, 4747, 4757])

    months = runway_model.get_cash_runway(cash, used_in_quarter / 3)
    quarters = months / 3
    assert quarters.iloc[:2].round(2).tolist() == [2.56, 2.13]
    assert quarters.round(1).iloc[2] == 0.5
    assert months.iloc[0] == pytest.approx(8373 / 1092)


def test_the_cash_runway_is_empty_where_no_cash_is_used():
    # The ASX has a company with a positive operating cash flow answer "N/A".
    runway = runway_model.get_cash_runway(
        pd.Series([120.0, 120.0, 120.0]), pd.Series([10.0, 0.0, -10.0])
    )
    assert runway.iloc[0] == pytest.approx(12)
    assert runway.iloc[1:].isna().all()
