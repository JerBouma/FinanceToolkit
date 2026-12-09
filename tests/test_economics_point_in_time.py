"""Economics point in time: FRED's first releases, indexed by the day they were published."""

import re

import numpy as np
import pandas as pd
import pytest

from financetoolkit import Economics, Toolkit
from financetoolkit.economics import helpers as economics_helpers
from financetoolkit.fixedincome.sources import fred_model
from financetoolkit.utilities.error_model import InvalidArgumentError

FRED_KEY = "a" * 32

# Nonfarm payrolls of four months as first published and as revised since, with the day the
# Employment Situation report first published each month.
FIRST_RELEASES = {
    "2024-07-01": ("158900", "2024-08-02"),
    "2024-08-01": ("159042", "2024-09-06"),
    "2024-09-01": ("159296", "2024-10-04"),
    "2024-10-01": ("159005", "2024-11-01"),
}
REVISED = {
    "2024-07-01": 157700,
    "2024-08-01": 157778,
    "2024-09-01": 157912,
    "2024-10-01": 157945,
}


class Response:
    """A FRED answer of observations."""

    def __init__(self, observations: list[dict]):
        self.observations = observations

    def json(self) -> dict:
        return {"observations": self.observations}


def fake_fred(requested: list[str]):
    """A FRED API that answers the first releases of PAYEMS with output_type=4 and the revised values otherwise."""

    def get_request(url, timeout=30):
        requested.append(url)
        if "output_type=4" in url:
            return Response(
                [
                    {"realtime_start": published, "date": date, "value": value}
                    for date, (value, published) in FIRST_RELEASES.items()
                ]
            )
        return Response(
            [{"date": date, "value": str(value)} for date, value in REVISED.items()]
        )

    return get_request


@pytest.fixture
def requested(monkeypatch):
    urls: list[str] = []
    monkeypatch.setattr(fred_model, "get_request", fake_fred(urls))
    return urls


def economics(point_in_time: bool = True, fred_api_key: str = FRED_KEY) -> Economics:
    return Economics(
        start_date="2024-07-01",
        end_date="2024-12-31",
        fred_api_key=fred_api_key,
        point_in_time=point_in_time,
        use_cached_data=False,
    )


def test_first_releases_are_requested_with_their_publication_days(requested):
    with fred_model.collect_first_releases() as publication_dates:
        data = fred_model.fetch_single_series(
            "PAYEMS", "2024-07-01", "2024-10-31", FRED_KEY
        )

    assert (
        "realtime_start=1776-07-04&realtime_end=9999-12-31&output_type=4"
        in requested[0]
    )
    assert data["PAYEMS"].tolist() == [158900, 159042, 159296, 159005]
    assert list(data.columns) == ["PAYEMS"]
    assert publication_dates["PAYEMS"].dt.strftime("%Y-%m-%d").tolist() == [
        published for _, published in FIRST_RELEASES.values()
    ]
    # Outside the block the latest values are requested again.
    assert not fred_model.collects_first_releases()
    latest = fred_model.fetch_single_series(
        "PAYEMS", "2024-07-01", "2024-10-31", FRED_KEY
    )
    assert "output_type" not in requested[-1]
    assert latest["PAYEMS"].tolist() == list(REVISED.values())


def test_first_releases_are_not_interpolated(monkeypatch):
    observations = {
        "A": [("2024-01-01", "1"), ("2024-01-02", "."), ("2024-01-03", "3")],
        "B": [("2024-01-01", "5"), ("2024-01-02", "6"), ("2024-01-03", "7")],
    }

    def get_request(url, timeout=30):
        series_id = re.search(r"series_id=(\w+)", url).group(1)
        return Response(
            [
                {"realtime_start": date, "date": date, "value": value}
                for date, value in observations[series_id]
            ]
        )

    monkeypatch.setattr(fred_model, "get_request", get_request)

    with fred_model.collect_first_releases():
        data = fred_model.get_fred_data(
            ["A", "B"], "2024-01-01", "2024-01-03", FRED_KEY
        )

    # The gap would otherwise be filled with the value published after it.
    assert np.isnan(data["A"].iloc[1])


def test_rows_are_indexed_by_the_day_they_were_published():
    months = pd.period_range("2024-01", "2024-06", freq="M")
    data = pd.DataFrame({"United States": np.arange(6.0)}, index=months)
    published = pd.Series(
        pd.to_datetime(
            [
                "2024-02-02",
                "2024-03-08",
                "2024-04-05",
                "2024-05-03",
                "2024-06-07",
                "2024-07-05",
            ]
        ),
        index=pd.PeriodIndex(
            [
                "2024-01-01",
                "2024-02-01",
                "2024-03-01",
                "2024-04-01",
                "2024-05-01",
                "2024-06-01",
            ],
            freq="D",
        ),
    )
    # March and April are published together, as after a shutdown.
    published.iloc[2] = published.iloc[3]

    result = economics_helpers.index_by_publication_date(
        data, {"PAYEMS": published}, end_date="2024-06-30"
    )

    assert result.index.strftime("%Y-%m-%d").tolist() == [
        "2024-02-02",
        "2024-03-08",
        "2024-05-03",
        "2024-06-07",
    ]
    # The latest month of a day is kept, and June, published in July, is after the end date.
    assert result["United States"].tolist() == [0.0, 1.0, 3.0, 4.0]
    assert result.index.name == "Published"


def test_a_quarter_is_published_with_its_last_month():
    quarters = pd.period_range("2024Q1", "2024Q2", freq="Q")
    data = pd.DataFrame({"United States": [1.0, 2.0]}, index=quarters)
    published = pd.Series(
        pd.to_datetime(
            ["2024-02-10", "2024-03-10", "2024-04-10", "2024-05-10", "2024-06-10"]
        ),
        index=pd.PeriodIndex(
            ["2024-01-01", "2024-02-01", "2024-03-01", "2024-04-01", "2024-05-01"],
            freq="D",
        ),
    )

    result = economics_helpers.index_by_publication_date(data, {"JTSJOR": published})

    # The second quarter is published with May, its last month published so far.
    assert result.index.strftime("%Y-%m-%d").tolist() == ["2024-04-10", "2024-06-10"]


def test_rows_dated_by_day_take_the_observations_up_to_them():
    dates = pd.DatetimeIndex(["2024-01-31", "2024-02-29"])
    data = pd.DataFrame({"United States": [1.0, 2.0]}, index=dates)
    published = pd.Series(
        pd.to_datetime(["2024-01-12", "2024-02-09", "2024-03-08"]),
        index=pd.PeriodIndex(["2024-01-06", "2024-01-27", "2024-02-24"], freq="D"),
    )

    result = economics_helpers.index_by_publication_date(data, {"ICSA": published})

    assert result.index.strftime("%Y-%m-%d").tolist() == ["2024-02-09", "2024-03-08"]


def test_point_in_time_returns_the_first_releases_by_publication_day(requested):
    payrolls = economics().get_nonfarm_payrolls()

    assert payrolls.index.strftime("%Y-%m-%d").tolist() == [
        "2024-08-02",
        "2024-09-06",
        "2024-10-04",
        "2024-11-01",
    ]
    assert payrolls["United States"].tolist() == [158900, 159042, 159296, 159005]

    # Without point_in_time, the revised values by month.
    revised = economics(point_in_time=False).get_nonfarm_payrolls()
    assert revised["United States"].tolist() == list(REVISED.values())


def test_growth_is_calculated_on_the_first_releases(requested):
    growth = economics().get_nonfarm_payrolls(growth=True)

    first = [158900, 159042, 159296, 159005]
    expected = [current / previous - 1 for previous, current in zip(first, first[1:])]
    # July has no month before it, so its empty row is left out.
    assert growth.index.strftime("%Y-%m-%d").tolist() == [
        "2024-09-06",
        "2024-10-04",
        "2024-11-01",
    ]
    assert growth["United States"].tolist() == pytest.approx(np.round(expected, 4))


def test_a_method_without_first_releases_is_left_out(requested, caplog):
    result = economics().get_unemployment_rate()

    assert result.empty
    assert requested == []
    assert "get_unemployment_rate is left out with point_in_time=True" in caplog.text


def test_point_in_time_needs_a_fred_api_key(requested, caplog):
    result = economics(fred_api_key="").get_nonfarm_payrolls()

    assert result.empty
    assert "needs a FRED API key with point_in_time=True" in caplog.text


def get_producer_price_index(self, countries=None):
    """A method with Germany from another source and the United States from FRED."""
    fred_model.fetch_single_series("PAYEMS", "2024-07-01", "2024-10-31", FRED_KEY)
    return pd.DataFrame(
        {"Germany": [1.0, 2.0, 3.0, 4.0], "United States": [5.0, 6.0, 7.0, 8.0]},
        index=pd.period_range("2024-07", "2024-10", freq="M"),
    )


def test_only_the_united_states_come_from_fred(requested, caplog):
    served = economics_helpers._serve_point_in_time(get_producer_price_index)

    result = served(economics())

    assert list(result.columns) == ["United States"]
    assert result["United States"].tolist() == [5.0, 6.0, 7.0, 8.0]
    assert "leaves out Germany" in caplog.text


def test_inflation_adjusted_retail_sales_are_refused(requested):
    with pytest.raises(InvalidArgumentError):
        economics().get_retail_sales(inflation_adjusted=True)


def test_the_toolkit_passes_point_in_time_on():
    toolkit = Toolkit(
        ["AAPL"], start_date="2024-01-01", end_date="2024-12-31", point_in_time=True
    )

    assert toolkit.economics._point_in_time


# Payrolls as first published around the turn of 2023, with the day each report came out.
TURN_OF_THE_YEAR = {
    "2023-10-01": ("156874", "2023-11-03"),
    "2023-11-01": ("157087", "2023-12-08"),
    "2023-12-01": ("157232", "2024-01-05"),
    "2024-01-01": ("157700", "2024-02-02"),
    "2024-02-01": ("157975", "2024-03-08"),
}


def fake_fred_in_range(url, timeout=30):
    """A FRED API that answers the first releases observed between observation_start and observation_end."""
    start = re.search(r"observation_start=([\d-]+)", url).group(1)
    end = re.search(r"observation_end=([\d-]+)", url).group(1)
    return Response(
        [
            {"realtime_start": published, "date": date, "value": value}
            for date, (value, published) in TURN_OF_THE_YEAR.items()
            if start <= date <= end
        ]
    )


@pytest.mark.parametrize(
    ("start_date", "end_date", "expected"),
    [
        ("2024-01-01", "2024-02-29", {"2024-01-05": 157232, "2024-02-02": 157700}),
        (
            "2023-12-01",
            "2024-02-29",
            {"2023-12-08": 157087, "2024-01-05": 157232, "2024-02-02": 157700},
        ),
        ("2024-01-01", "2024-01-31", {"2024-01-05": 157232}),
    ],
)
def test_both_dates_apply_to_the_publication_day(
    monkeypatch, start_date, end_date, expected
):
    monkeypatch.setattr(fred_model, "get_request", fake_fred_in_range)

    payrolls = Economics(
        start_date=start_date,
        end_date=end_date,
        fred_api_key=FRED_KEY,
        point_in_time=True,
        use_cached_data=False,
    ).get_nonfarm_payrolls()

    # December's report of 5 January lies in every range, although December lies before two of the starts, and
    # November's report of 8 December only in the range that starts on 1 December.
    assert payrolls["United States"].to_dict() == {
        pd.Timestamp(day): value for day, value in expected.items()
    }


def test_growth_of_the_first_release_in_the_range_takes_the_month_before(
    monkeypatch,
):
    monkeypatch.setattr(fred_model, "get_request", fake_fred_in_range)

    growth = Economics(
        start_date="2024-01-01",
        end_date="2024-01-31",
        fred_api_key=FRED_KEY,
        point_in_time=True,
        use_cached_data=False,
    ).get_nonfarm_payrolls(growth=True)

    assert growth["United States"].tolist() == pytest.approx(
        [round(157232 / 157087 - 1, 4)]
    )


def test_a_range_without_a_release_says_so(monkeypatch, caplog):
    monkeypatch.setattr(fred_model, "get_request", fake_fred_in_range)

    payrolls = Economics(
        start_date="2024-01-06",
        end_date="2024-02-01",
        fred_api_key=FRED_KEY,
        point_in_time=True,
        use_cached_data=False,
    ).get_nonfarm_payrolls()

    assert payrolls.empty
    assert (
        "get_nonfarm_payrolls has no release published between 2024-01-06 and "
        "2024-02-01 with point_in_time=True" in caplog.text
    )
