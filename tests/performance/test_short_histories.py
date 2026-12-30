"""A history shorter than the window of a method gives an empty result with its reason."""

import pytest

from financetoolkit.mcp_server.registry.diagnostics_model import MISSING_DATA_PATTERN
from tests import test_ticker_independence


@pytest.fixture(scope="module")
def performance():
    toolkit = test_ticker_independence.build()
    toolkit._start_date = str(test_ticker_independence.ticker_prices("AAPL").index[-5])
    return toolkit.performance


@pytest.mark.parametrize(
    ("method", "name"),
    [
        ("get_52_week_high_ratio", "52-week high"),
        ("get_information_discreteness", "information discreteness"),
        ("get_time_series_momentum", "time series momentum"),
    ],
)
def test_a_history_shorter_than_the_window_is_reported(
    performance, caplog, method, name
):
    with caplog.at_level("WARNING", logger="financetoolkit"):
        assert getattr(performance, method)().empty

    assert f"No {name} data is available for AAPL, MSFT" in caplog.text
    assert "There are 5 for each" in caplog.text
    # The answers of the MCP server take the reason from the warning by its words.
    assert MISSING_DATA_PATTERN.search(caplog.records[-1].getMessage())
