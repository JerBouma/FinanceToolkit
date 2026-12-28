"""Error Model Tests"""

# ruff: noqa: PLR2004

import inspect
import os
from unittest.mock import patch

import pandas as pd
import pytest

from financetoolkit.utilities import error_model


def test_handle_errors_decorator_preserves_function_attributes():
    """Test that handle_errors decorator preserves function attributes."""

    def test_function(x, y=5):
        """Test function docstring"""
        return x + y

    decorated_function = error_model.handle_errors(test_function)

    assert decorated_function.__name__ == test_function.__name__
    assert decorated_function.__doc__ == test_function.__doc__
    assert decorated_function.__signature__ == inspect.signature(test_function)
    assert decorated_function.__module__ == test_function.__module__


def test_handle_errors_decorator_success():
    """Test that handle_errors decorator works with successful function execution."""

    @error_model.handle_errors
    def test_function(x, y):
        return x + y

    result = test_function(2, 3)
    assert result == 5


def test_handle_errors_decorator_key_error():
    """Test handle_errors decorator with KeyError."""

    @error_model.handle_errors
    def test_function():
        raise KeyError("missing_column")

    with patch("financetoolkit.utilities.error_model.logger") as mock_logger:
        result = test_function()

        assert isinstance(result, pd.Series)
        assert result.dtype == "object"
        assert result.empty

        mock_logger.error.assert_called_once()
        error_message = mock_logger.error.call_args[0][0]
        assert "is missing from" in error_message
        assert "test_function" in str(mock_logger.error.call_args[0][1])
        assert "missing_column" in str(mock_logger.error.call_args[0][3])


def test_handle_errors_decorator_value_error():
    """Test handle_errors decorator with ValueError."""

    @error_model.handle_errors
    def test_function():
        raise ValueError("Invalid value")

    with patch("financetoolkit.utilities.error_model.logger") as mock_logger:
        result = test_function()

        assert isinstance(result, pd.Series)
        assert result.dtype == "object"
        assert result.empty

        mock_logger.error.assert_called_once()
        error_message = mock_logger.error.call_args[0][0]
        assert "could not be calculated" in error_message
        # The traceback is attached so the failing line stays identifiable.
        assert mock_logger.error.call_args[1]["exc_info"] is True


def test_handle_errors_decorator_attribute_error_is_raised():
    """An AttributeError is a defect rather than missing data, so it is not swallowed."""

    @error_model.handle_errors
    def test_function():
        raise AttributeError("'NoneType' object has no attribute 'value'")

    with patch("financetoolkit.utilities.error_model.logger") as mock_logger:
        with pytest.raises(AttributeError):
            test_function()

        mock_logger.error.assert_called_once()
        assert "indicates a defect" in mock_logger.error.call_args[0][0]


def test_handle_errors_decorator_type_error_is_raised():
    """A TypeError is a defect rather than missing data, so it is not swallowed."""

    @error_model.handle_errors
    def test_function():
        return 1 + "a"

    with patch("financetoolkit.utilities.error_model.logger"), pytest.raises(TypeError):
        test_function()


def test_handle_errors_decorator_strict_mode_raises():
    """Strict mode turns every reported failure into a raised exception."""

    @error_model.handle_errors
    def test_function():
        raise KeyError("missing_column")

    with (
        patch.dict(os.environ, {error_model.STRICT_ERRORS_ENVIRONMENT_VARIABLE: "1"}),
        patch("financetoolkit.utilities.error_model.logger"),
        pytest.raises(KeyError),
    ):
        test_function()


@pytest.mark.parametrize("error", [KeyError, ValueError])
def test_handle_errors_decorator_missing_benchmark(error):
    """Test that a metric needing an absent benchmark explains how to set one."""

    @error_model.handle_errors
    def get_beta():
        raise error("Benchmark")

    with patch("financetoolkit.utilities.error_model.logger") as mock_logger:
        result = get_beta()

    assert result.empty
    assert "benchmark_ticker" in mock_logger.error.call_args[0][0]


def test_handle_errors_decorator_raises_an_attribute_error_about_the_benchmark():
    """An AttributeError is a defect, also when its message mentions the benchmark."""

    @error_model.handle_errors
    def get_beta():
        raise AttributeError("'NoneType' object has no attribute 'Benchmark'")

    with (
        patch("financetoolkit.utilities.error_model.logger") as mock_logger,
        pytest.raises(AttributeError),
    ):
        get_beta()

    assert "indicates a defect" in mock_logger.error.call_args[0][0]


def test_handle_errors_decorator_strict_mode_raises_a_missing_benchmark(monkeypatch):
    """Test that strict mode raises a missing benchmark too."""
    monkeypatch.setenv("FINANCETOOLKIT_STRICT_ERRORS", "1")

    @error_model.handle_errors
    def get_beta():
        raise KeyError("Benchmark")

    with patch("financetoolkit.utilities.error_model.logger"), pytest.raises(KeyError):
        get_beta()


def test_handle_errors_decorator_other_errors_propagate():
    """Test that an error unrelated to the data is not turned into an empty result."""

    @error_model.handle_errors
    def interrupted():
        raise RuntimeError("Interrupted")

    with pytest.raises(RuntimeError):
        interrupted()


def test_handle_errors_decorator_zero_division_error():
    """Test handle_errors decorator with ZeroDivisionError."""

    @error_model.handle_errors
    def test_function():
        return 1 / 0

    with patch("financetoolkit.utilities.error_model.logger") as mock_logger:
        result = test_function()

        assert isinstance(result, pd.Series)
        assert result.dtype == "object"
        assert result.empty

        mock_logger.error.assert_called_once()
        error_message = mock_logger.error.call_args[0][0]
        assert "division by zero" in error_message
        assert "test_function" in str(mock_logger.error.call_args[0][1])


def test_handle_errors_decorator_index_error():
    """Test handle_errors decorator with IndexError."""

    @error_model.handle_errors
    def test_function():
        lst = [1, 2, 3]
        return lst[10]

    with patch("financetoolkit.utilities.error_model.logger") as mock_logger:
        result = test_function()

        assert isinstance(result, pd.Series)
        assert result.dtype == "object"
        assert result.empty

        mock_logger.error.assert_called_once()
        error_message = mock_logger.error.call_args[0][0]
        assert "missing data" in error_message


def test_check_for_error_messages_premium_query_parameter():
    """Test check_for_error_messages with premium query parameter error."""
    dataset_dict = {
        "AAPL": pd.DataFrame({"PREMIUM QUERY PARAMETER": ["error"]}),
        "MSFT": pd.DataFrame({"data": [1, 2, 3]}),
    }

    with patch("financetoolkit.utilities.error_model.logger") as mock_logger:
        result = error_model.check_for_error_messages(dataset_dict, "Free")

        mock_logger.error.assert_called()
        error_message = mock_logger.error.call_args[0][0]
        assert "not available under your current plan" in error_message.lower()
        assert "AAPL" not in result  # Should be removed
        assert "MSFT" in result  # Should remain


def test_check_for_error_messages_exclusive_endpoint():
    """Test check_for_error_messages with exclusive endpoint error."""
    dataset_dict = {
        "AAPL": pd.DataFrame({"EXCLUSIVE ENDPOINT": ["error"]}),
        "MSFT": pd.DataFrame({"data": [1, 2, 3]}),
    }

    with patch("financetoolkit.utilities.error_model.logger") as mock_logger:
        result = error_model.check_for_error_messages(dataset_dict, "Free")

        mock_logger.error.assert_called()
        error_message = mock_logger.error.call_args[0][0]
        assert "requires a paid plan" in error_message.lower()
        assert "AAPL" not in result


def test_check_for_error_messages_special_endpoint():
    """Test check_for_error_messages with special endpoint error."""
    dataset_dict = {
        "AAPL": pd.DataFrame({"SPECIAL ENDPOINT": ["error"]}),
        "MSFT": pd.DataFrame({"data": [1, 2, 3]}),
    }

    with patch("financetoolkit.utilities.error_model.logger") as mock_logger:
        result = error_model.check_for_error_messages(dataset_dict, "Free")

        mock_logger.error.assert_called()
        error_message = mock_logger.error.call_args[0][0]
        assert "special endpoint" in error_message.lower()
        assert "AAPL" not in result


def test_check_for_error_messages_bandwidth_limit():
    """Test check_for_error_messages with bandwidth limit error."""
    dataset_dict = {
        "AAPL": pd.DataFrame({"BANDWIDTH LIMIT REACH": ["error"]}),
        "MSFT": pd.DataFrame({"data": [1, 2, 3]}),
    }

    with patch("financetoolkit.utilities.error_model.logger") as mock_logger:
        result = error_model.check_for_error_messages(dataset_dict, "Free")

        mock_logger.error.assert_called()
        error_message = mock_logger.error.call_args[0][0]
        assert "bandwidth limit" in error_message.lower()
        assert "AAPL" not in result


def test_check_for_error_messages_limit_reach():
    """Test check_for_error_messages with limit reach error."""
    dataset_dict = {
        "AAPL": pd.DataFrame({"LIMIT REACH": ["error"]}),
        "MSFT": pd.DataFrame({"data": [1, 2, 3]}),
    }

    with patch("financetoolkit.utilities.error_model.logger") as mock_logger:
        result = error_model.check_for_error_messages(dataset_dict, "Free")

        mock_logger.error.assert_called()
        error_message = mock_logger.error.call_args[0][0]
        assert "limit from Financial Modeling Prep" in error_message
        assert "AAPL" not in result


def test_check_for_error_messages_yfinance_rate_limit():
    """Test check_for_error_messages with yfinance rate limit error."""
    dataset_dict = {
        "AAPL": pd.DataFrame({"YFINANCE RATE LIMIT REACHED": ["error"]}),
        "MSFT": pd.DataFrame({"data": [1, 2, 3]}),
    }

    with patch("financetoolkit.utilities.error_model.logger") as mock_logger:
        result = error_model.check_for_error_messages(dataset_dict, "Free")

        mock_logger.error.assert_called()
        error_message = mock_logger.error.call_args[0][0]
        assert "rate limit from Yahoo Finance" in error_message
        assert "AAPL" not in result


def test_check_for_error_messages_yfinance_rate_limit_fallback():
    """Test check_for_error_messages with yfinance rate limit fallback error."""
    dataset_dict = {
        "AAPL": pd.DataFrame({"YFINANCE RATE LIMIT REACHED FALLBACK": ["error"]}),
        "MSFT": pd.DataFrame({"data": [1, 2, 3]}),
    }

    with patch("financetoolkit.utilities.error_model.logger") as mock_logger:
        result = error_model.check_for_error_messages(dataset_dict, "Free")

        mock_logger.error.assert_called()
        error_message = mock_logger.error.call_args[0][0]
        assert "rate limit from Yahoo Finance" in error_message
        assert "previous attempt to use FinancialModelingPrep" in error_message
        assert "AAPL" not in result


def test_check_for_error_messages_yfinance_no_data():
    """Test check_for_error_messages with yfinance no data error."""
    dataset_dict = {
        "AAPL": pd.DataFrame({"YFINANCE RATE LIMIT OR NO DATA FOUND": ["error"]}),
        "MSFT": pd.DataFrame({"data": [1, 2, 3]}),
    }

    with patch("financetoolkit.utilities.error_model.logger") as mock_logger:
        result = error_model.check_for_error_messages(dataset_dict, "Free")

        mock_logger.error.assert_called()
        error_message = mock_logger.error.call_args[0][0]
        assert "rate limit from Yahoo Finance" in error_message
        assert "no data could be found" in error_message
        assert "AAPL" not in result


def test_check_for_error_messages_no_data_free_plan():
    """Test check_for_error_messages with no data error on free plan."""
    dataset_dict = {
        "AAPL": pd.DataFrame({"NO DATA": ["error"]}),
        "MSFT": pd.DataFrame({"data": [1, 2, 3]}),
    }

    with patch("financetoolkit.utilities.error_model.logger") as mock_logger:
        result = error_model.check_for_error_messages(dataset_dict, "Free")

        # Should have two error calls - one for no data, one for free plan
        assert mock_logger.error.call_count == 2

        # Check first error message
        first_error = mock_logger.error.call_args_list[0][0][0]
        assert "no data" in first_error.lower()

        # Check second error message
        second_error = mock_logger.error.call_args_list[1][0][0]
        assert "Free plan" in second_error
        assert "API limit" in second_error

        assert "AAPL" not in result


def test_check_for_error_messages_no_data_premium_plan():
    """Test check_for_error_messages with no data error on premium plan."""
    dataset_dict = {
        "AAPL": pd.DataFrame({"NO DATA": ["error"]}),
        "MSFT": pd.DataFrame({"data": [1, 2, 3]}),
    }

    with patch("financetoolkit.utilities.error_model.logger") as mock_logger:
        result = error_model.check_for_error_messages(dataset_dict, "Premium")

        # Should have only one error call
        assert mock_logger.error.call_count == 1

        error_message = mock_logger.error.call_args[0][0]
        assert "no data" in error_message.lower()
        assert "AAPL" not in result


def test_check_for_error_messages_us_stocks_only():
    """Test check_for_error_messages with US stocks only error."""
    dataset_dict = {
        "AAPL": pd.DataFrame({"US STOCKS ONLY": ["error"]}),
        "MSFT": pd.DataFrame({"data": [1, 2, 3]}),
    }

    with patch("financetoolkit.utilities.error_model.logger") as mock_logger:
        result = error_model.check_for_error_messages(dataset_dict, "Free")

        mock_logger.error.assert_called()
        error_message = mock_logger.error.call_args[0][0]
        assert "US exchanges only" in error_message
        assert "AAPL" not in result


def test_check_for_error_messages_no_errors():
    """Test check_for_error_messages with the NO ERRORS column."""
    dataset_dict = {
        "AAPL": pd.DataFrame({"NO ERRORS": ["success"]}),
        "MSFT": pd.DataFrame({"data": [1, 2, 3]}),
    }

    with patch("financetoolkit.utilities.error_model.logger") as mock_logger:
        result = error_model.check_for_error_messages(dataset_dict, "Free")

        # Despite its name, this column is only produced once every connection retry
        # has been exhausted, so the ticker is dropped and that has to be reported.
        mock_logger.error.assert_called_once()

        assert "AAPL" not in result
        assert "MSFT" in result


def test_check_for_error_messages_dont_delete_tickers():
    """Test check_for_error_messages with delete_tickers=False."""
    dataset_dict = {
        "AAPL": pd.DataFrame({"PREMIUM QUERY PARAMETER": ["error"]}),
        "MSFT": pd.DataFrame({"data": [1, 2, 3]}),
    }

    with patch("financetoolkit.utilities.error_model.logger") as mock_logger:
        result = error_model.check_for_error_messages(
            dataset_dict, "Free", delete_tickers=False
        )

        mock_logger.error.assert_called()

        # Both tickers should remain
        assert "AAPL" in result
        assert "MSFT" in result


def test_check_for_error_messages_multiple_errors():
    """Test check_for_error_messages with multiple types of errors."""
    dataset_dict = {
        "AAPL": pd.DataFrame({"PREMIUM QUERY PARAMETER": ["error"]}),
        "MSFT": pd.DataFrame({"BANDWIDTH LIMIT REACH": ["error"]}),
        "GOOGL": pd.DataFrame({"NO DATA": ["error"]}),
        "TSLA": pd.DataFrame({"data": [1, 2, 3]}),
    }

    with patch("financetoolkit.utilities.error_model.logger") as mock_logger:
        result = error_model.check_for_error_messages(dataset_dict, "Free")

        # Should have multiple error calls
        assert mock_logger.error.call_count >= 3

        # Only TSLA should remain
        assert "AAPL" not in result
        assert "MSFT" not in result
        assert "GOOGL" not in result
        assert "TSLA" in result


def test_check_for_error_messages_empty_dataset():
    """Test check_for_error_messages with empty dataset."""
    dataset_dict = {}

    with patch("financetoolkit.utilities.error_model.logger") as mock_logger:
        result = error_model.check_for_error_messages(dataset_dict, "Free")

        # Should not call logger.error
        mock_logger.error.assert_not_called()

        # Result should be empty
        assert result == {}


def test_check_for_error_messages_error_priority():
    """Test check_for_error_messages with error priority (premium query parameter takes precedence)."""
    dataset_dict = {
        "AAPL": pd.DataFrame(
            {
                "PREMIUM QUERY PARAMETER": ["error"],
                "BANDWIDTH LIMIT REACH": ["error"],
                "NO DATA": ["error"],
            }
        ),
        "MSFT": pd.DataFrame({"data": [1, 2, 3]}),
    }

    with patch("financetoolkit.utilities.error_model.logger") as mock_logger:
        result = error_model.check_for_error_messages(dataset_dict, "Free")

        # Should identify AAPL as premium query parameter error (first in the if-elif chain)
        mock_logger.error.assert_called()

        # Check that the first error call is for premium query parameter
        first_error_call = mock_logger.error.call_args_list[0]
        assert "not available under your current plan" in first_error_call[0][0].lower()

        assert "AAPL" not in result
        assert "MSFT" in result


def test_a_missing_key_names_the_statements_only_for_statement_modules():
    def failing():
        raise KeyError("Revenue")

    messages = {}

    for module in ("financetoolkit.ratios.ratios_controller", "financetoolkit.risk"):
        failing.__module__ = module
        with patch("financetoolkit.utilities.error_model.logger") as mock_logger:
            assert error_model.handle_errors(failing)().empty
        messages[module] = mock_logger.error.call_args[0][0]

    assert "financial statements" in messages["financetoolkit.ratios.ratios_controller"]
    assert "financial statements" not in messages["financetoolkit.risk"]
    assert "is missing from the data" in messages["financetoolkit.risk"]


def test_unavailable_inflation_expectations_are_reported_as_missing_data():
    from financetoolkit.economics.economics_controller import Economics
    from financetoolkit.mcp_server.registry.diagnostics_model import (
        MISSING_DATA_PATTERN,
    )

    # No source is asked for a country without one, so this needs no network.
    with patch("financetoolkit.economics.rates.rates_controller.logger") as mock_logger:
        assert Economics().get_inflation_expectations("United States").empty

    message = mock_logger.warning.call_args[0][0] % mock_logger.warning.call_args[0][1:]

    assert MISSING_DATA_PATTERN.match(message)


def test_a_missing_benchmark_column_with_a_benchmark_set_is_reported_as_missing_data():
    """With a benchmark, an error naming it is about its data, not about the setting."""

    class Module:
        def __init__(self):
            self._tickers = ["AAPL"]
            self._historical_data = {
                "daily": pd.DataFrame(
                    columns=pd.MultiIndex.from_product(
                        [["Adj Close"], ["AAPL", "Benchmark"]]
                    )
                )
            }

        @error_model.handle_errors
        def get_beta(self):
            raise KeyError("Benchmark")

    class Toolkit:
        def __init__(self):
            self._benchmark_ticker = "SPY"

        @error_model.handle_errors
        def get_beta(self):
            raise ValueError("No Benchmark returns for 2020")

    for instance in (Module(), Toolkit()):
        with patch("financetoolkit.utilities.error_model.logger") as mock_logger:
            assert instance.get_beta().empty

        message = mock_logger.error.call_args[0][0]
        assert "benchmark_ticker" not in message
        assert "could not be calculated" in message


def test_a_missing_key_outside_the_statements_keeps_its_traceback_at_debug_level():
    """The message stays readable, while the traceback is there for debugging."""

    @error_model.handle_errors
    def get_metric():
        raise KeyError("Adj Close")

    with patch("financetoolkit.utilities.error_model.logger") as mock_logger:
        get_metric()

    assert "is missing from the data" in mock_logger.error.call_args[0][0]
    assert "exc_info" not in mock_logger.error.call_args[1]
    assert mock_logger.debug.call_args[1] == {"exc_info": True}


def test_handle_errors_raises_an_invalid_argument():
    """An unknown option raises through the decorator, naming the valid options."""

    @error_model.handle_errors
    def test_function(method="historic"):
        error_model.check_option("method", method, ["historic", "gaussian"])
        return pd.Series([1.0])

    with pytest.raises(
        error_model.InvalidArgumentError,
        match="method must be one of 'historic' or 'gaussian', not 'normal'. "
        "Please pass one of these as method.",
    ):
        test_function(method="normal")

    # It stays a ValueError for callers that catch those.
    assert issubclass(error_model.InvalidArgumentError, ValueError)
    assert test_function().iloc[0] == 1.0


def test_handle_errors_still_returns_empty_on_missing_data():
    """Missing data is not an argument error: it is logged and returns empty."""

    @error_model.handle_errors
    def test_function():
        return pd.DataFrame({"A": [1.0]})["Missing"]

    with patch("financetoolkit.utilities.error_model.logger") as mock_logger:
        result = test_function()

    assert result.empty
    mock_logger.error.assert_called_once()


def test_check_period_and_validate_alpha_name_what_to_pass():
    """Unknown periods and alphas outside (0, 1) raise with the values to pass."""
    error_model.check_period("weekly", ["weekly", "monthly"])
    error_model.validate_alpha(0.05)

    with pytest.raises(
        error_model.InvalidArgumentError, match="period must be one of 'weekly'"
    ):
        error_model.check_period("daily", ["weekly", "monthly"])
    # A list is not a period either, also where the periods are a dictionary.
    with pytest.raises(error_model.InvalidArgumentError, match="period must be one of"):
        error_model.check_period(["weekly"], {"weekly": 52, "monthly": 12})

    for alpha in (0, 1, 1.5, -0.1):
        with pytest.raises(
            error_model.InvalidArgumentError, match="between 0 and 1 as alpha"
        ):
            error_model.validate_alpha(alpha)


def test_a_window_given_as_a_float_is_asked_as_a_whole_number():
    import numpy as np

    from financetoolkit.utilities.error_model import (
        InvalidArgumentError,
        validate_window,
    )

    with pytest.raises(
        InvalidArgumentError, match="so a whole number, not the float 10.0"
    ):
        validate_window("time_steps", 10.0)
    validate_window("time_steps", np.int64(10))


def test_a_failed_factor_analysis_names_the_tickers_it_ranks_without_the_benchmark():
    class Module:
        def __init__(self):
            self._tickers = ["AAPL", "MSFT", "Benchmark"]

        @error_model.handle_errors
        def get_factor_analysis(self):
            raise ValueError("Nothing to rank.")

        @error_model.handle_errors
        def get_relative_strength_index(self):
            raise ValueError("No prices.")

    with patch("financetoolkit.utilities.error_model.logger") as mock_logger:
        Module().get_factor_analysis()
        # The Benchmark is never ranked, so it is no ticker the analysis failed for.
        assert mock_logger.error.call_args[0][2] == " for AAPL, MSFT"

        Module().get_relative_strength_index()
        # An indicator is calculated for the Benchmark as well.
        assert mock_logger.error.call_args[0][2] == " for AAPL, MSFT, Benchmark"
