"""Statistics Model Tests"""

# ruff: noqa: PLR2004

import warnings
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from financetoolkit.utilities import statistics_model
from financetoolkit.utilities.error_model import InvalidArgumentError


def test_calculate_growth_basic():
    """Test basic growth calculation with default parameters."""
    data = pd.DataFrame(
        {"2020": [100, 200], "2021": [110, 220], "2022": [121, 242]},
        index=["Revenue", "Expenses"],
    )

    result = statistics_model.calculate_growth(data)

    expected_values = np.array([[np.nan, 0.1, 0.1], [np.nan, 0.1, 0.1]])

    # Check shape
    assert result.shape == data.shape

    # Check that first column is NaN (no previous period)
    assert result.iloc[:, 0].isna().all()

    # Check growth values
    np.testing.assert_array_almost_equal(
        result.iloc[:, 1:].values, expected_values[:, 1:]
    )


def test_calculate_growth_with_lag():
    """Test growth calculation with custom lag."""
    data = pd.DataFrame(
        {"2020": [100], "2021": [110], "2022": [121], "2023": [133]}, index=["Revenue"]
    )

    result = statistics_model.calculate_growth(data, lag=2)

    # First two values should be NaN
    assert result.iloc[0, 0:2].isna().all()

    # Third value should be (121-100)/100 = 0.21
    assert abs(result.iloc[0, 2] - 0.21) < 0.01


def test_calculate_growth_with_list_lag():
    """Test growth calculation with list of lags."""
    data = pd.DataFrame(
        {"2020": [100], "2021": [110], "2022": [121], "2023": [133]}, index=["Revenue"]
    )

    result = statistics_model.calculate_growth(data, lag=[1, 2])

    # Check that result has MultiIndex
    assert isinstance(result.index, pd.MultiIndex)
    assert result.index.names == [None, None]

    # Check lag structure
    assert ("Revenue", "Lag 1") in result.index
    assert ("Revenue", "Lag 2") in result.index


def test_calculate_growth_axis_parameter():
    """Test growth calculation with axis parameter."""
    data = pd.DataFrame(
        {"2020": [100, 200], "2021": [110, 220], "2022": [121, 242]},
        index=["Revenue", "Expenses"],
    )

    result = statistics_model.calculate_growth(data, axis="index")

    # Check shape
    assert result.shape == data.shape

    # When axis="index", growth is calculated along rows
    assert result.columns.equals(data.columns)


def test_calculate_growth_with_rounding():
    """Test growth calculation with custom rounding."""
    data = pd.DataFrame({"2020": [100], "2021": [110.12345]}, index=["Revenue"])

    result = statistics_model.calculate_growth(data, rounding=2)

    # Check rounding
    assert result.iloc[0, 1] == 0.10


def test_calculate_growth_with_missing_data():
    """Test growth calculation with missing data."""
    data = pd.DataFrame(
        {"2020": [100, np.nan], "2021": [110, 220], "2022": [121, 242]},
        index=["Revenue", "Expenses"],
    )

    result = statistics_model.calculate_growth(data)

    # Should handle NaN values properly
    assert not result.isna().all().all()


def test_calculate_growth_warnings_suppression():
    """Test that FutureWarning is suppressed."""
    data = pd.DataFrame({"2020": [100], "2021": [110]}, index=["Revenue"])

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        statistics_model.calculate_growth(data)

        # Check that no FutureWarnings were raised
        future_warnings = [
            warning for warning in w if issubclass(warning.category, FutureWarning)
        ]
        assert len(future_warnings) == 0


def test_calculate_standardization_series():
    """Test Z-Score standardization on a plain Series."""
    data = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])

    result = statistics_model.calculate_standardization(data)

    assert abs(result.mean()) < 1e-3
    assert abs(result.std() - 1) < 1e-3


def test_calculate_standardization_axis_columns():
    """Test standardization per row (axis='columns'), e.g. ratios indexed by ticker."""
    data = pd.DataFrame(
        {"2020": [1.0, 10.0], "2021": [2.0, 20.0], "2022": [3.0, 30.0]},
        index=["AAPL", "MSFT"],
    )

    result = statistics_model.calculate_standardization(data, axis="columns")

    # Each row should be standardized independently (mean ~0 across its own history)
    row_means = result.mean(axis=1)
    assert abs(row_means["AAPL"]) < 1e-6
    assert abs(row_means["MSFT"]) < 1e-6


def test_calculate_standardization_axis_rows():
    """Test standardization per column (axis='rows'), e.g. date-indexed metrics."""
    data = pd.DataFrame(
        {"AAPL": [1.0, 2.0, 3.0], "MSFT": [10.0, 20.0, 30.0]},
        index=["2020", "2021", "2022"],
    )

    result = statistics_model.calculate_standardization(data, axis="rows")

    # Each column should be standardized independently (mean ~0 across its own history)
    col_means = result.mean(axis=0)
    assert abs(col_means["AAPL"]) < 1e-6
    assert abs(col_means["MSFT"]) < 1e-6


def test_calculate_standardization_rounding():
    """Test standardization respects the rounding parameter."""
    data = pd.DataFrame({"2020": [1.0, 2.0], "2021": [3.0, 4.0]}, index=["A", "B"])

    result = statistics_model.calculate_standardization(data, rounding=2)

    for value in result.to_numpy().flatten():
        assert round(value, 2) == value


def test_finalize_dataset_growth_and_round():
    """Test finalize_dataset applies growth and rounding correctly."""
    data = pd.DataFrame(
        {"2020": [100, 200], "2021": [110, 220], "2022": [121, 242]},
        index=["AAPL", "MSFT"],
    )

    result = statistics_model.finalize_dataset(
        dataset=data,
        start_date=None,
        end_date=None,
        default_rounding=4,
        growth=True,
        lag=1,
    )

    assert result.iloc[:, 0].isna().all()
    assert abs(result.iloc[0, 1] - 0.1) < 0.01


def test_finalize_dataset_standardize_only():
    """Test finalize_dataset applies standardization without growth."""
    data = pd.DataFrame(
        {"2020": [1.0, 10.0], "2021": [2.0, 20.0], "2022": [3.0, 30.0]},
        index=["AAPL", "MSFT"],
    )

    result = statistics_model.finalize_dataset(
        dataset=data,
        start_date=None,
        end_date=None,
        default_rounding=4,
        standardize=True,
        axis="columns",
    )

    row_means = result.mean(axis=1)
    assert abs(row_means["AAPL"]) < 1e-6
    assert abs(row_means["MSFT"]) < 1e-6


def test_finalize_dataset_growth_then_standardize():
    """Test finalize_dataset standardizes the growth values when both are set."""
    data = pd.DataFrame(
        {"2020": [100, 200], "2021": [110, 240], "2022": [121, 220]},
        index=["AAPL", "MSFT"],
    )

    growth_only = statistics_model.finalize_dataset(
        dataset=data,
        start_date=None,
        end_date=None,
        default_rounding=4,
        growth=True,
    )
    combined = statistics_model.finalize_dataset(
        dataset=data,
        start_date=None,
        end_date=None,
        default_rounding=4,
        growth=True,
        standardize=True,
    )

    # Combined result should be the standardization of the growth-only result
    expected = statistics_model.calculate_standardization(growth_only, rounding=4)
    pd.testing.assert_frame_equal(combined, expected)


def test_finalize_dataset_default_rounding_fallback():
    """Test finalize_dataset falls back to default_rounding when rounding is None."""
    data = pd.DataFrame({"2020": [1.23456], "2021": [2.34567]}, index=["AAPL"])

    result = statistics_model.finalize_dataset(
        dataset=data,
        start_date=None,
        end_date=None,
        default_rounding=2,
        rounding=None,
    )

    assert result.iloc[0, 0] == 1.23
    assert result.iloc[0, 1] == 2.35


def test_finalize_dataset_column_slice():
    """Test finalize_dataset slices by column (default) for ratios-shaped data."""
    data = pd.DataFrame(
        {"2020": [1.0], "2021": [2.0], "2022": [3.0]},
        index=["AAPL"],
    )

    result = statistics_model.finalize_dataset(
        dataset=data,
        start_date="2021",
        end_date="2022",
        default_rounding=4,
    )

    assert list(result.columns) == ["2021", "2022"]


def test_finalize_dataset_row_slice():
    """Test finalize_dataset slices by row when row_slice=True."""
    data = pd.DataFrame(
        {"AAPL": [1.0, 2.0, 3.0]},
        index=["2020", "2021", "2022"],
    )

    result = statistics_model.finalize_dataset(
        dataset=data,
        start_date="2021",
        end_date="2022",
        default_rounding=4,
        row_slice=True,
    )

    assert list(result.index) == ["2021", "2022"]


def test_finalize_dataset_apply_slice_false():
    """Test finalize_dataset skips slicing entirely when apply_slice=False."""
    data = pd.DataFrame(
        {"AAPL": [1.0, 2.0, 3.0]},
        index=["2020", "2021", "2022"],
    )

    result = statistics_model.finalize_dataset(
        dataset=data,
        start_date="2021",
        end_date="2021",
        default_rounding=4,
        row_slice=True,
        apply_slice=False,
    )

    # All rows should still be present since slicing was skipped
    assert list(result.index) == ["2020", "2021", "2022"]


def test_finalize_dataset_rolling():
    """Test finalize_dataset applies rolling-window smoothing before growth."""
    # rolling/trailing operate down the rows, matching the date-indexed shape.
    data = pd.DataFrame(
        {"AAPL": [1.0, 3.0, 5.0]},
        index=["2020", "2021", "2022"],
    )

    result = statistics_model.finalize_dataset(
        dataset=data,
        start_date=None,
        end_date=None,
        default_rounding=4,
        rolling=2,
    )

    # First value has no prior period to average with -> NaN
    assert pd.isna(result.iloc[0, 0])
    assert result.iloc[1, 0] == 2.0
    assert result.iloc[2, 0] == 4.0


def test_finalize_dataset_trailing():
    """Test finalize_dataset applies trailing-window summation before growth."""
    data = pd.DataFrame(
        {"AAPL": [1.0, 2.0, 3.0]},
        index=["2020", "2021", "2022"],
    )

    result = statistics_model.finalize_dataset(
        dataset=data,
        start_date=None,
        end_date=None,
        default_rounding=4,
        trailing=2,
    )

    assert pd.isna(result.iloc[0, 0])
    assert result.iloc[1, 0] == 3.0
    assert result.iloc[2, 0] == 5.0


def test_finalize_dataset_dropna():
    """Test finalize_dataset drops all-NaN rows when dropna=True."""
    data = pd.DataFrame(
        {"AAPL": [np.nan, 2.0], "MSFT": [np.nan, 4.0]},
        index=["2020", "2021"],
    )

    result = statistics_model.finalize_dataset(
        dataset=data,
        start_date=None,
        end_date=None,
        default_rounding=4,
        row_slice=True,
        dropna=True,
    )

    assert list(result.index) == ["2021"]


def test_finalize_dataset_countries_filter():
    """Test finalize_dataset filters to the requested countries."""
    data = pd.DataFrame(
        {"United States": [1.0, 2.0], "Netherlands": [3.0, 4.0], "Japan": [5.0, 6.0]},
        index=["2020", "2021"],
    )

    result = statistics_model.finalize_dataset(
        dataset=data,
        start_date=None,
        end_date=None,
        default_rounding=4,
        row_slice=True,
        countries=["United States", "Netherlands"],
    )

    assert set(result.columns) == {"United States", "Netherlands"}


def test_finalize_dataset_countries_missing_logs_warning():
    """Test finalize_dataset logs a warning for countries not present in the data."""
    data = pd.DataFrame({"United States": [1.0, 2.0]}, index=["2020", "2021"])

    with patch("financetoolkit.utilities.statistics_model.logger") as mock_logger:
        result = statistics_model.finalize_dataset(
            dataset=data,
            start_date=None,
            end_date=None,
            default_rounding=4,
            row_slice=True,
            countries=["United States", "Atlantis"],
            indicator_name="Test Indicator",
        )

        mock_logger.warning.assert_called_once()

    assert "United States" in result.columns
    assert "Atlantis" not in result.columns


def test_calculate_growth_from_zero_is_missing_not_infinite():
    """Growth from a value of 0 is undefined, for a single lag and a list of lags."""
    dataset = pd.DataFrame(
        [[0.0, 5.0, 10.0]], index=["Dividends"], columns=[2021, 2022, 2023]
    )

    single = statistics_model.calculate_growth(dataset, lag=1, rounding=None)
    multiple = statistics_model.calculate_growth(dataset, lag=[1, 2], rounding=None)

    assert np.isnan(single.loc["Dividends", 2022])
    assert single.loc["Dividends", 2023] == 1.0
    assert np.isnan(multiple.loc[("Dividends", "Lag 2"), 2023])
    assert list(multiple.index) == [("Dividends", "Lag 1"), ("Dividends", "Lag 2")]


def test_country_short_forms_and_casing_resolve_to_the_source_names():
    from financetoolkit.utilities.statistics_model import normalize_country_name

    known = ["United States", "United Kingdom", "Euro Area", "Germany"]

    assert normalize_country_name("USA", known) == "United States"
    assert normalize_country_name("uk", known) == "United Kingdom"
    assert normalize_country_name("eurozone", known) == "Euro Area"
    assert normalize_country_name("germany", known) == "Germany"
    assert normalize_country_name("Atlantis", known) == "Atlantis"


def test_a_country_without_values_in_the_window_is_explained(caplog):
    import pandas as pd

    from financetoolkit.utilities.statistics_model import finalize_dataset

    crises = pd.DataFrame(
        {"Germany": [1.0, None, None], "Euro Area": [None, 0.0, 0.0]},
        index=pd.period_range("2017", periods=3, freq="Y"),
    )

    result = finalize_dataset(
        dataset=crises,
        start_date="2018",
        end_date="2019",
        default_rounding=4,
        axis="rows",
        row_slice=True,
        countries=["Germany"],
        indicator_name="Sovereign Debt Crisis",
    )

    assert result.isna().all().all()
    assert "The last one is from 2017" in caplog.text
    assert "use 'Euro Area'" in caplog.text


def test_calculate_growth_divides_by_the_absolute_previous_value():
    """A negative base keeps the sign of the change: a narrowing loss is growth."""
    data = pd.DataFrame(
        [[-100.0, -50.0, 20.0, -10.0, 0.0, 5.0]],
        index=["X"],
        columns=pd.period_range("2020", periods=6, freq="Y"),
    )

    result = statistics_model.calculate_growth(data, lag=1, rounding=4)

    # -100 to -50 is +0.5, -50 to 20 is +1.4, 20 to -10 is -1.5, -10 to 0 is +1 and
    # growth from 0 is undefined.
    assert result.loc["X"].tolist()[1:5] == [0.5, 1.4, -1.5, 1.0]
    assert pd.isna(result.loc["X"].iloc[5])

    lagged = statistics_model.calculate_growth(data, lag=[1, 2], rounding=4)
    assert lagged.loc[("X", "Lag 1")].tolist()[1:5] == [0.5, 1.4, -1.5, 1.0]
    # -100 to 20 over two periods is +1.2.
    assert lagged.loc[("X", "Lag 2")].iloc[2] == 1.2


def test_calculate_growth_equals_the_percentage_change_for_positive_values():
    data = pd.Series([100.0, 110.0, 99.0, 120.0])

    pd.testing.assert_series_equal(
        statistics_model.calculate_growth(data, rounding=None), data.pct_change()
    )


def test_apply_rounding_prints_no_negative_zero():
    # -0.00001 rounds to -0.0, which a table prints as "-0".
    frame = pd.DataFrame(
        {"Statistic": [-0.00001, -1.23456], "Significant": [True, False]},
        index=["A", "B"],
    )

    rounded = statistics_model.apply_rounding(frame, 4)

    assert str(rounded.loc["A", "Statistic"]) == "0.0"
    assert rounded.loc["B", "Statistic"] == -1.2346
    assert rounded["Significant"].tolist() == [True, False]
    assert (
        str(statistics_model.apply_rounding(pd.Series([-0.00001]), 4).iloc[0]) == "0.0"
    )


def test_growth_of_intraday_bars_is_taken_over_the_previous_bar():
    # Hourly bars are indexed by minutes, whose code "min" is not the "M" of months: the bar
    # before 10:00 is the one of 09:00, not the empty minute of 09:59.
    bars = pd.Series(
        [100.0, 110.0, 99.0],
        index=pd.PeriodIndex(
            ["2024-01-02 09:00", "2024-01-02 10:00", "2024-01-02 11:00"], freq="min"
        ),
    )

    growth = statistics_model.calculate_growth(bars)

    assert np.isnan(growth.iloc[0])
    assert growth.iloc[1:].tolist() == pytest.approx([0.1, -0.1])


def test_compound_growth_of_intraday_bars_is_refused():
    minutes = pd.period_range("2024-01-02 09:00", periods=3, freq="min")

    with pytest.raises(ValueError, match="not min"):
        statistics_model.periods_per_year(pd.Series([1.0, 2.0, 3.0], index=minutes))


def test_growth_is_missing_for_a_missing_period_and_the_period_after_it():
    periods = pd.period_range("2019", periods=5, freq="Y")
    data = pd.DataFrame([[100, 110, np.nan, 130, 143.0]], index=["A"], columns=periods)

    growth = statistics_model.calculate_growth(data)
    lagged = statistics_model.calculate_growth(data, lag=[1, 2])

    assert np.isnan(growth.iloc[0, 2]) and np.isnan(growth.iloc[0, 3])
    assert growth.iloc[0, 1] == 0.1
    assert growth.iloc[0, 4] == 0.1
    # Over two periods, 2022 compares with 2020, both of which are known.
    assert lagged.loc[("A", "Lag 2")].iloc[3] == round(130 / 110 - 1, 4)


def test_standardization_describes_the_window_shown():
    periods = pd.period_range("2015", periods=10, freq="Y")
    data = pd.DataFrame({"US": np.arange(10, 20, dtype=float)}, index=periods)

    standardized = statistics_model.finalize_dataset(
        data, "2015", "2016", 4, standardize=True, axis="rows", row_slice=True
    )

    assert standardized["US"].tolist() == [-0.7071, 0.7071]


def test_rounding_leaves_text_and_dates_and_rounds_numbers_among_them():
    data = pd.DataFrame(
        {
            "number": [1.23456, -0.00001],
            "mixed": pd.Series([1.23456, "n/a"], dtype=object),
            "date": pd.to_datetime(["2020-01-01", "2020-01-02"]),
            "text": ["x", "y"],
        }
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rounded = statistics_model.apply_rounding(data, 2)
        mixed = statistics_model.apply_rounding(
            pd.Series([1.23456, "x"], dtype=object), 2
        )

    assert rounded["number"].tolist() == [1.23, 0.0]
    assert rounded["mixed"].tolist() == [1.23, "n/a"]
    assert rounded["date"].equals(data["date"])
    assert rounded["text"].tolist() == ["x", "y"]
    assert mixed.tolist() == [1.23, "x"]


def test_rounding_keeps_small_statistics_and_rounds_integers():
    statistics = pd.DataFrame(
        {"value": pd.Series([0.000012345, 0.123456, -0.000004, 0.0], dtype=object)}
    )
    integers = pd.DataFrame({"count": [1234, 5678], "value": [1234.5, 5678.9]})

    rounded = statistics_model.apply_rounding(statistics, 4)

    # A p-value of 0.000012345 keeps its first four significant digits instead of showing as 0.
    assert rounded["value"].tolist() == [0.00001234, 0.1235, -0.000004, 0.0]
    assert statistics_model.apply_rounding(integers, -2)["count"].tolist() == [
        1200,
        5700,
    ]
    assert statistics_model.apply_rounding(integers["count"], -2).tolist() == [
        1200,
        5700,
    ]


def test_keep_significant_digits_keeps_levels_that_round_to_zero():
    # Levels in a currency whose unit is very small (the Global Macro Database's pre-redenomination
    # Argentine pesos) round to zero at four decimals; with keep_significant they keep their digits.
    levels = pd.Series([6.946230396e-11, 0.0, -1.42e-13, 0.5])
    frame = pd.DataFrame({"level": levels, "count": [1234, 5678, 9, 1]})

    # By default a tiny return still rounds to zero, as the rounding of every other output does.
    assert statistics_model.apply_rounding(levels, 4).tolist() == [0.0, 0.0, 0.0, 0.5]
    assert statistics_model.apply_rounding(
        levels, 4, keep_significant=True
    ).tolist() == pytest.approx([6.946e-11, 0.0, -1.42e-13, 0.5], rel=1e-12)
    kept = statistics_model.apply_rounding(frame, 4, keep_significant=True)
    assert kept["level"].tolist() == pytest.approx(
        [6.946e-11, 0.0, -1.42e-13, 0.5], rel=1e-12
    )
    assert kept["count"].tolist() == [1234, 5678, 9, 1]
    # Without decimals to keep there is nothing to restore.
    assert statistics_model.apply_rounding(
        levels, -2, keep_significant=True
    ).tolist() == [0.0, 0.0, 0.0, 0.0]


def test_finalize_dataset_keeps_significant_digits_of_levels():
    levels = pd.DataFrame(
        {"Argentina": [6.946230396e-11, 7.08265e-11]},
        index=pd.period_range("1885", periods=2, freq="Y"),
    )

    default = statistics_model.finalize_dataset(
        levels,
        "1885-01-01",
        "1886-12-31",
        default_rounding=4,
        axis="rows",
        row_slice=True,
    )
    kept = statistics_model.finalize_dataset(
        levels,
        "1885-01-01",
        "1886-12-31",
        default_rounding=4,
        axis="rows",
        row_slice=True,
        keep_significant=True,
    )

    assert default["Argentina"].tolist() == [0.0, 0.0]
    assert kept["Argentina"].tolist() == pytest.approx(
        [6.946e-11, 7.083e-11], rel=1e-12
    )


@pytest.mark.parametrize("lag", [0, -1, 1.5, True, [], [1, 0]])
def test_calculate_growth_refuses_lags_that_are_not_positive(lag):
    data = pd.DataFrame([[1.0, 2.0, 3.0]], columns=["2020", "2021", "2022"])

    with pytest.raises(ValueError):
        statistics_model.calculate_growth(data, lag=lag)


def test_official_country_names_resolve_to_the_global_macro_database_names():
    from financetoolkit.utilities.statistics_model import normalize_country_name

    known = ["Macedonia", "Macau", "Cape Verde", "Sao Tome and Principe"]

    assert normalize_country_name("North Macedonia", known) == "Macedonia"
    assert normalize_country_name("Macao", known) == "Macau"
    assert normalize_country_name("Cabo Verde", known) == "Cape Verde"
    assert (
        normalize_country_name("São Tomé and Príncipe", known)
        == "Sao Tome and Principe"
    )


def test_compound_growth_is_the_yearly_rate_over_the_lag():
    dataset = pd.DataFrame(
        [[100.0, 110.0, 121.0, 133.1], [100.0, -5.0, 50.0, 200.0]],
        index=["A", "B"],
        columns=pd.period_range("2020", periods=4, freq="Y"),
    )

    growth = statistics_model.calculate_growth(
        dataset, lag=2, compound=True, rounding=None
    )

    # 10% a year, and (50 / 100) ^ (1 / 2) - 1 for B: a loss in between does not matter.
    assert growth.loc["A", pd.Period("2023", "Y")] == pytest.approx(0.1)
    assert growth.loc["B", pd.Period("2022", "Y")] == pytest.approx(0.5**0.5 - 1)
    # From a loss there is no compound rate (the total change convention would give 41).
    assert np.isnan(growth.loc["B", pd.Period("2023", "Y")])


def test_compound_growth_of_quarterly_data_counts_the_lag_in_quarters():
    dataset = pd.DataFrame(
        [np.arange(1.0, 10.0)],
        index=["A"],
        columns=pd.period_range("2020Q1", periods=9, freq="Q"),
    )

    growth = statistics_model.calculate_growth(
        dataset, lag=[4, 8], compound=True, rounding=None
    )

    # Eight quarters are two years: (9 / 1) ^ (1 / 2) - 1.
    assert growth.loc[("A", "Lag 8"), pd.Period("2022Q1", "Q")] == pytest.approx(2.0)
    assert growth.loc[("A", "Lag 4"), pd.Period("2022Q1", "Q")] == pytest.approx(
        9 / 5 - 1
    )


def test_compound_growth_over_monthly_rows_through_finalize_dataset():
    monthly = pd.DataFrame(
        {"A": [100.0] + [None] * 11 + [121.0]},
        index=pd.period_range("2020-01", periods=13, freq="M"),
    )

    growth = statistics_model.finalize_dataset(
        monthly,
        start_date=None,
        end_date=None,
        default_rounding=None,
        growth=True,
        lag=12,
        compound=True,
        axis="rows",
        row_slice=True,
    )

    assert growth.loc[pd.Period("2021-01", "M"), "A"] == pytest.approx(0.21)


def test_compound_growth_needs_periods_with_a_yearly_count():
    daily = pd.DataFrame(
        {"A": [1.0, 2.0, 3.0]}, index=pd.period_range("2020-01-01", periods=3, freq="D")
    )

    with pytest.raises(ValueError, match="yearly, quarterly, monthly or weekly"):
        statistics_model.calculate_growth(daily, lag=1, compound=True, axis="rows")


def test_convert_annualized_rate_to_period_compounds_geometrically():
    assert statistics_model.convert_annualized_rate_to_period(
        0.1, "quarterly"
    ) == pytest.approx(1.1**0.25 - 1)
    assert statistics_model.convert_annualized_rate_to_period(
        0.1, "yearly"
    ) == pytest.approx(0.1)

    # Four quarters at the converted rate compound back to the annual rate.
    quarterly = statistics_model.convert_annualized_rate_to_period(
        pd.Series([0.04, -0.2]), "quarterly"
    )
    assert ((1 + quarterly) ** 4 - 1).tolist() == pytest.approx([0.04, -0.2])

    with pytest.raises(InvalidArgumentError, match="period must be one of"):
        statistics_model.convert_annualized_rate_to_period(0.1, "hourly")


def test_calculate_change_over_absolute_base_grows_from_a_negative_base():
    result = statistics_model.calculate_change_over_absolute_base(
        pd.Series([-100.0, -50.0, 50.0, 0.0])
    )

    # (x - prev) / |prev|: a loss that halves is +50%, the swing to a profit +200%.
    assert result.tolist()[1:] == pytest.approx([0.5, 2.0, -1.0])
    assert np.isnan(result.iloc[0])

    frame = pd.DataFrame({"2020": [-10.0, 10.0], "2021": [-5.0, 15.0]})
    pd.testing.assert_frame_equal(
        statistics_model.calculate_change_over_absolute_base(frame),
        pd.DataFrame({"2020": [np.nan, np.nan], "2021": [0.5, 0.5]}),
    )
    pd.testing.assert_frame_equal(
        statistics_model.calculate_change_over_absolute_base(frame, axis="rows"),
        pd.DataFrame({"2020": [np.nan, 2.0], "2021": [np.nan, 4.0]}),
    )


def test_calculate_compound_growth_annualises_and_skips_sign_changes():
    result = statistics_model.calculate_compound_growth(
        pd.Series([100.0, 121.0, -5.0, 10.0]), years=2
    )

    assert result.iloc[1] == pytest.approx(0.1)
    # No compound rate exists between a profit and a loss.
    assert result.iloc[[0, 2, 3]].isna().all()

    frame = pd.DataFrame({"2020": [100.0], "2021": [110.0], "2022": [121.0]})
    two_year = statistics_model.calculate_compound_growth(frame, periods=2, years=2)
    assert two_year.loc[0, "2022"] == pytest.approx(0.1)


def test_bounded_ffill_fills_one_gap_only_inside_the_data():
    result = statistics_model.bounded_ffill(
        pd.Series([1.0, np.nan, 3.0, np.nan, np.nan, 6.0, np.nan])
    )

    # A single gap is carried forward, a run of two is not touched at all (its first
    # period would otherwise show a flat growth), and nothing past the last observation.
    assert result.tolist()[:3] == [1.0, 1.0, 3.0]
    assert result.iloc[3:5].isna().all()
    assert result.iloc[5] == 6.0
    assert np.isnan(result.iloc[6])

    frame = pd.DataFrame(
        {"2020": [1.0, 1.0], "2021": [np.nan, np.nan], "2022": [3.0, np.nan]}
    )
    filled = statistics_model.bounded_ffill(frame)
    assert filled.loc[0].tolist() == [1.0, 1.0, 3.0]
    assert np.isnan(filled.loc[1, "2021"])


@pytest.mark.parametrize(
    "index", [pd.RangeIndex(4), pd.period_range("2024-01-01", periods=4, freq="D")]
)
def test_by_own_trading_days_counts_each_columns_own_rows(index):
    """A row-counting measure counts the rows each column has a value on."""
    from financetoolkit.utilities.statistics_model import by_own_trading_days

    @by_own_trading_days
    def rows(returns):
        return returns.apply(len)

    returns = pd.DataFrame(
        {"A": [0.01, np.nan, 0.02, 0.03], "B": [0.01, 0.02, 0.03, 0.04]},
        index=index,
    )

    # A did not trade on the second row, which only B did.
    assert rows(returns).to_dict() == {"A": 3, "B": 4}


def test_by_own_trading_days_keeps_summary_labels_on_period_data():
    """A summary keeps its statistic names, even when strings are backed by Arrow."""
    dates = pd.period_range("2024-01-01", periods=3, freq="D")
    returns = pd.Series([0.02, np.nan, -0.01], index=dates, name="A")

    @statistics_model.by_own_trading_days
    def summary(data):
        return data.agg(["min", "max"])

    pd.testing.assert_series_equal(summary(returns), returns.agg(["min", "max"]))
    frame = returns.to_frame()
    pd.testing.assert_frame_equal(summary(frame), frame.agg(["min", "max"]))


def test_by_own_trading_days_compounds_returns_between_shared_dates():
    """Against a benchmark, the returns run between the dates both traded."""
    from financetoolkit.utilities.statistics_model import by_own_trading_days

    @by_own_trading_days(compound=True)
    def paired(returns, benchmark_returns):
        return returns.assign(Benchmark=benchmark_returns)

    index = pd.RangeIndex(4)
    returns = pd.DataFrame({"A": [np.nan, 0.10, np.nan, 0.10]}, index=index)
    benchmark = pd.Series([np.nan, 0.05, 0.05, 0.05], index=index)

    result = paired(returns, benchmark)

    # On the last row, the benchmark's two days since the previous shared date.
    assert np.isclose(result.loc[3, "Benchmark"], 1.05**2 - 1)
    assert np.isclose(result.loc[3, "A"], 0.10)
    assert pd.isna(result.loc[2, "A"])


def test_drop_non_finite_replaces_infinities_with_nan():
    assert np.isnan(statistics_model.drop_non_finite(np.inf))
    assert statistics_model.drop_non_finite(1.5) == 1.5
    assert statistics_model.drop_non_finite(
        pd.Series([1.0, np.inf, -np.inf])
    ).isna().tolist() == [False, True, True]


def test_finalize_dataset_reports_a_zero_denominator_as_nan():
    ratio = pd.DataFrame(
        [[1.9, np.inf, 2.6, 1.8]], index=["AAPL"], columns=[2019, 2020, 2021, 2022]
    )

    finalized = statistics_model.finalize_dataset(ratio, None, None, 4)
    standardized = statistics_model.finalize_dataset(
        ratio, None, None, 4, standardize=True
    )

    assert finalized.loc["AAPL"].isna().tolist() == [False, True, False, False]
    # One undefined period does not turn the whole Z-Score row into NaN.
    assert standardized.loc["AAPL"].isna().tolist() == [False, True, False, False]


def test_finalize_dataset_keeps_a_skipped_period_as_an_empty_row():
    dataset = pd.DataFrame(
        {"United States": [100.0, 101.0, 103.0, 104.0]},
        index=pd.PeriodIndex(["2025-08", "2025-09", "2025-11", "2025-12"], freq="M"),
    )

    levels = statistics_model.finalize_dataset(
        dataset,
        start_date=None,
        end_date=None,
        axis="rows",
        row_slice=True,
        dropna=True,
        default_rounding=None,
    )
    growth = statistics_model.finalize_dataset(
        dataset,
        start_date=None,
        end_date=None,
        axis="rows",
        row_slice=True,
        dropna=True,
        growth=True,
        default_rounding=4,
    )

    # October is shown as missing, and November is not compared with September.
    assert levels.index.astype(str).tolist() == [
        "2025-08",
        "2025-09",
        "2025-10",
        "2025-11",
        "2025-12",
    ]
    assert np.isnan(levels.loc["2025-10", "United States"])
    assert np.isnan(growth.loc["2025-11", "United States"])
    assert growth.loc["2025-12", "United States"] == pytest.approx(0.0097, abs=1e-4)


def test_bounded_ffill_leaves_a_longer_run_empty_along_either_axis():
    frame = pd.DataFrame([[1.0, np.nan, np.nan, 4.0], [1.0, np.nan, 3.0, np.nan]])

    filled = statistics_model.bounded_ffill(frame)
    rows = statistics_model.bounded_ffill(frame.T, axis="rows").T

    for result in (filled, rows):
        assert result.loc[0, [1, 2]].isna().all()
        assert result.loc[1].tolist()[:3] == [1.0, 1.0, 3.0]
        assert np.isnan(result.loc[1, 3])


def test_growth_counts_calendar_periods_when_a_period_is_missing():
    years = pd.PeriodIndex(["2018", "2019", "2021", "2022"], freq="Y")
    frame = pd.DataFrame([[100.0, 110.0, 150.0, 165.0]], columns=years)

    growth = statistics_model.calculate_growth(frame, rounding=None)
    compound = statistics_model.calculate_growth(
        frame, lag=2, compound=True, rounding=None
    )

    # 2021 has no 2020 to compare with, rather than a "yearly" growth from 2019.
    assert growth.iloc[0].tolist()[1] == pytest.approx(0.1)
    assert np.isnan(growth.iloc[0, 2])
    assert growth.iloc[0, 3] == pytest.approx(0.1)
    # Two years from 2019 to 2021, and 2022 has no 2020.
    assert compound.iloc[0, 2] == pytest.approx((150 / 110) ** 0.5 - 1)
    assert np.isnan(compound.iloc[0, 3])

    quarters = pd.Series(
        [1.0, 2.0, 4.0], index=pd.PeriodIndex(["2020Q1", "2020Q2", "2020Q4"], freq="Q")
    )
    assert np.isnan(statistics_model.calculate_growth(quarters, axis="rows").iloc[2])


def test_growth_on_daily_periods_compares_the_previous_trading_day():
    days = pd.PeriodIndex(["2024-01-05", "2024-01-08"], freq="D")
    frame = pd.DataFrame({"A": [1.0, 2.0]}, index=days)

    # Friday to Monday: the weekend is not a missing period.
    assert statistics_model.calculate_growth(frame, axis="rows").loc[
        days[1], "A"
    ] == pytest.approx(1.0)


def test_standardization_leaves_out_an_infinity():
    result = statistics_model.calculate_standardization(
        pd.Series([1.0, 2.0, 3.0, np.inf]), rounding=None
    )

    assert result.iloc[:3].tolist() == pytest.approx([-1.0, 0.0, 1.0])
    assert np.isnan(result.iloc[3])


def test_finalize_dataset_selects_comma_separated_and_gmdb_spelled_countries():
    dataset = pd.DataFrame(
        {"United States": [0.01], "Japan": [0.02], "Russia": [0.03]},
        index=pd.PeriodIndex(["2024"], freq="Y"),
    )

    both = statistics_model.finalize_dataset(
        dataset, None, None, 4, countries="United States, Japan"
    )
    russia = statistics_model.finalize_dataset(
        dataset, None, None, 4, countries="Russian Federation"
    )

    assert list(both.columns) == ["United States", "Japan"]
    assert list(russia.columns) == ["Russia"]


def test_finalize_dataset_selects_a_country_spelled_twice_once():
    dataset = pd.DataFrame(
        {"United States": [0.01], "Japan": [0.02]},
        index=pd.PeriodIndex(["2024"], freq="Y"),
    )

    selected = statistics_model.finalize_dataset(
        dataset, None, None, 4, countries=["USA", "United States", "japan"]
    )

    assert list(selected.columns) == ["United States", "Japan"]


def test_a_change_without_its_base_period_is_named(caplog):
    """A skipped month leaves the change a year later empty, and that month is named."""
    from financetoolkit.utilities.statistics_model import finalize_dataset

    months = pd.period_range("2024-09", "2025-11", freq="M")
    index = pd.DataFrame(
        {"United States": [100.0 + number for number in range(len(months))]},
        index=months,
    ).drop(pd.Period("2024-10", "M"))

    with caplog.at_level("WARNING", logger="financetoolkit"):
        result = finalize_dataset(
            dataset=index,
            start_date="2025-09",
            end_date="2025-11",
            default_rounding=4,
            growth=True,
            lag=12,
            axis="rows",
            row_slice=True,
        )

    assert pd.isna(result.loc[pd.Period("2025-10", "M"), "United States"])
    assert result.loc[pd.Period("2025-11", "M"), "United States"] == pytest.approx(
        114 / 102 - 1, abs=1e-4
    )
    assert (
        "No change for United States in 2025-10: its base period 2024-10 has no value."
        in caplog.text
    )

    # The start of a series and a base period before the window are not named.
    caplog.clear()
    with caplog.at_level("WARNING", logger="financetoolkit"):
        finalize_dataset(
            dataset=index,
            start_date="2025-11",
            end_date="2025-11",
            default_rounding=4,
            growth=True,
            lag=12,
            axis="rows",
            row_slice=True,
        )
    assert "No change for" not in caplog.text


def test_finalize_dataset_returns_an_empty_metric_as_it_is():
    # A metric that could not be calculated is an empty Series, which has no columns to
    # slice, also with growth or a Z-Score asked for.
    for settings in ({}, {"growth": True}, {"standardize": True}, {"trailing": 2}):
        result = statistics_model.finalize_dataset(
            pd.Series(dtype=object), "2020-01-01", "2023-12-31", 4, **settings
        )
        assert isinstance(result, pd.Series)
        assert result.empty


def test_calculate_growth_refuses_a_lag_below_one():
    from financetoolkit.utilities.error_model import (
        InvalidArgumentError,
    )  # noqa: PLC0415

    dataset = pd.DataFrame(
        [[1.0, 2.0, 3.0]], columns=pd.period_range("2021", periods=3, freq="Y")
    )
    for lag in (0, -1, [1, 0], [], None, 1.5, True):
        with pytest.raises(InvalidArgumentError, match="lag"):
            statistics_model.calculate_growth(dataset, lag=lag)


def test_calculate_growth_reports_a_lag_as_long_as_the_data(caplog):
    dataset = pd.DataFrame(
        [[1.0, 2.0, 3.0]], columns=pd.period_range("2021", periods=3, freq="Y")
    )

    assert statistics_model.calculate_growth(dataset, lag=3).isna().all(axis=None)
    assert caplog.text.count("The lag of 3 periods is at least as long") == 1

    caplog.clear()
    statistics_model.calculate_growth(dataset, lag=2)
    assert "The lag of" not in caplog.text


def test_finalize_dataset_says_where_the_data_has_values(caplog):
    # The periods outside the window that only hold NaN are not where the data runs.
    dataset = pd.DataFrame(
        [[1.0, 2.0, np.nan]], columns=pd.period_range("2021", periods=3, freq="Y")
    )

    statistics_model.finalize_dataset(dataset, "2024-01-01", "2024-12-31", 4)

    assert "The data runs from 2021 to 2022." in caplog.text


def test_finalize_dataset_reports_a_window_longer_than_the_data(caplog):
    data = pd.DataFrame(
        {"United States": [1.0, 2.0, 3.0]},
        index=pd.period_range("2021", periods=3, freq="Y"),
    )

    for name in ("rolling", "trailing"):
        caplog.clear()
        result = statistics_model.finalize_dataset(
            dataset=data,
            start_date=None,
            end_date=None,
            default_rounding=4,
            axis="rows",
            row_slice=True,
            **{name: 4},
        )
        assert result.isna().all(axis=None)
        assert (
            caplog.text.count(f"The {name} window of 4 periods is longer than the 3")
            == 1
        )

    caplog.clear()
    statistics_model.finalize_dataset(
        dataset=data,
        start_date=None,
        end_date=None,
        default_rounding=4,
        axis="rows",
        row_slice=True,
        rolling=3,
    )
    assert "window" not in caplog.text


def test_finalize_dataset_rejects_a_window_below_one():
    data = pd.DataFrame(
        {"United States": [1.0, 2.0, 3.0]},
        index=pd.period_range("2021", periods=3, freq="Y"),
    )

    for name in ("rolling", "trailing"):
        with pytest.raises(InvalidArgumentError, match=name):
            statistics_model.finalize_dataset(
                dataset=data,
                start_date=None,
                end_date=None,
                default_rounding=4,
                axis="rows",
                **{name: 0},
            )


def test_growth_of_no_data_is_no_data_for_a_list_of_lags():
    """A source that could not be reached leaves nothing to grow, also with several lags."""
    from financetoolkit.utilities.statistics_model import calculate_growth

    for axis in ("rows", "columns"):
        assert calculate_growth(pd.DataFrame(), lag=[1, 4], axis=axis).empty


def test_calculate_growth_counts_the_periods_with_a_value(caplog):
    # A rolling window leaves its first periods NaN, which give no earlier value either.
    dataset = pd.DataFrame(
        {"A": [np.nan, np.nan, 1.0, 2.0]},
        index=pd.period_range("2020", periods=4, freq="Y"),
    )

    statistics_model.calculate_growth(dataset, lag=2, axis="index")
    assert caplog.text.count("The lag of 2 periods is at least as long as the 2") == 1

    caplog.clear()
    statistics_model.calculate_growth(dataset, lag=1, axis="index")
    assert "The lag of" not in caplog.text


def test_returns_between_shared_dates_compound_the_dates_only_one_traded():
    dates = pd.period_range("2024-01-04", periods=7, freq="D")  # Thursday to Wednesday
    returns = pd.DataFrame(
        {
            "Coin": [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07],
            "Stock": [np.nan, 0.1, np.nan, np.nan, 0.2, 0.3, np.nan],
        },
        index=dates,
    )

    between = statistics_model.get_returns_between_shared_dates(returns)

    # Friday, the first shared date, has no earlier shared date to span from, so it is left out.
    # Monday holds the coin's weekend, and the last Wednesday, after the last shared date, is left out.
    assert [str(date) for date in between.index] == [
        "2024-01-08",
        "2024-01-09",
    ]
    assert between["Coin"].tolist() == pytest.approx([1.03 * 1.04 * 1.05 - 1, 0.06])
    assert between["Stock"].tolist() == [0.2, 0.3]
    assert between.loc["2024-01-09", "Coin"] == 0.06  # noqa: PLR2004
    assert statistics_model.get_returns_between_shared_dates(
        returns.assign(Stock=np.nan)
    ).empty


def test_returns_between_shared_dates_pair_the_same_span_on_every_date():
    # Coin trades every day, Stock on weekdays. Friday 5 January is the first day both have a
    # return, but Coin's own move on Monday 8 January spans Sunday to Monday, Stock's spans
    # Friday to Monday, so Monday is not paired with the same span and is left out.
    dates = pd.period_range("2024-01-05", periods=7, freq="D")  # Friday to Thursday
    coin = [100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0]
    stock = [50.0, np.nan, np.nan, 51.0, 52.0, 53.0, 54.0]
    prices = pd.DataFrame({"Coin": coin, "Stock": stock}, index=dates)
    returns = pd.DataFrame(
        {
            "Coin": prices["Coin"].pct_change(),
            "Stock": prices["Stock"].dropna().pct_change().reindex(dates),
        },
        index=dates,
    )

    between = statistics_model.get_returns_between_shared_dates(returns)

    # Monday 8 January (the first shared date) is out; Tuesday to Thursday compare each
    # date with the previous shared date, Monday.
    assert [str(date) for date in between.index] == [
        "2024-01-09",
        "2024-01-10",
        "2024-01-11",
    ]
    assert between["Coin"].tolist() == pytest.approx(
        [104 / 103 - 1, 105 / 104 - 1, 106 / 105 - 1]
    )
    assert between["Stock"].tolist() == pytest.approx(
        [52 / 51 - 1, 53 / 52 - 1, 54 / 53 - 1]
    )


def test_daily_growth_skips_the_days_a_ticker_did_not_trade():
    days = pd.period_range("2025-11-24", periods=5, freq="D")
    rsi = pd.DataFrame(
        {"AAPL": [50, 52, 54, np.nan, 55.0], "VWCE.DE": [40, 41, 42, 43, 44.0]},
        index=days,
    )
    # A series of a ticker that is undefined on a day its other series have values.
    trin = pd.DataFrame(
        {"AAPL": [1, 2, 3, np.nan, 5.0], "VWCE.DE": [1, np.nan, 3, 4, 5.0]}, index=days
    )

    growth = statistics_model.calculate_growth(rsi, axis="rows")

    # AAPL did not trade on the 27th: the 28th is compared with the 26th.
    assert np.isnan(growth.loc[days[3], "AAPL"])
    assert growth.loc[days[4], "AAPL"] == pytest.approx(round(55 / 54 - 1, 4))
    assert growth["VWCE.DE"].tolist()[1:] == pytest.approx(
        [
            round(value, 4)
            for value in (41 / 40 - 1, 42 / 41 - 1, 43 / 42 - 1, 44 / 43 - 1)
        ]
    )

    lags = statistics_model.calculate_growth(rsi, lag=[1, 2], axis="rows")
    assert lags.loc[days[4], ("AAPL", "Lag 2")] == pytest.approx(round(55 / 52 - 1, 4))

    both = statistics_model.calculate_growth(
        pd.concat({"RSI": rsi, "TRIN": trin}, axis=1), axis="rows"
    )
    # VWCE.DE traded on the 25th (its RSI has a value), so its missing TRIN stays a gap.
    assert np.isnan(both.loc[days[2], ("TRIN", "VWCE.DE")])
    assert both.loc[days[4], ("RSI", "AAPL")] == pytest.approx(round(55 / 54 - 1, 4))

    # Yearly data keeps comparing with the period before.
    yearly = rsi.set_axis(pd.period_range("2020", periods=5, freq="Y"))
    assert np.isnan(statistics_model.calculate_growth(yearly, axis="rows").iloc[4, 0])


@pytest.mark.parametrize("lag", [1, 3, [1, 2, 5]])
@pytest.mark.parametrize("axis", ["rows", "columns"])
def test_daily_growth_of_three_calendars_equals_each_ticker_alone(lag, axis):
    # Holidays at the start, inside and at the end of each ticker's history, on dates the
    # others traded; with axis="columns" the dates are the columns.
    days = pd.bdate_range("2025-11-03", periods=30).to_period("D")
    rng = np.random.default_rng(5)
    alone = {}
    for ticker, holidays in (
        ("AAPL", [3, 17, 18]),
        ("ASML.AS", [0, 9, 29]),
        ("7203.T", [5, 6, 12, 22]),
    ):
        own_days = days.delete(holidays)
        alone[ticker] = pd.Series(
            100 + rng.normal(0, 1, len(own_days)).cumsum(), index=own_days
        )
    table = pd.DataFrame(alone).reindex(days)

    growth = statistics_model.calculate_growth(
        table if axis == "rows" else table.T, lag=lag, axis=axis
    )
    growth = growth if axis == "rows" else growth.T

    for ticker, values in alone.items():
        expected = statistics_model.calculate_growth(
            values.to_frame(ticker), lag=lag, axis="rows"
        )
        pd.testing.assert_frame_equal(
            (
                growth[[ticker]].reindex(values.index)
                if not isinstance(lag, list)
                else growth[ticker].reindex(values.index)
            ),
            expected if not isinstance(lag, list) else expected[ticker],
            check_freq=False,
        )


def test_a_rolling_or_trailing_window_counts_each_tickers_own_trading_days():
    days = pd.bdate_range("2025-11-03", periods=12).to_period("D")
    table = pd.DataFrame(
        {"AAPL": np.arange(12.0), "VWCE.DE": np.arange(12.0) * 2}, index=days
    )
    table.iloc[5, 0] = np.nan

    rolled = statistics_model.finalize_dataset(
        table, None, None, None, rolling=3, axis="rows", apply_slice=False, rounding=6
    )
    summed = statistics_model.finalize_dataset(
        table, None, None, None, trailing=3, axis="rows", apply_slice=False, rounding=6
    )

    # The window after AAPL's holiday holds its last three trading days: 3, 4 and 6.
    assert rolled.iloc[6, 0] == pytest.approx((3 + 4 + 6) / 3)
    assert summed.iloc[7, 0] == pytest.approx(4 + 6 + 7)
    assert np.isnan(rolled.iloc[5, 0])
    assert rolled.iloc[6, 1] == pytest.approx((8 + 10 + 12) / 3)


def test_get_period_labels_gives_one_label_for_the_whole_range():
    dates = pd.period_range("2021-01-04", "2021-03-31", freq="D")

    quarterly = statistics_model.get_period_labels(dates, "quarterly")
    whole_range = statistics_model.get_period_labels(dates, "all")

    assert list(quarterly.unique().astype(str)) == ["2021Q1"]
    assert whole_range.freqstr == "D"
    assert list(whole_range.unique().astype(str)) == ["2021-03-31"]
    assert len(statistics_model.get_period_labels(dates[:0], "all")) == 0


def test_get_period_labels_names_the_periods_it_accepts_for_an_unknown_one():
    # Daily periods are not grouped here, so the labels must refuse them with the accepted
    # periods named, rather than a bare KeyError on the period's name.
    dates = pd.period_range("2021-01-04", "2021-01-31", freq="D")

    with pytest.raises(
        InvalidArgumentError,
        match="'weekly', 'monthly', 'quarterly', 'yearly' or 'all'",
    ):
        statistics_model.get_period_labels(dates, "daily")


def test_validate_period_accepts_the_whole_range():
    statistics_model.validate_period("all")

    with pytest.raises(InvalidArgumentError):
        statistics_model.validate_period("decade")


class WholeRangeExample:
    """A class with a period method, grouped as the controllers group their returns."""

    def __init__(self, returns: pd.DataFrame):
        self._historical_data = {"daily": returns}
        self._start_date = "2021-01-01"
        self._end_date = "2021-12-31"

    def get_mean(
        self, period: str = "yearly", rolling: int | None = None, growth: bool = False
    ):
        returns = self._historical_data["daily"]
        labels = statistics_model.get_period_labels(returns.index, period)
        return returns.groupby(labels).mean()


def test_whole_range_period_labels_one_value_by_the_dates_of_the_range():
    dates = pd.PeriodIndex(pd.bdate_range("2021-01-04", "2021-12-30"), freq="D")
    returns = pd.DataFrame(
        {
            "A": np.linspace(-0.01, 0.02, len(dates)),
            "B": np.linspace(0.01, 0, len(dates)),
        },
        index=dates,
    )
    example = statistics_model.whole_range_period(WholeRangeExample)(returns)

    result = example.get_mean(period="all")

    assert list(result.index) == ["2021-01-04 to 2021-12-30"]
    np.testing.assert_allclose(result.to_numpy()[0], returns.mean().to_numpy())
    assert len(example.get_mean(period="monthly")) == 12

    with pytest.raises(InvalidArgumentError, match="rolling"):
        example.get_mean(period="all", rolling=3)
    with pytest.raises(InvalidArgumentError, match="growth"):
        example.get_mean(period="all", growth=True)


def test_a_missing_country_ends_its_sentence_before_the_euro_area_hint(caplog):
    dataset = pd.DataFrame(
        {"United States": [0.04], "Euro Area": [0.02]},
        index=pd.period_range("2026-01", periods=1, freq="M"),
    )

    statistics_model.finalize_dataset(
        dataset,
        start_date=None,
        end_date=None,
        default_rounding=4,
        countries=["United States", "Germany"],
        indicator_name="Policy Rate",
    )

    assert (
        "The following countries are not available for Policy Rate: 'Germany'. For "
        "Germany, use 'Euro Area', which this indicator covers." in caplog.text
    )


def test_finalize_dataset_puts_dates_of_series_combined_side_by_side_in_order():
    first = pd.Series([1.0, 2.0], index=pd.to_datetime(["2026-12-07", "2026-12-09"]))
    second = pd.Series([3.0, 4.0], index=pd.to_datetime(["2026-11-26", "2026-12-08"]))
    combined = pd.concat({"United States": first, "Germany": second}, axis=1)

    result = statistics_model.finalize_dataset(
        combined, None, None, default_rounding=4, axis="rows", row_slice=True
    )

    assert result.index.is_monotonic_increasing
    assert result.tail(1)["United States"].iloc[0] == 2.0


def test_a_history_too_short_for_an_indicator_is_named(caplog):
    from financetoolkit.mcp_server.registry.diagnostics_model import (
        MISSING_DATA_PATTERN,
    )

    has_value = pd.Series({"AAPL": False, "MSFT": False, "NVDA": True, "KO": False})
    observations = pd.Series({"AAPL": 36, "MSFT": 30, "NVDA": 72, "KO": 0})

    with caplog.at_level("WARNING", logger="financetoolkit"):
        named = statistics_model.warn_about_short_histories(
            has_value,
            observations,
            "momentum",
            "the long term reversal signal needs 60 monthly returns",
            "Pass an earlier start_date.",
            needed=60,
        )

    # A series without any observation is a different case (no data at all) and stays unnamed.
    assert named == ["AAPL", "MSFT"]
    message = caplog.records[-1].getMessage()
    assert message == (
        "No momentum data is available for AAPL, MSFT: the long term reversal signal needs 60 "
        "monthly returns. There are 36 for AAPL, 30 for MSFT. Pass an earlier start_date."
    )
    assert MISSING_DATA_PATTERN.search(message)

    # A series with enough observations but no value has another cause, so it is not named.
    caplog.clear()
    with caplog.at_level("WARNING", logger="financetoolkit"):
        named = statistics_model.warn_about_short_histories(
            has_value, observations, "momentum", "reason", "remedy", needed=30
        )
    assert named == []
    assert not caplog.records


def test_a_return_measured_against_a_benchmark_spans_the_end_of_a_period():
    # The coin trades on Saturday 31 December and Sunday 1 January, the market from Friday to
    # Monday: Monday's returns of 2023 hold the coin's Saturday, which falls in 2022.
    dates = pd.period_range("2022-12-29", "2023-01-03", freq="D")
    index = pd.MultiIndex.from_arrays([dates.asfreq("Y"), dates])
    coin = pd.DataFrame({"Coin": [0.01, 0.02, 0.03, 0.04, 0.05, 0.06]}, index)
    market = pd.Series([0.01, 0.01, np.nan, np.nan, 0.02, 0.01], index)
    seen = []

    @statistics_model.by_own_trading_days(compound=True)
    def measure(returns, benchmark_returns):  # noqa: ARG001
        seen.append(returns)
        return returns.sum()

    measure(coin, market)

    assert seen[0]["Coin"].tolist() == pytest.approx(
        [0.01, 0.02, 1.03 * 1.04 * 1.05 - 1, 0.06]
    )


def test_shared_observations_compound_returns_and_keep_prices():
    dates = pd.period_range("2024-01-05", periods=4, freq="D")  # Friday to Monday
    data = pd.DataFrame(
        {"Coin": [0.1, 0.2, 0.3, 0.4], "Stock": [1, None, None, 2]}, dates
    )

    returns = statistics_model.get_shared_observations(data, "Return")
    prices = statistics_model.get_shared_observations(data, "Adj Close")

    assert returns["Coin"].tolist() == pytest.approx([0.1, 1.2 * 1.3 * 1.4 - 1])
    assert prices["Coin"].tolist() == [0.1, 0.4]


def test_returns_between_shared_dates_put_the_dates_in_order():
    dates = pd.period_range("2024-01-01", periods=6, freq="D")
    returns = pd.DataFrame(
        {
            "A": [0.01, 0.02, np.nan, 0.03, 0.04, 0.05],
            "B": [0.05, 0.04, 0.03, np.nan, 0.02, 0.01],
        },
        index=dates,
    )

    pd.testing.assert_frame_equal(
        statistics_model.get_returns_between_shared_dates(
            returns.iloc[[0, 1, 3, 4, 5, 2]]
        ),
        statistics_model.get_returns_between_shared_dates(returns),
    )
