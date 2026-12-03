"""Peers Model Tests"""

import pandas as pd
import pytest

from financetoolkit.models.valuation import peers_model


def test_peer_comparison():
    metrics = pd.DataFrame(
        {"P/E": [30.0, 10.0, 20.0, 40.0], "Margin": [0.3, 0.1, 0.2, None]},
        index=["A", "B", "C", "D"],
    )
    result = peers_model.get_peer_comparison(metrics, "A", ["B", "C", "D"])

    assert result.loc["P/E", "Peer Median"] == 20
    assert result.loc["P/E", "Percentile"] == pytest.approx(2 / 3)
    assert result.loc["Margin", "Peers"] == 2
    assert result.loc["Margin", "Percentile"] == 1


def test_latest_values():
    frame = pd.DataFrame({"2022": [1.0, 2.0], "2023": [3.0, None]}, index=["A", "B"])
    assert peers_model.get_latest_values(frame).tolist() == [3.0, 2.0]


def test_peer_mean_of_multiples_is_the_harmonic_mean_of_positive_values():
    metrics = pd.DataFrame(
        {
            "Price-to-Earnings": [15.0, 10.0, 40.0, -20.0],
            "Gross Margin": [0.3, 0.1, 0.4, -0.2],
        },
        index=["A", "B", "C", "D"],
    )
    result = peers_model.get_peer_comparison(metrics, "A", ["B", "C", "D"])

    # The loss maker's negative multiple is left out and the high multiple weighs less.
    assert result.loc["Price-to-Earnings", "Peer Mean"] == pytest.approx(
        2 / (1 / 10 + 1 / 40)
    )
    assert result.loc["Price-to-Earnings", "Peer Median"] == 10
    assert result.loc["Gross Margin", "Peer Mean"] == pytest.approx(0.1)
    assert pd.isna(peers_model.get_harmonic_mean(pd.Series([-1.0, -2.0])))


def test_a_ratio_without_periods_is_missing():
    latest = peers_model.get_latest_values(pd.Series(dtype=object))

    assert latest.isna().all()


def test_a_peer_counts_once_in_any_case():
    metrics = pd.DataFrame({"P/E": [30.0, 10.0, 20.0]}, index=["A", "B", "C"])

    # Listed twice, in lower case and with the company itself among them.
    result = peers_model.get_peer_comparison(metrics, "A", ["B", "b", " c", "a"])

    assert result.loc["P/E", "Peers"] == 2
    assert result.loc["P/E", "Peer Median"] == 15
    assert result.loc["P/E", "Percentile"] == 1


def test_relative_valuation_regression_fits_the_multiple_on_the_fundamentals():
    import numpy as np

    rng = np.random.default_rng(3)
    fundamentals = pd.DataFrame(
        {"Expected Growth": rng.uniform(0, 0.2, 12), "Beta": rng.uniform(0.6, 1.6, 12)},
        index=[f"T{number}" for number in range(12)],
    )
    multiple = (
        10
        + 60 * fundamentals["Expected Growth"]
        - 4 * fundamentals["Beta"]
        + rng.normal(0, 0.5, 12)
    )
    multiple.iloc[0] = np.nan

    predicted, fit = peers_model.get_relative_valuation_regression(
        multiple, fundamentals
    )

    design = np.column_stack([np.ones(11), fundamentals.iloc[1:]])
    expected, *_ = np.linalg.lstsq(design, multiple.iloc[1:].to_numpy(), rcond=None)
    assert fit[["Intercept", "Expected Growth", "Beta"]].to_numpy() == pytest.approx(
        expected
    )
    assert fit["Observations"] == 11  # noqa: PLR2004
    assert 0 < fit["R Squared"] <= 1
    # A company without a multiple still gets the one its fundamentals imply.
    assert predicted["T0"] == pytest.approx(
        expected[0] + fundamentals.iloc[0] @ expected[1:]
    )

    too_few, fit = peers_model.get_relative_valuation_regression(
        multiple.iloc[1:4], fundamentals.iloc[1:4]
    )
    assert too_few.isna().all()
    assert fit.drop("Observations").isna().all()
