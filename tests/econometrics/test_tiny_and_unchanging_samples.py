"""Too few or unchanging values are no evidence: no p-value of 0, but NaN or a reason."""

import numpy as np
import pandas as pd
import pytest

from financetoolkit.econometrics.causal import causal_inference_model
from financetoolkit.econometrics.diagnostics import diagnostics_model
from financetoolkit.econometrics.forecasting import (
    forecast_evaluation_model,
    time_series_model,
)
from financetoolkit.econometrics.testing import hypothesis_testing_model
from financetoolkit.portfolio.construction.optimization import estimation_model

NOISE = pd.Series(np.random.default_rng(0).normal(size=60))
FLAT = pd.Series(1.0, index=NOISE.index)


@pytest.mark.parametrize("method", ["levene", "brown_forsythe"])
def test_two_samples_of_two_have_no_dispersion_test(method):
    test = hypothesis_testing_model.get_two_sample_dispersion_test

    assert np.isnan(test(NOISE[:2], NOISE[2:4], method=method)["P-Value"])
    assert 0 < test(NOISE[:2], NOISE[2:5], method=method)["P-Value"] < 1


@pytest.mark.parametrize("method", ["wright_rank", "wright_rank_score", "wright_sign"])
def test_returns_that_do_not_change_have_no_variance_ratio(method):
    result = diagnostics_model.get_wright_variance_ratio_test(FLAT, method=method)

    assert result.isna().all()


def test_actual_values_that_do_not_change_have_no_slope_to_test():
    result = forecast_evaluation_model.get_mincer_zarnowitz_test(FLAT, NOISE)

    assert np.isnan(result["P-Value"])
    assert result["Observations"] == len(FLAT)


def test_a_series_that_does_not_change_has_no_model_order():
    with pytest.raises(ValueError, match="Flat does not change"):
        time_series_model.get_var_lag_order(
            pd.DataFrame({"Flat": FLAT, "Noise": NOISE}), max_lags=2
        )
    with pytest.raises(ValueError, match="no values that change"):
        time_series_model.get_arima_order(FLAT)


def test_two_observations_are_too_few_for_two_stage_least_squares():
    with pytest.raises(ValueError, match="2 observations are too few"):
        causal_inference_model.get_iv_2sls(NOISE[:2], NOISE[2:4], NOISE[4:6])


def test_an_asset_that_does_not_move_has_no_factor_loadings():
    assets = pd.DataFrame({"Flat": FLAT * 0, "Moves": NOISE})
    factors = pd.DataFrame(np.random.default_rng(1).normal(size=(60, 2)))

    loadings = estimation_model.get_factor_loadings(assets, factors)

    assert loadings.loc["Flat"].tolist() == [0, 0, 0]
    assert loadings.loc["Moves"].abs().gt(0).all()
