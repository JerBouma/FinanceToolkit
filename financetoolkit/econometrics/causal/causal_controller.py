"""Causal Inference Module"""

__docformat__ = "google"

import pandas as pd

from financetoolkit.econometrics.causal import causal_inference_model, event_study_model
from financetoolkit.econometrics.helpers import BENCHMARK_TICKER
from financetoolkit.econometrics.regression import regression_model
from financetoolkit.utilities.dataframe_model import filter_shown_columns
from financetoolkit.utilities.error_model import handle_errors
from financetoolkit.utilities.sources_model import track_sources
from financetoolkit.utilities.statistics_model import apply_rounding

# ruff: noqa: E501


@filter_shown_columns
@track_sources
class CausalEconometrics:
    """
    Causal designs: instrumental variables, difference-in-differences, regression discontinuity, propensity score matching, synthetic control and the event study.
    """

    @handle_errors
    def get_iv_2sls(
        self,
        dependent_ticker: str,
        endogenous_ticker: str | list[str],
        instrument_tickers: str | list[str],
        exogenous_tickers: str | list[str] | None = None,
        period: str | None = None,
        column: str = "Return",
        add_constant: bool = True,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Fit an Instrumental Variables regression by Two-Stage Least Squares (2SLS): the effect of
        an endogenous ticker on the dependent ticker, isolated with instrument tickers.

        Instrumental variables regression estimates the effect of one variable on another where ordinary least squares
        cannot. That happens when the regressor is endogenous: correlated with the error term, because the two
        variables determine each other (reverse causality) or because an omitted confounder drives both. Plain OLS of
        one on the other is then biased.

        An instrument solves this. It is a variable that moves the endogenous regressor but reaches the dependent
        variable, if at all, only through that regressor. Two-Stage Least Squares (2SLS) uses it in two steps: the
        first stage keeps only the part of the regressor that the instruments explain, and the second regresses the
        dependent variable on that part, which is free of the feedback.

        In a multi-asset return panel, two closely related assets may react to each other intraday, or one asset's
        return may partly reflect news about the other, so their returns are determined together. A supplier or peer
        whose moves affect the endogenous asset, but reach the dependent asset only through it, then recovers a
        cleaner estimate of the causal pass-through.

        The formula for the Two-Stage Least Squares estimator is as follows:

        - hat(X) = Z * (Z' * Z)^(-1) * Z' * X
        - hat(beta) = (hat(X)' * X)^(-1) * hat(X)' * y
        - cov(hat(beta)) = hat(sigma)^2 * (hat(X)' * hat(X))^(-1)
        - where hat(sigma)^2 = sum(t=1..n, (y_t - x_t' * hat(beta))^2) / (n - k)

        Where Z holds a constant (when one is added), the exogenous variables and the instruments, and X the constant,
        the exogenous variables and the endogenous variables. The first stage fits each endogenous variable on Z,
        which gives hat(X), and the second regresses y on these fitted values. The covariance is the unadjusted one
        with the small-sample correction, with n observations and k coefficients.

        The coefficient on an endogenous variable is its estimated causal effect on the dependent variable. It is only
        as good as the instruments: they need to move the endogenous regressor clearly and be unrelated to the error
        term, and there must be at least as many instruments as endogenous regressors.

        Also known as: IV, 2SLS, IV-2SLS.

        For more information, see the following book:

        - Wooldridge, J.M. (2010). "Econometric Analysis of Cross Section and Panel Data." MIT Press,
          2nd edition, chapter 5.

        Referenced against:
        - linearmodels, IV2SLS: https://bashtage.github.io/linearmodels/iv/iv/linearmodels.iv.model.IV2SLS.html

        Args:
            dependent_ticker (str): The dependent (predicted) asset.
            endogenous_ticker (str | list[str]): The endogenous regressor asset(s) --
            suspected correlated with the error term.
            instrument_tickers (str | list[str]): The excluded instrument asset(s),
            correlated with `endogenous_ticker` but assumed uncorrelated with the error
            term. Must supply at least as many instruments as endogenous regressors.
            exogenous_tickers (str | list[str] | None, optional): Other, non-instrumented
            control asset(s) included as-is in both stages. Defaults to None.
            period (str, optional): The data frequency (daily, weekly, monthly, quarterly, or yearly). Defaults to
                "daily".
            column (str, optional): The historical data column to regress on. Defaults to
            "Return".
            add_constant (bool, optional): Whether to include an intercept. Defaults to True.
            rounding (int | None, optional): The number of decimals to round the results to.
            Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A coefficient table (Coefficient, CORRECTED Standard Error, t-Statistic,
            P-Value), indexed by regressor name -- see `causal_inference_model.get_iv_2sls` for
            why these standard errors differ from (and correct) what a naive two-OLS-calls
            approach would report.

        Notes:
        - Requires linearmodels (`pip install financetoolkit[econometrics]`).
        - The model is fitted with linearmodels' IV2SLS on the column (Return by default) of every ticker.
        - The model function causal_inference_model.get_iv_2sls explains the method in more depth, including why plain
          OLS on an asset suspected of reverse causality or omitted-confounder bias against another asset is
          unreliable.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["SMCI", "NVDA", "TSM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_iv_2sls(
            dependent_ticker="SMCI", endogenous_ticker="NVDA", instrument_tickers="TSM"
        )
        ```

        Which returns:

        |           |   Coefficient |   Standard Error |   t-Statistic |   P-Value |
        |:----------|--------------:|-----------------:|--------------:|----------:|
        | Intercept |       -0.0008 |           0.0027 |       -0.2929 |    0.7699 |
        | NVDA      |        1.2516 |           0.1094 |       11.4393 |    0      |
        """
        period = period if period else "daily"
        endogenous_ticker = (
            [endogenous_ticker]
            if isinstance(endogenous_ticker, str)
            else endogenous_ticker
        )
        instrument_tickers = (
            [instrument_tickers]
            if isinstance(instrument_tickers, str)
            else instrument_tickers
        )
        exogenous_tickers = (
            [exogenous_tickers]
            if isinstance(exogenous_tickers, str)
            else exogenous_tickers
        )

        returns = self._get_series_column(
            period,
            column,
            [
                dependent_ticker,
                *endogenous_ticker,
                *instrument_tickers,
                *(exogenous_tickers or []),
            ],
        )

        result = causal_inference_model.get_iv_2sls(
            returns[dependent_ticker],
            returns[endogenous_ticker],
            returns[instrument_tickers],
            returns[exogenous_tickers] if exogenous_tickers else None,
            add_constant=add_constant,
        )

        return apply_rounding(
            regression_model.regression_summary_table(result),
            rounding if rounding is not None else self._rounding,
        )

    @handle_errors
    def get_difference_in_differences(
        self,
        treated_tickers: str | list[str],
        treatment_date: str,
        control_tickers: str | list[str] | None = None,
        period: str | None = None,
        column: str = "Return",
        add_constant: bool = True,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Fit a Difference-in-Differences (DiD) regression: the effect of an event on the treated
        tickers, as their change in return beyond that of the control tickers.

        Difference-in-Differences (DiD) estimates the effect of an event that hits one group, the treated, but not
        another, the control, at a known date. It compares the change of the treated group from before to after the
        event with the change of the control group over the same window. The first difference removes the normal gap
        between the two groups and the second the move they share, such as a market-wide rally, so what remains is the
        effect of the event.

        Typical events are an index-inclusion announcement, a regulatory change affecting only some companies or an
        earnings surprise. The question is whether the treated tickers behaved differently after the event, beyond
        both their normal average gap with the control tickers and the common market-wide move over the same before
        and after window.

        The formula for the Difference-in-Differences regression is as follows:

        - y_{i,t} = beta_0 + beta_1 * Treated_i + beta_2 * Post_t + delta * Treated_i * Post_t + epsilon_{i,t}
        - hat(delta) = (mean(y_{treated,post}) - mean(y_{treated,pre})) - (mean(y_{control,post}) - mean(y_{control,pre}))

        Where y_{i,t} is the return of ticker i on date t, Treated_i is 1 for the treated tickers and 0 for the
        control tickers, and Post_t is 1 on or after the event date and 0 before it. The coefficient delta of the
        Treated x Post interaction is the treatment effect, equal to the difference of the four group means in the
        second line.

        With returns as the outcome, delta is the change in the average return per period after the event, not the
        price impact around it, which an event study measures. The estimate rests on parallel trends, so the first
        check is whether both groups moved alike before the event. The panel stacks tickers observed on the same
        dates, whose returns are correlated, while the standard errors treat every observation as independent, so the
        p-value tends to be too low for closely related tickers.

        Also known as: DiD, DD, difference-in-differences estimator.

        For more information, see the following sources:

        - Card, D. and Krueger, A.B. (1994). "Minimum Wages and Employment: A Case Study of the
          Fast-Food Industry in New Jersey and Pennsylvania." The American Economic Review, 84(4), 772-793.
        - Angrist, J.D. and Pischke, J.-S. (2009). "Mostly Harmless Econometrics: An Empiricist's
          Companion." Princeton University Press, chapter 5.

        Referenced against:
        - statsmodels, OLS: https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.OLS.html

        Args:
            treated_tickers (str | list[str]): The asset(s) subject to the event/treatment.
            treatment_date (str): The date the event/treatment occurs, in the same format
            accepted by `pd.Timestamp`. Observations on or after this date are `Post = 1`; with
            periods longer than a day, a period counts from its last day, so the period that holds the
            treatment date is the first treated one.
            control_tickers (str | list[str] | None, optional): The untreated comparison
            asset(s). Defaults to None, which uses every ticker NOT in `treated_tickers`,
            excluding "Benchmark" (pass `control_tickers="Benchmark"` to use the benchmark as
            the control group).
            period (str, optional): The data frequency (daily, weekly, monthly, quarterly, or yearly). Defaults to
                "daily".
            column (str, optional): The historical data column to use as the outcome.
            Defaults to "Return".
            add_constant (bool, optional): Whether to include an intercept. Defaults to True.
            rounding (int | None, optional): The number of decimals to round the results to.
            Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A coefficient table (Coefficient, Standard Error, t-Statistic, P-Value)
            with rows `Intercept`, `Treated`, `Post` and `Treated x Post` -- the last of
            which is the DiD treatment-effect estimate.

        Notes:
        - The regression is fitted by OLS with classical standard errors on a stacked (ticker, date) panel of the
          column (Return by default) of every treated and control ticker. Treated is 1 for every observation of a
          treated ticker regardless of the date, and Post is 1 for every observation on or after the treatment date
          regardless of the ticker.
        - Related measures: get_event_study.
        - The model function causal_inference_model.get_difference_in_differences explains the method in more depth,
          including why the Treated x Post coefficient is the treatment effect.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["NVDA", "INTC"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_difference_in_differences(
            treated_tickers="NVDA",
            control_tickers="INTC",
            treatment_date="2023-06-01",
            period="monthly",
        )
        ```

        Which returns:

        |                |   Coefficient |   Standard Error |   t-Statistic |   P-Value |
        |:---------------|--------------:|-----------------:|--------------:|----------:|
        | Intercept      |       -0.0126 |           0.0262 |       -0.4796 |    0.6324 |
        | Treated        |        0.0669 |           0.0371 |        1.8059 |    0.0736 |
        | Post           |        0.0291 |           0.0362 |        0.8043 |    0.4229 |
        | Treated x Post |       -0.0246 |           0.0511 |       -0.4813 |    0.6312 |
        """
        period = period if period else "daily"
        returns = self._get_series_column(period, column)

        treated_tickers = (
            [treated_tickers] if isinstance(treated_tickers, str) else treated_tickers
        )

        if control_tickers is None:
            control_tickers = [
                ticker
                for ticker in self._get_tickers()
                if ticker not in treated_tickers
            ]
        elif isinstance(control_tickers, str):
            control_tickers = [control_tickers]

        panel_tickers = [*treated_tickers, *control_tickers]

        index = returns.index
        # A period is placed by its last day, so the period that holds the treatment date is
        # treated (a June 15 treatment makes June, reported at its end, the first treated month).
        timestamps = (
            index.to_timestamp(how="end").normalize()
            if isinstance(index, pd.PeriodIndex)
            else pd.DatetimeIndex(index)
        )
        post_flags = pd.Series(
            (timestamps >= pd.Timestamp(treatment_date)).astype(float),
            index=returns.index,
        )

        outcome_values = []
        treated_values = []
        post_values = []
        for ticker in panel_tickers:
            ticker_returns = returns[ticker].dropna()
            outcome_values.append(ticker_returns)
            treated_values.append(
                pd.Series(
                    1.0 if ticker in treated_tickers else 0.0,
                    index=ticker_returns.index,
                )
            )
            post_values.append(post_flags.loc[ticker_returns.index])

        outcome = pd.concat(outcome_values, ignore_index=True)
        treated = pd.concat(treated_values, ignore_index=True)

        # Without one of the two groups the Treated dummy is constant and the design
        # is rank deficient, which says nothing about the cause.
        for group, flag in (("treated", 1.0), ("control", 0.0)):
            if not treated.eq(flag).any():
                raise ValueError(
                    f"There are no {group} observations: the {group} tickers have no "
                    f"{column} data in this period."
                )

        post = pd.concat(post_values, ignore_index=True)

        result = causal_inference_model.get_difference_in_differences(
            outcome, treated, post, add_constant=add_constant
        )

        return apply_rounding(
            regression_model.regression_summary_table(result),
            rounding if rounding is not None else self._rounding,
        )

    @handle_errors
    def get_regression_discontinuity(
        self,
        dependent_ticker: str,
        running_variable_ticker: str,
        cutoff: float,
        period: str | None = None,
        column: str = "Return",
        bandwidth: float | None = None,
        kernel: str = "uniform",
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Estimate a Sharp Regression Discontinuity (RDD): the jump in the dependent ticker exactly
        where the running variable ticker crosses a cutoff.

        A Regression Discontinuity Design (RDD) estimates the effect of a rule that switches on once a running
        variable crosses a cutoff. Observations just above and just below the cutoff are alike in almost every other
        respect, so a jump in the outcome exactly at the cutoff is attributed to crossing it. In a sharp design,
        crossing the cutoff switches the treatment on for every observation.

        In markets, the running variable can be another asset or indicator whose threshold might trigger a discrete
        change: a psychological round-number price level, an index-inclusion market-cap threshold or a policy-relevant
        level of a macro indicator. The design fits a separate local linear regression of the dependent return on the
        centred running variable on each side of the cutoff and reads the gap between the two fitted lines exactly at
        the cutoff.

        The formula for the Sharp Regression Discontinuity is as follows:

        - d_t = x_t - `cutoff`
        - y_t = a + b * d_t + e_t
        - w_t = 1 - abs(d_t) / h
        - Discontinuity = a_right - a_left
        - SE = sqrt(SE(a_right)^2 + SE(a_left)^2)
        - t = Discontinuity / SE

        Where x_t is the running variable, d_t its distance to the cutoff, h the bandwidth (only the observations with
        abs(d_t) < h are kept), a and b the intercept and slope of the local regression on one side, a_right and
        a_left the intercepts right and left of the cutoff, and w_t the weight of the triangular kernel. The
        t-statistic follows a Student-t distribution with the two sides' residual degrees of freedom combined.

        A significant discontinuity means the dependent return behaves differently once the running variable crosses
        the cutoff, while a gap within its standard error shows no such jump.

        Also known as: RDD, sharp RD.

        For more information, see the following papers:

        - Imbens, G.W. and Lemieux, T. (2008). "Regression Discontinuity Designs: A Guide to Practice."
          Journal of Econometrics, 142(2), 615-635.
        - Lee, D.S. and Lemieux, T. (2010). "Regression Discontinuity Designs in Economics." Journal of
          Economic Literature, 48(2), 281-355.

        Referenced against:
        - statsmodels, OLS: https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.OLS.html

        Args:
            dependent_ticker (str): The outcome asset.
            running_variable_ticker (str): The asset (or column) whose value determines
            which side of `cutoff` an observation falls on.
            cutoff (float): The threshold value of `running_variable_ticker` at which the
            discontinuity is estimated.
            period (str, optional): The data frequency (daily, weekly, monthly, quarterly, or yearly). Defaults to
                "daily".
            column (str, optional): The historical data column to use for both series.
            Defaults to "Return".
            bandwidth (float | None, optional): The maximum distance from `cutoff` an
            observation may be to be included in either local regression. Defaults to
            None, which uses half of the running variable's observed range -- see
            `causal_inference_model.get_regression_discontinuity` for why this is a
            deliberately naive default.
            kernel (str, optional): How to weight observations by distance to the cutoff.
            Options are: "uniform" (equal weight, OLS), "triangular" (linearly decaying weight,
            WLS). Defaults to "uniform".
            rounding (int | None, optional): The number of decimals to round the results to.
            Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A one-column results table with the discontinuity estimate, its
            standard error/t-statistic/p-value, and the cutoff/bandwidth/sample sizes used.

        Notes:
        - x_t is the running ticker's column (Return by default), and the bandwidth h defaults to half the range of
          x_t.
        - Each side (d_t < 0 and d_t >= 0) is fitted by OLS for the uniform kernel (the default) or by WLS with the
          weights w_t for the triangular kernel.
        - The model function causal_inference_model.get_regression_discontinuity explains the method in more depth.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["COIN", "BTCUSD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2022-01-01",
            end_date="2025-12-31",
        )

        # COIN's return on days Bitcoin rises versus days it falls
        toolkit.econometrics.get_regression_discontinuity(
            dependent_ticker="COIN", running_variable_ticker="BTCUSD", cutoff=0
        )
        ```

        Which returns:

        |               |    Value |
        |:--------------|---------:|
        | Discontinuity |   0.0086 |
        | t-Statistic   |   2.0056 |
        | P-Value       |   0.0452 |
        | Cutoff        |   0      |
        | Bandwidth     |   0.1497 |
        | N Left        | 512      |
        | N Right       | 489      |
        """
        period = period if period else "daily"
        returns = self._get_series_column(
            period, column, [dependent_ticker, running_variable_ticker]
        )

        result = causal_inference_model.get_regression_discontinuity(
            returns[dependent_ticker],
            returns[running_variable_ticker],
            cutoff=cutoff,
            bandwidth=bandwidth,
            kernel=kernel,
        )

        return apply_rounding(
            causal_inference_model.regression_discontinuity_summary_table(result),
            rounding if rounding is not None else self._rounding,
        )

    @handle_errors
    def get_propensity_score_matching(
        self,
        dependent_ticker: str,
        treatment_ticker: str,
        covariate_tickers: str | list[str],
        treatment_threshold: float = 0.0,
        period: str | None = None,
        column: str = "Return",
        caliper: float | None = None,
        add_constant: bool = True,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series:
        """
        Estimate the Average Treatment effect on the Treated (ATT) by Propensity Score Matching
        (PSM): how the dependent ticker's return differs in periods where the treatment ticker
        moves past a threshold, compared with similar periods where it does not.

        Propensity Score Matching (PSM) estimates the effect of a treatment from observational data by comparing each
        treated observation with an untreated one that looked alike beforehand. Rosenbaum and Rubin (1983) showed that
        matching on a single number, the propensity score (the probability of being treated given the covariates),
        balances those covariates just as matching on all of them would. The average gap between the matched pairs is
        the Average Treatment effect on the Treated (ATT).

        Here the treatment is a move of the treatment ticker past a threshold, by default a positive return, and the
        outcome is the return of the dependent ticker. The question is whether the dependent ticker's return differs
        in periods with such a move from what it would otherwise be, comparing only periods that look similar on the
        covariate tickers. The periods are matched on these covariates because the treatment ticker may move in the
        same periods or regimes that also independently affect the dependent ticker.

        The formula for Propensity Score Matching is as follows:

        - D_t = 1 if Treatment_t > `treatment_threshold`
        - D_t = 0 if Treatment_t <= `treatment_threshold`
        - e(x_t) = 1 / (1 + exp(-x_t' * beta))
        - ell_t = ln(e(x_t) / (1 - e(x_t)))
        - Default Caliper = 0.2 * std(ell)
        - ATT = sum(j=1..m, y_{treated,j} - y_{control,j}) / m
        - SE = std(y_treated - y_control) / sqrt(m)

        Where D_t is the treatment indicator, Treatment_t the treatment ticker's return, x_t the covariates plus a
        constant, e(x_t) the propensity score from a logit of D_t on them, ell_t the logit of that score, std(ell) its
        standard deviation and m the number of matched pairs. Matching is on ell_t: each treated period, in order,
        takes the nearest unmatched control period (one-to-one, without replacement) if abs(ell_treated - ell_control)
        <= caliper.

        A positive ATT means the dependent ticker returned more in treated periods than in comparable untreated ones.
        Its t-statistic follows a Student-t distribution with m - 1 degrees of freedom. Matching only balances the
        covariates it is given, so an influence the covariate tickers do not capture still biases the estimate.

        Also known as: PSM, nearest-neighbor propensity matching.

        For more information, see the following papers:

        - Rosenbaum, P.R. and Rubin, D.B. (1983). "The Central Role of the Propensity Score in
          Observational Studies for Causal Effects." Biometrika, 70(1), 41-55.
        - Austin, P.C. (2011). "Optimal Caliper Widths for Propensity-Score Matching When Estimating
          Differences in Means and Differences in Proportions in Observational Studies." Pharmaceutical
          Statistics, 10(2), 150-161.

        Referenced against:
        - statsmodels, Logit: https://www.statsmodels.org/stable/generated/statsmodels.discrete.discrete_model.Logit.html

        Args:
            dependent_ticker (str): The outcome asset.
            treatment_ticker (str): The asset whose return, once it exceeds
            `treatment_threshold`, defines the treatment indicator.
            covariate_tickers (str | list[str]): The asset(s) used as covariates to
            estimate the propensity score -- should include asset(s) believed to drive
            selection into "treatment".
            treatment_threshold (float, optional): The return threshold defining
            treatment. Defaults to 0.0.
            period (str, optional): The data frequency (daily, weekly, monthly, quarterly, or yearly). Defaults to
                "daily".
            column (str, optional): The historical data column to use. Defaults to "Return".
            caliper (float | None, optional): The maximum allowed logit-propensity-score
            matching distance. Defaults to None, which uses Austin's (2011) rule of thumb
            -- see `causal_inference_model.get_propensity_score_matching`.
            add_constant (bool, optional): Whether to include an intercept in the
            propensity score model. Defaults to True.
            rounding (int | None, optional): The number of decimals to round the results to.
            Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.Series: The ATT estimate, its standard error/t-statistic/p-value, and the
            number of matched pairs/treated/control observations.

        Notes:
        - Requires statsmodels (`pip install financetoolkit[econometrics]`).
        - The treatment indicator is derived the same way get_binary_choice_regression derives its binary outcome: 1
          when the treatment ticker's column (Return by default) exceeds the treatment threshold (0 by default) and 0
          otherwise.
        - The standard deviations of the default caliper and of the standard error use ddof=1.
        - Related measures: get_binary_choice_regression.
        - The model function causal_inference_model.get_propensity_score_matching explains the method in more depth.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["XOM", "USO"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        # XOM's return on days USO rises more than 2%, matched on the Benchmark's return
        toolkit.econometrics.get_propensity_score_matching(
            dependent_ticker="XOM",
            treatment_ticker="USO",
            covariate_tickers="Benchmark",
            treatment_threshold=0.02,
        )
        ```

        Which returns:

        |               |     Value |
        |:--------------|----------:|
        | ATT           |    0.016  |
        | t-Statistic   |   10.9445 |
        | P-Value       |    0      |
        | Matched Pairs |  182      |
        | N Treated     |  186      |
        | N Control     | 1068      |
        """
        period = period if period else "daily"
        covariate_tickers = (
            [covariate_tickers]
            if isinstance(covariate_tickers, str)
            else covariate_tickers
        )

        returns = self._get_series_column(
            period, column, [dependent_ticker, treatment_ticker, *covariate_tickers]
        )
        treatment = (returns[treatment_ticker] > treatment_threshold).astype(float)

        result = causal_inference_model.get_propensity_score_matching(
            treatment,
            returns[dependent_ticker],
            returns[covariate_tickers],
            caliper=caliper,
            add_constant=add_constant,
        )

        return apply_rounding(
            causal_inference_model.propensity_score_matching_summary(result),
            rounding if rounding is not None else self._rounding,
        )

    @handle_errors
    def get_synthetic_control(
        self,
        treated_ticker: str,
        treatment_period: str,
        donor_tickers: str | list[str] | None = None,
        period: str | None = None,
        column: str = "Return",
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series:
        """
        Construct a Synthetic Control (Abadie, Diamond & Hainmueller, 2010): a weighted combination
        of donor tickers that tracks the treated ticker before an event, with the effect of the
        event as the gap between the two after it.

        A synthetic control is a comparison unit built from the data. When a single company or market experiences an
        event (an acquisition, a regulatory change, an index inclusion) and there is no single obvious comparison,
        Abadie, Diamond and Hainmueller (2010) combine unaffected "donor" units into a weighted average, with weights
        chosen so it tracks the treated unit as closely as possible before the event. If that pre-event fit is good,
        the synthetic control's path after the event estimates what would have happened without it, and the gap
        between the two is the estimated effect.

        Unlike difference-in-differences, this does not require the treated and comparison units to follow parallel
        trends, as the synthetic control is built to match the treated unit's own pre-event path.

        The formula for the Synthetic Control is as follows:

        - W = argmin(sum((Treated_pre - Donors_pre * W)^2))
        - Synthetic_t = Donors_t * W
        - Gap_t = Treated_t - Synthetic_t
        - Average Treatment Effect = mean(Gap_post)
        - RMSPE Ratio = sqrt(mean(Gap_post^2)) / sqrt(mean(Gap_pre^2))

        Where Treated is the treated series, Donors the donor series, W the donor weights, subject to W >= 0 and
        sum(W) = 1, "pre" the dates before the event and "post" the dates from it on, and RMSPE the root mean squared
        prediction error.

        Because there is only one treated unit, the p-value comes from placebo tests: the procedure is rerun with each
        donor as if it were treated, and the treated ticker's post/pre fit ratio is compared with theirs. The p-value
        is the share of the treated ticker's and every placebo donor's RMSPE ratios that are at least the treated
        ticker's ratio, so a low p-value means few donors show a break after the event as large as the treated
        ticker's.

        Also known as: SCM, synthetic control method.

        For more information about the method, see the following papers:

        - Abadie, A., Diamond, A., & Hainmueller, J. (2010). "Synthetic Control Methods for
        Comparative Case Studies: Estimating the Effect of California's Tobacco Control
        Program." Journal of the American Statistical Association, 105(490), 493-505.
        - Abadie, A. (2021). "Using Synthetic Controls: Feasibility, Data Requirements, and
        Methodological Aspects." Journal of Economic Literature, 59(2), 391-425.

        Args:
            treated_ticker (str): The asset believed to be affected by an event/
            intervention starting at `treatment_period`.
            treatment_period (str): The first post-treatment period -- periods at or
            after this value (within `period`'s index) are treated as post-treatment,
            everything before as pre-treatment (used to fit the synthetic control's
            weights).
            donor_tickers (str | list[str] | None, optional): The ticker(s) forming
            the donor pool the synthetic control is built from. Defaults to None,
            meaning every other Toolkit ticker (subject to `include_benchmark`).
            period (str, optional): The data frequency (daily, weekly, monthly, quarterly, or yearly). Defaults to
                "daily".
            column (str, optional): The historical data column to use. Defaults to "Return".
            include_benchmark (bool, optional): Whether to include "Benchmark" in the
            default donor pool (has no effect when donor_tickers is given explicitly).
            Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to
            None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.Series: The average post-treatment effect, pre/post RMSPE and their
            ratio, the placebo-based p-value, and the donor pool/period counts.

        Notes:
        - Needs at least 2 donor tickers -- with only 1-2 Toolkit tickers loaded,
        pass `donor_tickers` explicitly (e.g. including "Benchmark") or (better)
        construct the Toolkit with more tickers, since small donor pools give both a
        poorly-identified synthetic control and a very coarse placebo p-value (with
        `k` donors, the smallest achievable p-value is `1 / (k + 1)`).
        - All series are the tickers' column (Return by default), and the weights W are found with SLSQP.
        - Matching is done on the pre-event outcome path only, a common simplification of the original method.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["BA", "AIR.PA", "LMT", "GD", "RTX", "NOC"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2023-01-01",
            end_date="2024-12-31",
        )

        # Boeing after the 737 MAX 9 grounding, with the other aerospace companies as donors
        toolkit.econometrics.get_synthetic_control(treated_ticker="BA", treatment_period="2024-01-08")
        ```

        Which returns:

        |                          |    Value |
        |:-------------------------|---------:|
        | Average Treatment Effect |  -0.0017 |
        | Pre-Treatment RMSPE      |   0.0156 |
        | Post-Treatment RMSPE     |   0.0204 |
        | RMSPE Ratio              |   1.3094 |
        | P-Value                  |   0.5    |
        | N Donors                 |   5      |
        | N Pre-Periods            | 260      |
        | N Post-Periods           | 255      |
        """
        period = period if period else "daily"
        if donor_tickers is None:
            donor_tickers = [
                ticker
                for ticker in self._get_tickers(include_benchmark=include_benchmark)
                if ticker != treated_ticker
            ]
        else:
            donor_tickers = (
                [donor_tickers]
                if isinstance(donor_tickers, str)
                else list(donor_tickers)
            )

        returns = self._get_series_column(
            period, column, [treated_ticker, *donor_tickers]
        )

        result = causal_inference_model.get_synthetic_control(
            returns[treated_ticker],
            returns[donor_tickers],
            treatment_period=treatment_period,
        )

        return apply_rounding(
            causal_inference_model.synthetic_control_summary(result),
            rounding if rounding is not None else self._rounding,
        )

    @handle_errors
    def get_event_study(
        self,
        event_date: str,
        dependent_ticker: str | None = None,
        column: str = "Return",
        estimation_window: int = 250,
        gap_days: int = 30,
        pre_event_days: int = 10,
        post_event_days: int = 10,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series:
        """
        Perform a market-model event study around a single event date: the return of a stock
        around an event beyond what its relation with the market explains (the abnormal return).

        An event study measures how a stock's price reacts to an event, such as an earnings announcement, a merger or
        acquisition, an index addition or deletion, a dividend change or a regulatory action. MacKinlay (1997) is the
        canonical reference, and the market model he describes is the dominant approach to measure the stock-price
        impact of corporate events.

        The market model describes a stock's normal return through its relation with the market. Fitted over a clean
        estimation window that ends some time before the event, it predicts the expected return on each day of an
        event window around the event. The abnormal return is the actual return minus that expected return, and its
        sum over the event window, the Cumulative Abnormal Return (CAR), is the stock-price impact attributable to the
        event after stripping out what general market movements alone would explain. A t-test shows whether the CAR
        differs significantly from zero.

        The event date is the first trading day on which the news can be priced, so for results released after the
        close it is the next trading day. The event window opens some days before it, which also captures any leak
        ahead of the announcement.

        The formula for the market-model event study is as follows:

        - R_t = alpha + beta * R_{m,t} + epsilon_t
        - AR_t = R_t - (hat(alpha) + hat(beta) * R_{m,t})
        - CAR = sum(t=-`pre_event_days`..`post_event_days`, AR_t)
        - L = `pre_event_days` + `post_event_days` + 1
        - t = CAR / sqrt(L * hat(sigma)^2)
        - where hat(sigma)^2 = sum(hat(epsilon_t)^2) / (N - 2)

        Where R_t is the stock's return, R_{m,t} the market return, alpha and beta the market model's coefficients,
        AR_t the abnormal return on day t of the event window, L the number of days in the event window, hat(sigma)^2
        the residual variance of the estimation window and N the number of days in the estimation window. The
        t-statistic follows a Student-t distribution with N - 2 degrees of freedom.

        A positive CAR means the stock rose more around the event than its relation with the market explains, a
        negative CAR that it fell more. The t-test treats the abnormal returns as independent and uses the residual
        variance of the estimation window, so a single event is weak evidence; studies average the CARs of many events
        of the same kind.

        Also known as: CAR analysis, abnormal returns analysis, market model event study.

        For more information, see the following paper:

        - MacKinlay, A.C. (1997). "Event Studies in Economics and Finance." Journal of Economic
          Literature, 35(1), 13-39.

        Referenced against:
        - statsmodels, OLS: https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.OLS.html

        Args:
            event_date (str): The date of the event (e.g. "2023-05-04"). Must fall
                within the Toolkit instance's daily historical data; a date without
                trading (a weekend or holiday) moves to the next trading day.
            dependent_ticker (str | None, optional): The ticker being studied.
                Defaults to the first ticker in the Toolkit instance.
            column (str, optional): The historical data column to use. Defaults to
                "Return".
            estimation_window (int, optional): Number of trading days used to
                estimate the market model. Defaults to 250 (~one trading year).
            gap_days (int, optional): Number of trading days between the end of the
                estimation window and the event date. Defaults to 30.
            pre_event_days (int, optional): Number of trading days before the event
                date included in the event window. Defaults to 10.
            post_event_days (int, optional): Number of trading days after the event
                date included in the event window. Defaults to 10.
            rounding (int | None, optional): The number of decimals to round the
                results to. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.Series: The Cumulative Abnormal Return (CAR), its t-statistic and
            p-value, the market-model alpha and beta, and the number of estimation-
            window observations used.

        Notes:
        - Always uses daily data -- event windows are measured in trading days, so
          quarterly/yearly granularity would not be meaningful here.
        - The market/benchmark return series is the Toolkit instance's `"Benchmark"`
          column.
        - The market model is fitted by OLS on the daily column (Return by default) of the ticker (R_t) and the
          Benchmark (R_{m,t}) over the estimation window of 250 trading days that ends 30 trading days before the
          event. The event window runs from 10 trading days before to 10 after the event (21 trading days) by default.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["NVDA"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2022-01-01",
            end_date="2023-12-31",
        )

        # NVDA's abnormal return around its May 2023 earnings release
        toolkit.econometrics.get_event_study(event_date="2023-05-25")
        ```

        Which returns:

        |                                |    Value |
        |:-------------------------------|---------:|
        | Cumulative Abnormal Return     |   0.2041 |
        | CAR t-statistic                |   1.9464 |
        | CAR p-value                    |   0.0527 |
        | Alpha                          |   0.0018 |
        | Beta                           |   2.0762 |
        | Estimation Window Observations | 250      |
        """
        dependent_ticker = dependent_ticker or self._get_tickers()[0]

        # The windows count trading days of the dependent ticker and the Benchmark
        # together, so only their common dates are kept: another ticker's missing
        # dates do not shorten or shift the estimation and event windows.
        returns = self._get_series_column(
            "daily", column, [dependent_ticker, BENCHMARK_TICKER]
        )

        result = event_study_model.get_event_study(
            returns=returns[dependent_ticker],
            market_returns=returns[BENCHMARK_TICKER],
            event_date=event_date,
            estimation_window=estimation_window,
            gap_days=gap_days,
            pre_event_days=pre_event_days,
            post_event_days=post_event_days,
        )

        summary = pd.Series(
            {
                "Cumulative Abnormal Return": result["cumulative_abnormal_return"],
                "CAR t-statistic": result["car_t_statistic"],
                "CAR p-value": result["car_p_value"],
                "Alpha": result["alpha"],
                "Beta": result["beta"],
                "Estimation Window Observations": result[
                    "estimation_window_observations"
                ],
            }
        )

        return apply_rounding(
            summary, rounding if rounding is not None else self._rounding
        )
